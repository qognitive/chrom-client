import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
from dotenv import load_dotenv

POLL_INTERVAL_SECONDS = 3.0
TASK_ENDPOINTS = {
    "classification": "/qcml_classification",
    "regression": "/qcml_regression",
}


class ClientError(RuntimeError):
    """An expected client or API error."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a chromosomal-instability training job."
    )
    parser.add_argument(
        "task",
        choices=TASK_ENDPOINTS,
        help="training task to run",
    )
    return parser.parse_args()


def require_environment() -> tuple[str, str, str]:
    load_dotenv(Path.cwd() / ".env")

    names = ("CHROM_API_URL", "CHROM_API_KEY", "CHROM_API_SECRET")
    values = {name: os.environ.get(name, "").strip() for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ClientError(
            f"Missing required environment variable(s): {', '.join(missing)}"
        )

    api_url = values["CHROM_API_URL"].rstrip("/")
    if not api_url.startswith(("http://", "https://")):
        raise ClientError("CHROM_API_URL must start with http:// or https://")

    return api_url, values["CHROM_API_KEY"], values["CHROM_API_SECRET"]


def read_json(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except json.JSONDecodeError as exc:
        raise ClientError(
            f"API returned invalid JSON with HTTP {response.status_code}"
        ) from exc

    if not isinstance(payload, dict):
        raise ClientError("API returned a JSON value that is not an object")
    return payload


def retry_delay(response: httpx.Response) -> float:
    value = response.headers.get("Retry-After")
    if value is None:
        return POLL_INTERVAL_SECONDS

    try:
        return max(0.0, float(value))
    except ValueError:
        return POLL_INTERVAL_SECONDS


def print_updates(payload: dict[str, Any]) -> None:
    updates = payload.get("updates", [])
    if not isinstance(updates, list):
        raise ClientError("API response contains an invalid updates value")

    for event in updates:
        print(json.dumps(event, sort_keys=True), flush=True)


def run_job(task: str) -> None:
    api_url, api_key, api_secret = require_environment()
    headers = {
        "Modal-Key": api_key,
        "Modal-Secret": api_secret,
    }

    with httpx.Client(
        headers=headers,
        timeout=30.0,
        follow_redirects=True,
    ) as client:
        start_response = client.post(f"{api_url}{TASK_ENDPOINTS[task]}")
        start_payload = read_json(start_response)
        if start_response.status_code != 202:
            raise ClientError(
                f"Job submission failed with HTTP {start_response.status_code}: "
                f"{start_payload}"
            )

        job_id = start_payload.get("job_id")
        status_path = start_payload.get("status_url")
        if not isinstance(job_id, str) or not isinstance(status_path, str):
            raise ClientError("Job submission response is missing job information")
        if not status_path.startswith("/") or status_path.startswith("//"):
            raise ClientError("API returned an invalid status URL")

        status_url = urljoin(f"{api_url}/", status_path)
        print(
            f"Started {task} job {job_id}\nGPU ALLOCATION PENDING - This may take a few minutes...",
            flush=True,
        )

        while True:
            response = client.get(status_url)
            payload = read_json(response)
            print_updates(payload)

            if response.status_code == 202:
                time.sleep(retry_delay(response))
                continue

            if response.status_code == 200:
                if "result" not in payload:
                    raise ClientError("Completed job response is missing its result")
                print(json.dumps(payload["result"], indent=2, sort_keys=True))
                return

            status = payload.get("status", "unknown")
            raise ClientError(
                f"Job ended with HTTP {response.status_code} " f"and status {status!r}"
            )


def main() -> int:
    args = parse_args()
    try:
        run_job(args.task)
    except (ClientError, httpx.HTTPError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
