from utils.qcml_client import run_job, ClientError
import httpx
import sys

TASK_NAME = "classification"


def main() -> int:
    try:
        run_job(TASK_NAME)
    except (ClientError, httpx.HTTPError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
