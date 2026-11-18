# Chrom API Client

This directory contains a standalone command-line client for starting and
monitoring QCML classification and regression jobs.

## Installation

Requirements:

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)

Use this directory as the project root:

```bash
cd chrom_client
uv sync
```

## Environment setup

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` and provide the deployed API URL and Modal Proxy Token credentials:

```dotenv
CHROM_API_URL=https://your-deployed-url.modal.run
CHROM_API_KEY=wk-...
CHROM_API_SECRET=ws-...
```

The key and secret are the Proxy Token values created for the API environment.
See the [web API authentication instructions](../app/README.md#authentication)
for how to obtain and authorize them. The `.env` file is ignored by Git and
must not be committed.

## Usage

Start a classification job and print progress events until it completes:

```bash
uv run main.py classification
```

Start a regression job:

```bash
uv run main.py regression
```

The client prints each progress event as JSON and prints the final evaluation
result when the job completes. It exits with a nonzero status if submission,
polling, or training fails.
