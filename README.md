# Chromosomal Instability QCML API Client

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

Edit `.env` and input your credentials:

```dotenv
CHROM_API_KEY=wk-...
CHROM_API_SECRET=ws-...
```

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
