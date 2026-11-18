# QCML Chromosomal Instability 

This project contains scripts to obtain results for QCML and benchmark models corresponding to the under-review Chromosomal Instability Paper from Qognitive.

## Installation

Requirements:

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)

Use this directory as the project root:

```bash
cd chrom-client
uv sync
```

## Environment Setup

The required API keys are already set up for you in `.env`. 

## Usage

### Benchmarks

Run the benchmark models for classification or regression tasks with their respective scripts:

```bash
uv run classification_benchmark.py
uv run regression_benchmark.py
```

Use the built in API client for QCML to launch classification or regression jobs:

```bash
uv run classification_qcml.py
uv run regression_qcml.py
```

The client prints each progress event as JSON and prints the final evaluation
result when the job completes. It exits with a nonzero status if submission,
polling, or training fails.
