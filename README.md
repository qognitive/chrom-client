# QCML Chromosomal Instability 

This repository contains the code for the experiments in the paper "Quantum Cognition Machine Learning for Forecasting Chromosomal Instability".

The models predict LST (large-scale state transitions), a marker of chromosomal instability. In the classification setup, LST is binarized with a threshold of 12 (LST > 12). All models are evaluated with 5-fold RepeatedGroupKFold cross-validation (5 repeats), grouped by case_number so that samples from the same case never appear in both train and validation folds.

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
uv run training_scripts/classification_benchmark.py
uv run training_scripts/regression_benchmark.py
```

Use the built in API client for QCML to launch classification or regression jobs:

```bash
uv run training_scripts/classification_qcml.py
uv run training_scripts/regression_qcml.py
```

The client prints each progress event as JSON and prints the final evaluation
result when the job completes. It exits with a nonzero status if submission,
polling, or training fails.

## Project structure

- `data/`: contains `data.pkl`, the preprocessed dataset used by all scripts. It holds the input
features, the `LST` target, and `case_number`, which is used to group samples during cross-validation.
- `training_scripts/`: one script per experiment, covering the classification and regression
setups, each with benchmark models and QCML:

| Script                        | Setup                                               | Models                                                                                                                              |
| ----------------------------- | --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `classification_benchmark.py` | Classification (`LST > 12`)                         | Benchmark classifiers: Logistic Regression, KNN, SVM, Random Forest, MLP, AdaBoost, Naive Bayes, XGBoost, CatBoost, optional TabPFN |
| `classification_qcml.py`      | Classification (`LST > 12`)                         | QCML classifier                                                                                                                     |
| `regression_benchmark.py`     | Regression on LST, thresholded at 12 for evaluation | Benchmark regressors: Linear Regression, Elastic Net, KNN, SVM, Random Forest, MLP, AdaBoost, XGBoost, CatBoost, optional TabPFN    |
| `regression_qcml.py`          | Regression on LST, thresholded at 12 for evaluation | QCML regressor trained with a combined L1 and threshold-classification loss.                                                        |

TabPFN is disabled by default (`INCLUDE_TABPFN = False`) because it requires login credentials. Set it
to `True` in the benchmark scripts to include it.
