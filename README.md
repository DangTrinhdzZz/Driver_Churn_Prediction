# Green SM – Driver Churn Prediction

A research project for predicting taxi-level trip inactivity within the next 30 days.

## Research objective

Estimate the probability that a taxi becomes inactive during the following 30-day period.

## Dataset source

UCI Taxi Service Trajectory Prediction Challenge dataset (UCI Dataset ID 339).

## Main modeling approach

A modular Python pipeline will prepare trajectory data, engineer behavioral features, apply temporal splits, and compare baseline and gradient-boosting models.

## Project structure

- `src/`: reusable data, target, feature, split, baseline, training, evaluation, and explainability modules.
- `notebooks/`: experiment orchestration notebooks (`01_data_preparation.ipynb` to `06_explainability.ipynb`).
- `tests/`: `pytest` unit tests using small synthetic toy datasets.
- `data/`: raw, processed, and feature datasets.
- `models/`, `results/`, `figures/`, `logs/`: generated project artifacts.
