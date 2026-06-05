# LSTM Architectures Comparison

## Overview
This project compares five recurrent neural network architectures for multivariate time series forecasting using the Kaggle dataset `electric-power-consumption`.

The main goal is to compare multiple Long Short Term Memory (LSTM)-based models on the same dataset and produce results that support a quantitative performance comparison.

## Problem Statement
The task is to predict future power consumption for three zones based on historical power data and weather features. The code trains models on sliding windows of 144 timesteps and predicts the next 144 timesteps for each zone.

## Dataset
- Source: https://www.kaggle.com/datasets/fedesoriano/electric-power-consumption
- Target: `PowerConsumption_Zone1`, `PowerConsumption_Zone2`, `PowerConsumption_Zone3`
- Input features:
  - `Temperature`
  - `Humidity`
  - `WindSpeed`
  - `GeneralDiffuseFlows`
  - `DiffuseFlows`
  - `PowerConsumption_Zone1`
  - `PowerConsumption_Zone2`
  - `PowerConsumption_Zone3`
- Additional time features added in the code:
  - `hour_sin`, `hour_cos`
  - `dayofweek_sin`, `dayofweek_cos`
  - `month_sin`, `month_cos`

## Experimental Setup
- Sequence length: `SEQ_LEN = 144` timesteps
- Prediction horizon: next 144 timesteps
- Train/test split: 90% training data, 10% test data
- Scaling: MinMaxScaler on all inputs, separate scaler for targets
- Training metrics: MSE, MAE, R², MAPE
- Callbacks: `EarlyStopping` + `ReduceLROnPlateau`

## Model Architectures
The code compares the following five models:

1. **LSTM**
   - A classic long short-term memory model.
   - It processes the input sequence in a single direction, learning long-term dependencies.
   - Suitable for multivariate time series with complex temporal patterns.

2. **BiLSTM**
   - A bidirectional LSTM processes the sequence both forward and backward.
   - It can capture context from past and future positions within a window.
   - Useful when the full sequence is available and both directions add value.

3. **GRU**
   - Gated Recurrent Unit is a streamlined alternative to LSTM.
   - It uses fewer gates and parameters while still modeling long-range dependencies.
   - Often faster to train and can work well when model size is a concern.

4. **ConvLSTM**
   - This model first applies causal 1D convolutions, then an LSTM layer.
   - The convolutional layers capture local temporal and feature patterns before recurrence.
   - It is a hybrid architecture that can improve learning of short-term structure.

5. **LSTM + Attention**
   - A standard LSTM followed by an additive attention mechanism (`BahdanauAttention`).
   - Attention lets the model weight different timesteps differently when constructing predictions.
   - This can improve performance when some past positions are more relevant than others.

## What the Code Produces
The main script is `lstm_comp.py`.

When it runs, it generates:

- `results_summary.csv` — overall summary of each model
- `results_detailed.csv` — detailed metrics including per-zone scores
- `results_per_zone.csv` — long-form metrics for zone-level comparison
- `training_curves.png` — training and validation loss curves
- `metrics_comparison.png` — bar charts comparing key metrics
- `predictions.png` — predicted vs actual Zone 1 traces
- `radar.png` — radar chart comparing normalized performance
- `per_zone_rmse.png` — RMSE comparison by power zone

## Visual Results from `results/last`

### Training Curves
![Training Curves](results/last/training_curves.png)

### Metric Comparison
![Metric Comparison](results/last/metrics_comparison.png)

### Predictions vs Ground Truth (Zone 1)
![Predictions vs Ground Truth](results/last/predictions.png)

### Performance Radar
![Performance Radar](results/last/radar.png)

### RMSE by Power Zone
![RMSE by Power Zone](results/last/per_zone_rmse.png)

## Results Summary
The results in `results/last/results_summary.csv` show the final 10-epoch comparison. In that run:

- `4_ConvLSTM` performed best overall with the lowest RMSE (`2532.83 W`) and highest R² (`0.7648`).
- `1_LSTM` was the second-best model.
- `2_BiLSTM` and `5_LSTM_Attention` were competitive but slightly behind.
- `3_GRU` had the highest RMSE and the lowest R² among the five models.

A quick one-epoch comparison is also available in the root `results_summary.csv`, where `2_BiLSTM` temporarily ranked highest before the extended 10-epoch experiment.

## How to Interpret the Output Files
- `results_summary.csv`: Use this file for a quick model ranking and comparison across the most important metrics.
- `results_detailed.csv`: Contains both overall and per-zone metrics in one wide table.
- `results_per_zone.csv`: Use this for detailed per-zone analysis or charting in Excel/Sheets.
- `training_curves.png`: Shows how training and validation loss evolved for each model.
- `metrics_comparison.png`: Visualizes which models are strongest on RMSE, MAE, R², MAPE, training time, and parameter count.
- `predictions.png`: Visual comparison of predicted vs actual Zone 1 values.
- `radar.png`: A normalized performance radar for all models.
- `per_zone_rmse.png`: RMSE for each model split by power zone.

## Folder and Naming Conventions
The `results/` folder contains experiment variants and final outputs. Folder names follow this convention:

- `cf` = change to `CONV_FILTERS`
- `ck` = change to `CONV_KERNEL`
- `u`  = change to `UNITS`
- `10epochs` and `50epochs` indicate the number of training epochs used in that experiment
- `last` contains the last generated set of results and is usually the most representative run

## How to Run
1. Install dependencies from `requirements.txt`.
2. Place the dataset CSV in the project root as `powerconsumptiondata.csv`.
3. Run the script:

```bash
python lstm_comp.py
```

4. Review generated files inside `results/`.

## Notes
- The code uses `tensorflow` and `keras` for model definition and training.
- The dataset is transformed into a supervised forecasting problem using rolling windows of 144 timesteps.
- The output head uses `TimeDistributed(Dense(N_OUT))` so each timestep predicts the three target zones.

## Conclusion
This project demonstrates how multiple LSTM-style networks can be directly compared on the same multivariate forecasting dataset. The generated CSVs and images make it easy to analyze both overall model quality and zone-specific accuracy.
