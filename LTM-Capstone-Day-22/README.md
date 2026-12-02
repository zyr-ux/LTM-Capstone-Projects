# Day 22 Capstone: Energy-Demand Forecasting with LSTM + Attention

## Overview

This project builds and evaluates an end-to-end multi-horizon energy-demand forecaster on a self-generated, multi-seasonal hourly series (`N = 17,472` hours) combining an upward trend, a 24-hour daily cycle, a 168-hour weekly cycle, a weekend dip, and Gaussian noise.

## Approach

1. **Sliding-Window Framing**: Converted the 1-D series into supervised `(168 -> 24)` windows (`X_all: (17281, 168)`, `y_all: (17281, 24)`).
2. **Chronological Split & Normalization**: Split chronologically into 70% train (`12,096`), 15% validation (`2,592`), and 15% test (`2,593`), standardizing with train-only statistics (`mu = 58.335`, `sigma = 8.689`).
3. **Seasonal-Naive Baseline**: Predicted the next 24 hours as the last 24 hours of each look-back window.
4. **Direct LSTM (`lstm_direct`)**: Single-layer `LSTM(48)` encoder with `Dropout(0.1)` and `Dense(24)` output (`10,776` parameters).
5. **LSTM + Self-Attention (`lstm_attention`)**: `LSTM(48, return_sequences=True)` followed by `Attention`, residual `LayerNormalization`, `GlobalAveragePooling1D`, `Dropout(0.1)`, and `Dense(24)` (`10,872` parameters).
6. **Evaluation & Visualization**: Scored all three models in original demand units (`MAE`, `RMSE`, `MAPE`) and plotted a 24-hour test window.

## Files

- `day22_capstone.ipynb`: Executed Jupyter notebook with all outputs, plots, and written analysis.
- `README.md`: Project summary and results.

## Results (Test Set)

| Model | MAE | RMSE | MAPE | dMAE vs. Baseline |
| :--- | :---: | :---: | :---: | :---: |
| `seasonal-naive` | 3.232 | 3.869 | 4.45% | — |
| `lstm` | **3.029** | **3.798** | **4.08%** | **-0.203** |
| `lstm+attention` | 4.544 | 6.189 | 6.15% | +1.312 |

## How to Run

```bash
uv run jupyter nbconvert --to notebook --execute --inplace LTM-Capstone-Day-22/day22_capstone.ipynb
```
