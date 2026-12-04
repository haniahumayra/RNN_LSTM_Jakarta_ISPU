# Jakarta Air Pollution Index (ISPU) Forecasting with RNN and LSTM

Forecasting the next-day Air Pollution Standard Index (ISPU) in Jakarta using SimpleRNN and LSTM, compared against a persistence baseline.

**Notebook:** `RNN_LSTM_Jakarta_ISPU_Kaggle.ipynb` | **Open in Colab:** `<paste your Colab link here>`

---

## Table of Contents
1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

---

## 1. Introduction

Recurrent Neural Networks (RNN) and Long Short-Term Memory (LSTM) networks are designed for sequential data, where the order of values matters. An RNN passes a hidden state from one time step to the next. An LSTM adds gates that decide what to remember and what to forget, which helps it keep information over longer sequences.

This project applies both models to a real case: **forecasting air pollution in Jakarta**. The goal is to compare SimpleRNN and LSTM, and to check honestly whether they beat a simple baseline.

## 2. Case Description

**Problem.** Jakarta often has poor air quality. Indonesia reports it with the Air Pollution Standard Index (ISPU). Predicting tomorrow's ISPU helps people plan outdoor activity and gives an early signal for health warnings.

**Task.** Time series regression: use the last **30 days** of pollutant data to predict the **next day's ISPU** (`max`).

**Models compared.**

| Model | Description |
|---|---|
| Persistence (baseline) | Tomorrow's ISPU = today's ISPU |
| SimpleRNN | 2 recurrent layers (64, 32 units) + Dropout + Dense |
| LSTM | Same architecture, with LSTM layers |

**Metrics.** RMSE and MAE, in ISPU index points (lower is better).

## 3. Data Description

- **Source:** [Air Quality Index in Jakarta (Kaggle)](https://www.kaggle.com/datasets/senadu34/air-quality-index-in-jakarta-2010-2021), originally from Satu Data Jakarta.
- **File used:** `ispu_dki1.csv` (station DKI1).
- **Coverage:** daily records from 2010 to early 2025.

| Column | Meaning |
|---|---|
| `tanggal` | Date |
| `pm25`, `pm10` | Particulate matter |
| `so2`, `co`, `o3`, `no2` | Gas pollutants |
| `max` | Final ISPU value (**target**) |
| `categori` | ISPU category (BAIK, SEDANG, TIDAK SEHAT, TIDAK ADA DATA) |

**Preprocessing**
- Convert dates and numeric columns, make the series daily, fill small gaps with interpolation.
- Drop columns with more than 30% missing values.
- Chronological split: first 80% for training, last 20% for testing (no shuffling).
- MinMax scaling fitted on training data only to avoid leakage.
- Sliding windows: input shape `(samples, 30 days, number of features)`.

**EDA findings**
- ISPU mostly stays between about 25 and 125, with rare spikes near 200. There is no clear long-term trend.
- Pollution is lowest in January and December (about 51-53) and highest from July to October (about 71), matching the dry and rainy seasons.
- Most days are in the SEDANG (moderate) category, followed by BAIK (good). TIDAK SEHAT days are rare.
- Some values are 0 and there is a flat period from early 2022 to early 2023. Both are likely missing or invalid records (see limitations).

<!-- Add your screenshots here, for example: -->
<!-- ![ISPU over time](figures/ispu_time.png) -->
<!-- ![ISPU by month](figures/ispu_month.png) -->
<!-- ![ISPU category](figures/ispu_category.png) -->

## 4. Performance Analysis

### Test set results

| Model | RMSE | MAE |
|---|---|---|
| **Persistence** | **11.53** | **7.25** |
| SimpleRNN | 17.93 | 15.61 |
| LSTM | 24.89 | 22.30 |

### Analysis

- **Persistence is the best model.** Daily ISPU changes slowly, so yesterday's value is already a strong predictor. Neither neural network beat it.
- **RNN vs LSTM is not stable.** In an earlier run LSTM was better than SimpleRNN (RMSE 15.54 vs 19.31), and in this run it was worse. Neural network training is random, so a single run is not enough to rank them.
- **LSTM predictions were almost flat and too low** (about 55-60 when actual ISPU was 75-95). The model mostly learned the average level. Its validation loss stopped improving early, so it may be underfitting.
- **SimpleRNN followed the ups and downs better**, but also missed sudden spikes above 100.
- **Validation loss curves.** SimpleRNN was unstable (loss jumps up and down), while LSTM decreased more smoothly. The two curves ended close to each other (about 0.008), so validation loss alone could not separate them.

<!-- ![Validation loss](figures/val_loss.png) -->
<!-- ![Actual vs predicted](figures/actual_vs_pred.png) -->

### Limitations
- Zero values and the flat 2022-2023 period (filled by interpolation) likely fall in the test set and can make the baseline look better than it would on real data.
- Only one station and daily data are used.
- Results come from a single run per model.

### Possible improvements
- Replace 0 values with missing values and remove the flat period before training.
- Increase `patience` and `epochs`, and average results over several seeds.
- Add features such as month and weather (rain, wind).
- Forecast several days ahead, where persistence becomes weaker.
- Try Bidirectional LSTM or GRU.

## 5. Coding

### Repository structure
```
.
├── RNN_LSTM_Jakarta_ISPU_Kaggle.ipynb   # main notebook (Google Colab)
├── figures/                             # plots used in this README
└── README.md
```

### How to run
1. Open the notebook in Google Colab (link at the top).
2. Run all cells (`Runtime > Run all`). The dataset is downloaded with `kagglehub`.
3. If the download asks for login, download `ispu_dki1.csv` from Kaggle, upload it to Colab, and set `CSV = "ispu_dki1.csv"`.

### Requirements
`tensorflow`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `kagglehub`

### Notebook workflow
**Data Preprocessing** -> **EDA** -> **Modeling** -> **Evaluate**

### Key code

Sliding windows (30 days -> next day):
```python
WINDOW = 30

def make_windows(X, y, window):
    Xs, ys = [], []
    for i in range(window, len(X)):
        Xs.append(X[i-window:i])
        ys.append(y[i, 0])
    return np.array(Xs), np.array(ys)
```

Model (the same builder is used for both layers):
```python
def build_model(layer):          # layer = SimpleRNN or LSTM
    model = Sequential([
        layer(64, return_sequences=True, input_shape=(WINDOW, len(FEATURES))),
        Dropout(0.2),
        layer(32),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

early_stop = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
```

Evaluation against the persistence baseline:
```python
persist = np.concatenate([[train_df[TARGET].iloc[-1]], y_true[:-1]])   # tomorrow = today
```

### References
- Dataset: Air Quality Index in Jakarta, Kaggle (senadu34), source Satu Data Jakarta.
- Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*.
