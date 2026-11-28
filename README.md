# XAU/USD Gold Price Prediction with LSTM

Predicting the next-day closing price of gold (XAU/USD) from the previous 60 daily closing prices, using a stacked LSTM network built with TensorFlow/Keras.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12QQ1QrCz2eGswYRS-1BZO735n1uz_Wd0)

| | |
|---|---|
| **Task** | Univariate time-series regression (next-day close) |
| **Model** | 2-layer stacked LSTM (64 → 32 units) + Dense head, 29,857 parameters |
| **Data** | Daily XAU/USD, 2004-06-11 to 2025-03-20 (5,336 trading days) |
| **Test result** | MAE **44.96 USD**, MAPE **1.85 %** |

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [Conclusion](#6-conclusion)
7. [How to Run](#7-how-to-run)

---

## 1. Introduction

Gold is one of the most-watched assets in the world. Investors treat it as a safe haven during crises, central banks hold it as a reserve, and its price reacts to interest rates, inflation, the strength of the US dollar and geopolitical events. Its price is recorded every trading day, so the history forms a **time series**: an ordered sequence in which each value depends on the values that came before it.

Ordinary feed-forward networks treat each input independently and have no notion of order. **Recurrent Neural Networks (RNNs)** are designed for sequences: they read the input one step at a time and carry a hidden state forward, so earlier steps can influence later ones. Plain RNNs, however, struggle to remember information across long sequences because of the *vanishing gradient* problem.

**Long Short-Term Memory (LSTM)** networks solve this with a cell state controlled by three gates:

- **Forget gate**: decides what old information to discard.
- **Input gate**: decides what new information to store.
- **Output gate**: decides what part of the memory to expose as output.

This makes LSTM a natural choice for learning patterns in price history. This project applies an LSTM to roughly 21 years of daily gold prices and evaluates how well it predicts the next day's closing price.

## 2. Case Description

**Problem.** Given the closing prices of the last 60 trading days, predict the closing price of the next trading day.

```
[ Close(t-60), Close(t-59), ..., Close(t-1) ]  ──►  LSTM  ──►  Close(t)
```

**Type of problem.** This is a **regression** problem, not classification: the output is a continuous number (a price in USD). For that reason the model uses:

- **Loss:** Mean Squared Error (MSE) instead of categorical cross-entropy.
- **Metric:** Mean Absolute Error (MAE) instead of accuracy.
- **Final evaluation:** MAE and MAPE (Mean Absolute Percentage Error) in USD after converting predictions back to the original price scale.

**Scope.** The model uses only the past closing price (a *univariate* model). It does not see news, interest rates or other markets, so it can only learn patterns contained in the price itself. The project is for learning purposes and is **not investment advice**.

## 3. Data Description

### Source

| | |
|---|---|
| Dataset | [ZombitX64/xauusd-gold-price-historical-data-2004-2025](https://huggingface.co/datasets/ZombitX64/xauusd-gold-price-historical-data-2004-2025) (Hugging Face) |
| File | `XAU_1d_data.jsonl` (daily candles, JSON Lines format) |
| Raw size | 5,383 rows, 2004-06-11 to 2025-09-30 |
| Used in this project | 5,336 rows, 2004-06-11 to **2025-03-20** (filtered by date) |
| Missing values | None |

### Columns

| Column | Description |
|---|---|
| `Date` | Trading day, format `YYYY.MM.DD HH:MM` |
| `Open` | Price at the start of the day (USD per troy ounce) |
| `High` | Highest price during the day |
| `Low` | Lowest price during the day |
| `Close` | Price at the end of the day, **the only column used as model input and target** |
| `Volume` | Trading volume reported by the data source |

### Summary statistics (5,336 rows used)

| | Open | High | Low | Close |
|---|---:|---:|---:|---:|
| Mean | 1,331.85 | 1,341.56 | 1,321.98 | 1,332.10 |
| Std | 516.89 | 520.18 | 513.80 | 517.24 |
| Min | 382.80 | 384.80 | 381.10 | 382.80 |
| Median | 1,290.91 | 1,296.78 | 1,282.68 | 1,290.97 |
| Max | 3,048.35 | 3,057.26 | 3,025.52 | 3,047.16 |

### Price history

![XAU/USD closing price 2004-2025](images/close_price.png)

The closing price rose from about 380 USD in 2004 to a peak of about 1,900 USD in 2011, fell and moved sideways between roughly 1,050 and 1,400 USD from 2013 to 2019, then climbed again. Since 2024 it has risen sharply to new all-time highs above 3,000 USD.

### Preprocessing

1. **Parse and sort dates.** `Date` is read as text and converted with an explicit format, then the rows are sorted chronologically.
2. **Normalize.** `Close` is scaled to the 0–1 range with `MinMaxScaler` (min 382.80 → 0, max 3,047.16 → 1). Neural networks train more stably on small, similarly scaled values.
3. **Sliding window.** Each sample is 60 consecutive scaled closes, and its label is the 61st. This produces 5,276 samples with shape `(60, 1)`.
4. **Chronological split (80 / 10 / 10, `shuffle=False`).** Shuffling is turned off so the model never trains on the future and is tested on the past.

| Set | Samples | Target dates | Close range (USD) |
|---|---:|---|---|
| Train | 4,220 | 2004-09-07 to 2021-02-16 | 397.60 – 2,063.25 |
| Validation | 528 | 2021-02-17 to 2023-03-03 | 1,622.40 – 2,050.15 |
| Test | 528 | 2023-03-06 to 2025-03-20 | 1,813.05 – 3,047.16 |

## 4. Performance Analysis

### Model architecture

| Layer | Output shape | Parameters | Role |
|---|---|---:|---|
| LSTM (64, `return_sequences=True`) | (None, 60, 64) | 16,896 | Reads the 60-day sequence, outputs a vector for every time step |
| LSTM (32) | (None, 32) | 12,416 | Summarises the sequence into one vector |
| Dense (16, ReLU) | (None, 16) | 528 | Non-linear combination of learned features |
| Dense (1) | (None, 1) | 17 | Predicted next-day close (scaled) |
| **Total** | | **29,857** | |

Training setup: Adam optimizer (learning rate 0.001), MSE loss, MAE metric, 20 epochs, batch size 32.

### Training process

![Training and validation loss / MAE](images/training_curves.png)

| Epoch | Train loss (MSE) | Train MAE | Val loss (MSE) | Val MAE |
|---:|---:|---:|---:|---:|
| 1 | 4.90e-3 | 0.0332 | 2.43e-4 | 0.0127 |
| 5 | 1.27e-4 | 0.0082 | 1.73e-4 | 0.0104 |
| 10 | 1.14e-4 | 0.0078 | 2.02e-4 | 0.0117 |
| 15 | 9.51e-5 | 0.0073 | 1.05e-4 | 0.0080 |
| 20 | 9.06e-5 | 0.0070 | 1.00e-4 | 0.0079 |

- Training loss drops sharply after the first epoch and then decreases slowly. Most of the learning happens in epoch 1.
- Validation loss ends lower than it starts (2.43e-4 → 1.00e-4), and training and validation curves stay close together, so there is **no clear sign of overfitting** within 20 epochs.
- Validation MAE fluctuates (spikes at epochs 7, 10–12 and 19). With a fixed learning rate and no early stopping, the final weights are simply those of epoch 20, not necessarily the best epoch.

### Test results

| Metric | Value |
|---|---:|
| Test loss (MSE, scaled) | 0.000501 |
| Test MAE (scaled) | 0.0169 |
| **MAE in USD** | **44.96 USD** |
| **MAPE** | **1.85 %** |

![Actual vs predicted price on the test set](images/actual_vs_prediction.png)

**What the numbers say.** On average the prediction is about 45 USD (1.85 %) away from the actual price. From the plot:

- **2023 to early 2024 (≈1,800–2,100 USD):** the prediction follows the actual price closely. This range is similar to what the model saw during training.
- **From March 2024 onward (≈2,200–3,050 USD):** the prediction stays consistently **below** the actual price, and the gap widens as the price climbs. By March 2025 the gap is over 150 USD.
- **Lag:** the prediction curve looks like the actual curve shifted one or two days to the right. The model reacts to moves after they happen rather than anticipating them.

**Why it underpredicts.** The highest close in the training set is 2,063.25 USD (≈0.63 on the 0–1 scale). The test period reaches 3,047.16 USD (1.0 on the scale). Most of the test period therefore lies in a range the model **never saw during training**, and neural networks extrapolate poorly outside their training range. Test MSE (5.0e-4) is about five times the final validation MSE (1.0e-4), which matches this explanation: the validation period stayed within the trained range, the test period did not.

**Comparison with a naive baseline.** A useful sanity check for price prediction is the *naive forecast*: "tomorrow's close equals today's close". On the same test days:

| Method | MAE (USD) | MAPE |
|---|---:|---:|
| Naive forecast (yesterday's close) | 15.35 | 0.67 % |
| LSTM (this project) | 44.96 | 1.85 % |

The LSTM's error is about three times that of the naive baseline. A low MAPE alone does not show that a model is useful, because daily gold prices barely change from one day to the next (about 10 USD on average). Beating this baseline is the real target for future work.

**Next-day prediction.** Using the last 60 days up to 2025-03-20 (close: 3,044.47 USD), the model predicts **2,896.51 USD** for the next trading day, a drop of about 148 USD (−4.9 %). This should be read as the same systematic underprediction seen in the test plot, not as a real signal of a price drop.

### Limitations and possible improvements

| Limitation | Possible improvement |
|---|---|
| Model cannot extrapolate to prices above the training range | Predict daily **returns** or price differences instead of the raw price; these stay in a similar range regardless of price level |
| `MinMaxScaler` is fitted on the full dataset before splitting, so min/max values from the test period leak into preprocessing | Fit the scaler on the training set only, then `transform` validation and test |
| Fixed 20 epochs, final weights may not be the best | `EarlyStopping(restore_best_weights=True)` and `ReduceLROnPlateau` callbacks |
| Only the closing price is used | Add `Open`, `High`, `Low`, `Volume`, moving averages or other indicators as extra features |
| No baseline in the original notebook | Always report a naive baseline next to the model's score |

## 5. Coding

The complete notebook is available in this repository ([`xauusd_gold_price_prediction_LSTM.ipynb`](xauusd_gold_price_prediction_LSTM.ipynb)) and on [Google Colab](https://colab.research.google.com/drive/12QQ1QrCz2eGswYRS-1BZO735n1uz_Wd0). The main steps are below.

### 5.1 Import libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
```

### 5.2 Load dataset

```python
data_path = 'https://huggingface.co/datasets/ZombitX64/xauusd-gold-price-historical-data-2004-2025/resolve/main/XAU_1d_data.jsonl'
# convert_dates=False: keep dates as text first so pandas does not convert them automatically
df = pd.read_json(data_path, lines=True, dtype={'Date': str}, convert_dates=False)
df['Date'] = pd.to_datetime(df['Date'], format='%Y.%m.%d %H:%M')
df = df.sort_values('Date').reset_index(drop=True)
df = df[df['Date'] <= '2025-03-20'].reset_index(drop=True)

print('Number of rows:', len(df))
print('Range        :', df['Date'].min().date(), 'to', df['Date'].max().date())
df.tail()
```

```
Number of rows: 5336
Range        : 2004-06-11 to 2025-03-20
```

### 5.3 Visualize closing price

```python
plt.figure(figsize=(12, 4))
plt.plot(df['Date'], df['Close'])
plt.title('XAU/USD Closing Price')
plt.ylabel('Price (USD)')
plt.xlabel('Year')
plt.show()
```

### 5.4 Preprocessing: normalization

```python
close_price = df['Close'].values.reshape(-1, 1)
# MinMaxScaler -> scale prices to 0-1 (lowest = 0, highest = 1)
scaler = MinMaxScaler()
close_scaled = scaler.fit_transform(close_price)
```

### 5.5 Preprocessing: sliding window

```python
window = 60
x_list = []
y_list = []

for i in range(window, len(close_scaled)):
    x_list.append(close_scaled[i-window:i])   # previous 60 days
    y_list.append(close_scaled[i])            # next day

x = np.array(x_list)
y = np.array(y_list)

print('x shape:', x.shape)   # (5276, 60, 1)
print('y shape:', y.shape)   # (5276, 1)
```

### 5.6 Split dataset

```python
# shuffle=False keeps chronological order: train = oldest, test = newest
X_train, X_temp, y_train, y_temp = train_test_split(x, y, test_size=0.2, shuffle=False)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, shuffle=False)

X_train = X_train.astype(np.float32)
X_val = X_val.astype(np.float32)
X_test = X_test.astype(np.float32)

print('Train:', X_train.shape)   # (4220, 60, 1)
print('Val  :', X_val.shape)     # (528, 60, 1)
print('Test :', X_test.shape)    # (528, 60, 1)
```

### 5.7 Model architecture

```python
model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, return_sequences=True, input_shape=(window, 1)),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1),
])

model.summary()

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='mse',
              metrics=['mae'])
```

### 5.8 Training

```python
history = model.fit(X_train, y_train,
                    epochs=20,
                    batch_size=32,
                    validation_data=(X_val, y_val))
```

```python
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training loss')
plt.plot(history.history['val_loss'], label='Validation loss')
plt.ylabel('Loss (MSE)')
plt.xlabel('Epochs')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Training MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.ylabel('MAE')
plt.xlabel('Epochs')
plt.legend()

plt.show()
```

### 5.9 Evaluation on test data

```python
score = model.evaluate(X_test, y_test)
print(f'Test Loss (MSE): {score[0]}')
print(f'Test MAE       : {score[1]}')

prediction = model.predict(X_test)

# inverse_transform converts 0-1 values back to USD prices
prediction_usd = scaler.inverse_transform(prediction)
actual_usd = scaler.inverse_transform(y_test)

# MAE in USD -> average absolute difference between predicted and actual price
mae_usd = np.mean(np.abs(actual_usd - prediction_usd))
# MAPE -> average error as a percentage
mape = np.mean(np.abs((actual_usd - prediction_usd) / actual_usd)) * 100
print(f'MAE in USD : {mae_usd:.2f} USD')
print(f'MAPE       : {mape:.2f} %')
```

```
Test Loss (MSE): 0.0005013211048208177
Test MAE       : 0.01687435805797577
MAE in USD : 44.96 USD
MAPE       : 1.85 %
```

```python
test_dates = df['Date'].values[-len(y_test):]
plt.figure(figsize=(12, 4))
plt.plot(test_dates, actual_usd, label='Actual price')
plt.plot(test_dates, prediction_usd, label='LSTM prediction')
plt.title('Actual vs Predicted Price (Test Data)')
plt.ylabel('Price (USD)')
plt.xlabel('Date')
plt.legend()
plt.show()
```

### 5.10 Predict the next day

```python
# Take the last 60 prices
last_60_days = close_scaled[-window:].reshape(1, window, 1).astype(np.float32)

# Predict the next day's price, then convert back to USD
next_price = scaler.inverse_transform(model.predict(last_60_days))

print('Last data date     :', df['Date'].iloc[-1].date())
print(f"Last close         : {df['Close'].iloc[-1]:.2f} USD")
print(f'Next-day prediction: {next_price[0][0]:.2f} USD')
```

```
Last data date     : 2025-03-20
Last close         : 3044.47 USD
Next-day prediction: 2896.51 USD
```

> Results can differ slightly between runs because LSTM weights are initialised randomly. Call `tf.keras.utils.set_random_seed(42)` before building the model for reproducible results.

## 6. Conclusion

- LSTM can be applied to gold price prediction because the price is sequential data. The model uses the pattern of the previous 60 days to predict the next day.
- The model reaches a test MAE of 44.96 USD (MAPE 1.85 %). It tracks the price well while the price stays inside the range seen during training, but consistently underpredicts once gold rises above that range in 2024–2025.
- A naive "same as yesterday" forecast scores better (MAE 15.35 USD), so the current model is a working starting point rather than a useful forecasting tool. Predicting returns instead of raw prices, fitting the scaler on training data only and adding early stopping are the most promising next steps.
- Gold prices are driven by many outside factors (news, interest rates, economic conditions), so this project is for learning purposes only and is **not investment advice**.

## 7. How to Run

**Google Colab (recommended):** open the [Colab notebook](https://colab.research.google.com/drive/12QQ1QrCz2eGswYRS-1BZO735n1uz_Wd0) and select *Runtime → Run all*. The dataset is downloaded directly from Hugging Face, so no upload is needed.

**Locally:**

```bash
git clone https://github.com/Maesticc/xauusd-gold-price-prediction-LSTM.git
cd xauusd-gold-price-prediction-LSTM
pip install -r requirements.txt
jupyter notebook xauusd_gold_price_prediction_LSTM.ipynb
```

## Repository Structure

```
xauusd-gold-price-prediction-LSTM/
├── README.md                                   # This documentation
├── xauusd_gold_price_prediction_LSTM.ipynb     # Full notebook (code + outputs)
├── requirements.txt                            # Python dependencies
└── images/
    ├── close_price.png                         # Closing price 2004-2025
    ├── training_curves.png                     # Loss and MAE per epoch
    └── actual_vs_prediction.png                # Test set: actual vs predicted
```
