# NVIDIA (NVDA) Stock Price Prediction and Time Series Analysis

This project is an end-to-end time series forecasting study designed to predict the historical stock prices of **NVIDIA (NVDA)** using data fetched via the Yahoo Finance (`yfinance`) API[cite: 2].

The time series methodologies and data preprocessing philosophy implemented in this project leverage the theoretical framework and data standardization principles established in our previous sentiment analysis pipeline, which is documented in **"Sentiment-Analysis.pdf"**.

## 📋 Project Overview & Workflow

The pipeline structures the time series analysis and forecasting process through the following key stages:

1. **Data Acquisition:** Historical daily market data (`Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume`) for NVIDIA between 01-01-2019 and 09-30-2024 was extracted[cite: 2].
2. **Preprocessing & Indexing:** The date column was converted to a `DatetimeIndex` format to accurately establish the temporal baseline[cite: 2]. `Adj Close` (Adjusted Closing Price) was selected as the target variable for all analytical and modeling steps[cite: 2].
3. **Windowing / Feature Engineering:** To transform the time series into a supervised learning problem, a rolling window approach was applied[cite: 2]. The data was refactored into a multi-column dataframe where the model takes the past 3 days of prices ($Target_{-3}, Target_{-2}, Target_{-1}$) as features to predict the next day's price ($Target$)[cite: 2].
4. **Data Splitting:** To preserve the chronological integrity of the time series, sequential partitioning was performed rather than random shuffling[cite: 2]:
   * **80% Training:** Used for the network to learn weights and biases[cite: 2].
   * **10% Validation:** Used for hyperparameter optimization and tracking loss convergence[cite: 2].
   * **10% Testing:** Used to evaluate final model performance on entirely unseen future data[cite: 2].
5. **Architectural Modeling:** A deep neural network architecture utilizing **Long Short-Term Memory (LSTM)** layers was implemented to capture the sequential dependencies, temporal patterns, and macro trends inherent in the financial asset[cite: 2].

---

## 🛠️ Tech Stack & Libraries

* **Python 3.12+**[cite: 2]
* **Financial Data Extraction:** `yfinance`[cite: 2]
* **Data Manipulation:** `pandas`, `numpy`[cite: 2]
* **Deep Learning Framework:** `tensorflow` (Keras API)[cite: 2]
* **Timezone & Temporal Management:** `pytz`, `datetime`[cite: 2]
* **Visualization:** `matplotlib`[cite: 2]

---

## 🧠 Model Architecture

The deep learning model is an advanced recurrent architecture optimized for processing sequential numerical steps:

* **Input Layer:** Accepts sequence dimensions mapped to `(Window_Size, Features)`, matching our `(3, 1)` window configuration[cite: 2].
* **LSTM Layer:** Comprises 64 hidden units to capture internal memory states, processing temporal context and asset momentum[cite: 2].
* **Dense Layers:** Features consecutive fully connected hidden layers with 32 neurons each, mapping non-linear relations through `ReLU` activation[cite: 2].
* **Output Layer:** Features a single linear neuron output layer optimized for continuous financial value regression[cite: 2].

### Compilation Setup:
* **Loss Function:** Mean Squared Error (MSE)[cite: 2]
* **Optimizer:** Adam Optimizer (`learning_rate=0.001`)[cite: 2]
* **Metrics:** Mean Absolute Error (MAE)[cite: 2]

---

## 📊 Training Run & Performance Results

The model was trained over 100 epochs[cite: 2]. Both the training loss and validation loss decreased gracefully without exhibiting indicators of overfitting, demonstrating robust convergence:

* **Epoch 1:** `loss: 504.6160` - `mean_absolute_error: 21.7250`[cite: 2]
* **Epoch 100:** `loss: 0.4128` - `mean_absolute_error: 0.4586`[cite: 2]
* **Final Validation Score:** `val_loss: 0.9481` - `val_mean_absolute_error: 0.7670`[cite: 2]

Visualizations tracking predictions against target observations verify that the model closely trails actual market trends across all splits, exhibiting minimal variance[cite: 2].
