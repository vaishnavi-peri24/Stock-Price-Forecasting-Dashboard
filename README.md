![header](https://capsule-render.vercel.app/api?type=waving&height=300&color=ca5cdd&text=Stock%20Price%20Forecasting%20&desc=%20-Vaishnavi%20Peri%20&descAlign=76&descAlignY=58&descSize=30&fontAlign=50&fontAlignY=31&animation=twinkling)

# Stock Price Forecasting

A machine learning project for forecasting stock prices using  Prophet and LSTM models. The project includes data fetching, model training, evaluation, and an interactive dashboard built with Streamlit.

---

## Features

- **Data Fetching:** Download historical stock data using Yahoo Finance.
- **Model Training:** Train Prophet and LSTM models for time series forecasting.
- **Evaluation:** Compute RMSE, MAE, MAPE, and direction accuracy for each model.
- **Visualization:** Interactive dashboard with pastel gradient background and rolling RMSE plots.
- **Extensible:** Easily add new models or features.

---

## Project Structure

```
Stock_Price_Forecasting/
│
├── data_fetch.py           # Script to fetch and save stock data
├── train_lstm.py           # Train and evaluate LSTM model
├── app.py                  # Streamlit dashboard
├── utils.py                # Utility functions (metrics, data split, etc.)
├── models/                 # Saved models and predictions
├── data/                   # Downloaded stock data
├── .streamlit/
│   └── config.toml         # Streamlit theme configuration
└── README.md               # Project documentation
```

---

## Setup

1. **Clone the repository:**
    ```sh
    git clone <repo-url>
    cd Stock_Price_Forecasting
    ```

2. **Install dependencies:**
    ```sh
    pip install -r requirements.txt
    ```

3. **(Optional) Set up Streamlit theme:**
    - Edit `.streamlit/config.toml` for custom colors.

---

## Usage

### 1. Fetch Data

```sh
python data_fetch.py AAPL
```

### 2. Train Models

```sh
python train_arima.py --ticker AAPL
python train_lstm.py --ticker AAPL
```

### 3. Launch Dashboard

```sh
streamlit run app.py
```

---

## Customization

- **Change Ticker:** Use the sidebar in the dashboard or pass `--ticker` argument to scripts.
- **Adjust Model Parameters:** Edit script arguments or code for sequence length, epochs, etc.
- **Change Theme:** Modify `.streamlit/config.toml` and the CSS in `app.py`.

---

## Example
### Actual vs. Predictions
![Dashboard Screenshot](images/AAPL_actual_vs_prediction.png) 
### Accuracy Metrics
![Dashboard Screenshot](images/metrics.png) 
### Rolling RMSE
![Dashboard Screenshot](images/Rolling_RMSE.png) 
### Stock forecast Dashboard
![Dashboard Screenshot](images/stock_forecast_dashboard.png) 

---

## Requirements

- Python 3.8+
- pandas, numpy, scikit-learn, yfinance, prophet, pmdarima, tensorflow, streamlit, plotly

---

## License

MIT License

---

## Acknowledgements

- [Yahoo Finance](https://finance.yahoo.com/) for stock data
- [Streamlit](https://streamlit.io/) for the dashboard
- [Prophet](https://facebook.github.io/prophet/) for time series models

### Connect with Me 

<p align="center">
<a href="https://www.linkedin.com/in/vaishnavi-peri-7aa9a6301/"><img alt="Static Badge" src="https://img.shields.io/badge/Vaishnavi-LinkedIn-blue?style=flat&logo=linkedIn&labelColor=orange">
</a>
<a href="vaishnaviperi04@gmail.com"><img alt="Static Badge" src="https://img.shields.io/badge/%F0%9F%93%A7Gmail-Vaishnavi-red?style=flat&logo=linkedIn&labelColor=orab">
</a>
</p>

![Footer](https://capsule-render.vercel.app/api?type=waving&height=290&color=a000c8&text=Let’s%20build%20something%20great&textBg=false&section=footer&fontSize=45&desc=©%20Vaishnavi%20Peri%20•%20Last%20updated:%202025-10-1&descAlignY=95&descAlign=50)
