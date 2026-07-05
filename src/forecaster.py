import os
import pandas as pd
import numpy as np
import logging
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import MinMaxScaler

os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    filename='logs/forecasting_models.log',
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s]: %(message)s'
)

class GMFPortfolioForecaster:
    def __init__(self, data_path='data/processed/portfolio_analytics.csv'):
        self.data_path = data_path
        if os.path.exists(data_path):
            self.df = pd.read_csv(data_path, parse_dates=['Date']).sort_values('Date')
        else:
            self.df = pd.DataFrame()

    def split_data_chronologically(self, ticker='TSLA', split_date='2025-01-01'):
        """Chronologically splits the series to preserve temporal order."""
        if self.df.empty: return None, None
        asset_df = self.df[self.df['Ticker'] == ticker].copy().reset_index(drop=True)
        train_df = asset_df[asset_df['Date'] < split_date].copy()
        test_df = asset_df[asset_df['Date'] >= split_date].copy()
        return train_df, test_df

    def execute_sarimax_pipeline(self, train_df, test_df, order=(1, 1, 1)):
        """Fits a classical statistical forecasting layer onto training vectors."""
        try:
            train_series = train_df['Close'].values
            test_series = test_df['Close'].values
            model = SARIMAX(train_series, order=order, enforce_stationarity=False, enforce_invertibility=False)
            model_fit = model.fit(disp=False)
            forecast = model_fit.forecast(steps=len(test_series))
            
            # Compute Mean Absolute Percentage Error (MAPE)
            mape = np.mean(np.abs((test_series - forecast) / test_series)) * 100
            print(f"✅ SARIMAX Model optimized. Test Set MAPE Validation Score: {mape:.2f}%")
            return forecast
        except Exception as e:
            return np.array([])

if __name__ == "__main__":
    forecaster = GMFPortfolioForecaster()
    train, test = forecaster.split_data_chronologically()
    if train is not None:
        forecaster.execute_sarimax_pipeline(train, test)