#!/usr/bin/env python3
"""
Clean ML Data Pipeline - Real Market Data Processing
Fetches and preprocesses real market data for ML model training
"""

import pandas as pd
import numpy as np
import requests
import time
from datetime import datetime, timedelta
from config import API_KEYS

class MarketDataPipeline:
    """Clean data pipeline for ML training"""
    
    def __init__(self):
        self.api_key = API_KEYS['alpha_vantage']
        self.base_url = "https://www.alphavantage.co/query"
        self.cache = {}
        
    def fetch_stock_data(self, symbol, years_back=2):
        """Fetch comprehensive historical data"""
        
        if symbol in self.cache:
            return self.cache[symbol]
            
        print(f"Fetching {symbol} data ({years_back} years)...")
        
        params = {
            'function': 'TIME_SERIES_DAILY',
            'symbol': symbol,
            'outputsize': 'full',
            'apikey': self.api_key
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=30)
            data = response.json()
            
            if 'Time Series (Daily)' not in data:
                print(f"No data for {symbol}")
                return None
                
            ts_data = data['Time Series (Daily)']
            
            # Convert to DataFrame
            df_data = []
            for date, values in ts_data.items():
                df_data.append({
                    'Date': date,
                    'Open': float(values['1. open']),
                    'High': float(values['2. high']),
                    'Low': float(values['3. low']),
                    'Close': float(values['4. close']),
                    'Volume': int(values['5. volume'])
                })
            
            df = pd.DataFrame(df_data)
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            df.sort_index(inplace=True)
            
            # Filter to requested years
            cutoff_date = df.index[-1] - pd.DateOffset(years=years_back)
            df = df[df.index >= cutoff_date]
            
            print(f"✅ {symbol}: {len(df)} days from {df.index[0].date()} to {df.index[-1].date()}")
            
            self.cache[symbol] = df
            return df
            
        except Exception as e:
            print(f"Error fetching {symbol}: {e}")
            return None
    
    def create_features(self, df, symbol):
        """Create ML features from price/volume data"""
        
        df = df.copy()
        
        # Price features
        df['Returns'] = df['Close'].pct_change()
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        df['Price_Change'] = df['Close'] - df['Open']
        df['Range'] = df['High'] - df['Low']
        df['Gap'] = df['Open'] - df['Close'].shift(1)
        
        # Volume features
        df['Volume_MA'] = df['Volume'].rolling(20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        df['Price_Volume'] = df['Close'] * df['Volume']
        
        # Technical features
        df['SMA_5'] = df['Close'].rolling(5).mean()
        df['SMA_20'] = df['Close'].rolling(20).mean()
        df['SMA_50'] = df['Close'].rolling(50).mean()
        
        df['EMA_12'] = df['Close'].ewm(span=12).mean()
        df['EMA_26'] = df['Close'].ewm(span=26).mean()
        
        # Volatility features
        df['Volatility_5'] = df['Returns'].rolling(5).std()
        df['Volatility_20'] = df['Returns'].rolling(20).std()
        
        # Momentum features
        df['RSI'] = self._calculate_rsi(df['Close'])
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        
        # Trend features
        df['Trend_5'] = (df['Close'] - df['SMA_5']) / df['SMA_5']
        df['Trend_20'] = (df['Close'] - df['SMA_20']) / df['SMA_20']
        df['MA_Cross'] = (df['SMA_5'] > df['SMA_20']).astype(int)
        
        # Lag features
        for lag in [1, 2, 3, 5]:
            df[f'Returns_Lag_{lag}'] = df['Returns'].shift(lag)
            df[f'Volume_Lag_{lag}'] = df['Volume_Ratio'].shift(lag)
        
        # Future returns (targets)
        for horizon in [1, 2, 3, 5]:
            df[f'Future_Return_{horizon}'] = df['Returns'].shift(-horizon)
            df[f'Future_Direction_{horizon}'] = (df['Returns'].shift(-horizon) > 0).astype(int)
        
        # Clean data
        df.dropna(inplace=True)
        
        print(f"Created {len(df.columns)} features for {symbol}")
        return df
    
    def _calculate_rsi(self, prices, period=14):
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def prepare_ml_dataset(self, symbols, target_horizon=1):
        """Prepare complete ML dataset"""
        
        print(f"Preparing ML dataset for {len(symbols)} symbols...")
        
        all_data = []
        
        for symbol in symbols:
            # Fetch data with rate limiting
            df = self.fetch_stock_data(symbol)
            time.sleep(12)  # Alpha Vantage rate limit
            
            if df is not None and len(df) > 100:
                # Create features
                df_features = self.create_features(df, symbol)
                
                if len(df_features) > 0:
                    df_features['Symbol'] = symbol
                    all_data.append(df_features)
        
        if not all_data:
            print("No data collected")
            return None, None
        
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=False)
        
        # Define feature columns (exclude targets and meta)
        feature_cols = [col for col in combined_df.columns 
                       if not col.startswith('Future_') and col != 'Symbol']
        
        target_col = f'Future_Return_{target_horizon}'
        direction_col = f'Future_Direction_{target_horizon}'
        
        # Prepare features and targets
        X = combined_df[feature_cols].copy()
        y_regression = combined_df[target_col].copy()
        y_classification = combined_df[direction_col].copy()
        
        # Remove any remaining NaN values
        valid_idx = ~(X.isnull().any(axis=1) | y_regression.isnull() | y_classification.isnull())
        
        X = X[valid_idx]
        y_regression = y_regression[valid_idx]
        y_classification = y_classification[valid_idx]
        
        print(f"Dataset prepared: {len(X)} samples, {len(feature_cols)} features")
        print(f"Target distribution: {y_classification.value_counts().to_dict()}")
        
        return {
            'X': X,
            'y_regression': y_regression,
            'y_classification': y_classification,
            'feature_names': feature_cols,
            'symbols': symbols,
            'full_data': combined_df
        }, combined_df
    
    def get_latest_features(self, symbol):
        """Get latest features for a symbol for prediction"""
        
        df = self.fetch_stock_data(symbol, years_back=1)
        if df is None:
            return None
            
        df_features = self.create_features(df, symbol)
        if len(df_features) == 0:
            return None
            
        # Get most recent row
        latest = df_features.iloc[-1]
        
        # Remove future targets
        feature_cols = [col for col in df_features.columns 
                       if not col.startswith('Future_') and col != 'Symbol']
        
        return latest[feature_cols]

def test_data_pipeline():
    """Test the data pipeline"""
    
    print("=" * 60)
    print("TESTING CLEAN ML DATA PIPELINE")
    print("=" * 60)
    
    pipeline = MarketDataPipeline()
    
    # Test with a few symbols
    test_symbols = ['AAPL', 'MSFT', 'TSLA']
    
    dataset, full_data = pipeline.prepare_ml_dataset(test_symbols, target_horizon=1)
    
    if dataset is not None:
        print(f"\n✅ SUCCESS!")
        print(f"Features shape: {dataset['X'].shape}")
        print(f"Targets shape: {dataset['y_regression'].shape}")
        print(f"Feature names: {len(dataset['feature_names'])}")
        
        # Show feature importance by variance
        feature_var = dataset['X'].var().sort_values(ascending=False)
        print(f"\nTop 10 most variable features:")
        for i, (feature, var) in enumerate(feature_var.head(10).items()):
            print(f"{i+1:2d}. {feature:<20} (var: {var:.6f})")
        
        # Show target statistics
        print(f"\nTarget statistics:")
        print(f"Return mean: {dataset['y_regression'].mean():.4f}")
        print(f"Return std: {dataset['y_regression'].std():.4f}")
        print(f"Positive returns: {(dataset['y_regression'] > 0).mean():.1%}")
        
        return dataset
    else:
        print("❌ Failed to create dataset")
        return None

if __name__ == "__main__":
    dataset = test_data_pipeline()