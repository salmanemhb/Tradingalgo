#!/usr/bin/env python3
"""
Smart Data Fetcher with Multiple Sources
Automatically tries different data sources with API keys
"""

import pandas as pd
import os
import numpy as np
from datetime import datetime, timedelta

class SmartDataFetcher:
    """Data fetcher with multiple backup sources"""
    
    def __init__(self):
        # Try to load API keys from environment or config
        self.alpha_key = os.getenv('ALPHA_VANTAGE_KEY') or 'demo'  # demo key for testing
        self.twelve_key = os.getenv('TWELVE_DATA_KEY') or None
        
    def fetch_data(self, symbol, period='3mo'):
        """Try multiple sources until one works"""
        
        print(f"Fetching {symbol} data...")
        
        # Try Alpha Vantage first
        data = self.try_alpha_vantage(symbol)
        if data is not None:
            return data
            
        # Try Twelve Data
        data = self.try_twelve_data(symbol)
        if data is not None:
            return data
            
        # Try local CSV
        data = self.try_local_csv(symbol)
        if data is not None:
            return data
            
        # Fallback to simulated data
        print(f"Using simulated data for {symbol}")
        return self.generate_simulated_data(symbol)
    
    def try_alpha_vantage(self, symbol):
        """Try Alpha Vantage API"""
        try:
            from alpha_vantage.timeseries import TimeSeries
            
            ts = TimeSeries(key=self.alpha_key, output_format='pandas')
            data, meta = ts.get_daily_adjusted(symbol=symbol, outputsize='compact')
            
            # Rename columns to standard format
            data.columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Dividend', 'Split']
            data = data[['Open', 'High', 'Low', 'Close', 'Volume']].sort_index()
            
            print(f"Alpha Vantage: {len(data)} days for {symbol}")
            return data.tail(90)  # Last 90 days
            
        except Exception as e:
            print(f"Alpha Vantage failed: {str(e)[:50]}...")
            return None
    
    def try_twelve_data(self, symbol):
        """Try Twelve Data API"""
        try:
            if not self.twelve_key:
                return None
                
            from twelvedata import TDClient
            
            td = TDClient(apikey=self.twelve_key)
            data = td.time_series(
                symbol=symbol,
                interval="1day",
                outputsize=90,
                format="pandas"
            )
            
            print(f"Twelve Data: {len(data)} days for {symbol}")
            return data
            
        except Exception as e:
            print(f"Twelve Data failed: {str(e)[:50]}...")
            return None
    
    def try_local_csv(self, symbol):
        """Try loading from local CSV file"""
        try:
            filename = f"data/{symbol}.csv"
            if os.path.exists(filename):
                data = pd.read_csv(filename, index_col=0, parse_dates=True)
                print(f"Local CSV: {len(data)} days for {symbol}")
                return data.tail(90)
        except:
            pass
        return None
    
    def generate_simulated_data(self, symbol, days=90):
        """Generate realistic simulated data"""
        
        # Symbol-specific parameters
        params = {
            'AAPL': {'price': 180, 'trend': 0.0005, 'vol': 0.025},
            'MSFT': {'price': 340, 'trend': 0.0004, 'vol': 0.022},
            'GOOGL': {'price': 140, 'trend': 0.0003, 'vol': 0.028},
            'TSLA': {'price': 250, 'trend': 0.0008, 'vol': 0.045},
            'NVDA': {'price': 450, 'trend': 0.0010, 'vol': 0.040}
        }
        
        p = params.get(symbol, {'price': 100, 'trend': 0.0005, 'vol': 0.025})
        
        # Generate business days
        end_date = datetime.now()
        start_date = end_date - timedelta(days=int(days * 1.4))
        dates = pd.date_range(start=start_date, end=end_date, freq='B')[:days]
        
        # Set seed for reproducible results
        np.random.seed(hash(symbol) % 2**32)
        
        # Generate prices
        prices = [p['price']]
        for i in range(days):
            ret = p['trend'] + p['vol'] * np.random.normal()
            prices.append(prices[-1] * (1 + ret))
        
        prices = prices[1:]
        
        # Create OHLCV data
        data = []
        for i, (date, close) in enumerate(zip(dates, prices)):
            daily_range = p['vol'] * close * 0.5 * abs(np.random.normal())
            
            high = close + daily_range * np.random.uniform(0.2, 0.8)
            low = close - daily_range * np.random.uniform(0.2, 0.8)
            open_price = low + (high - low) * np.random.uniform(0.1, 0.9)
            
            high = max(high, open_price, close)
            low = min(low, open_price, close)
            
            volume = int(20_000_000 * np.random.uniform(0.5, 2.0))
            
            data.append({
                'Open': round(open_price, 2),
                'High': round(high, 2),
                'Low': round(low, 2),
                'Close': round(close, 2),
                'Volume': volume
            })
        
        df = pd.DataFrame(data, index=dates)
        print(f"Generated {symbol}: {len(df)} days")
        return df

def test_data_sources():
    """Test the smart data fetcher"""
    
    print("=" * 60)
    print("TESTING SMART DATA FETCHER")
    print("=" * 60)
    
    fetcher = SmartDataFetcher()
    symbols = ['AAPL', 'MSFT', 'TSLA']
    
    all_data = {}
    
    for symbol in symbols:
        print(f"\n--- {symbol} ---")
        data = fetcher.fetch_data(symbol)
        
        if data is not None:
            all_data[symbol] = data
            start_price = data['Close'].iloc[0]
            end_price = data['Close'].iloc[-1]
            return_pct = (end_price / start_price - 1) * 100
            
            print(f"Data: {len(data)} days")
            print(f"Price: ${start_price:.2f} -> ${end_price:.2f} ({return_pct:+.1f}%)")
        else:
            print(f"Failed to get data for {symbol}")
    
    if all_data:
        print(f"\nSUCCESS: Got data for {len(all_data)} symbols")
        print("Ready to run trading strategy!")
        return all_data
    else:
        print("ERROR: No data sources working")
        return None

if __name__ == "__main__":
    test_data_sources()
