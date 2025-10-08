#!/usr/bin/env python3
"""
Working Alpha Vantage data fetcher with robust error handling
"""

import pandas as pd
import requests
import time
import json
from datetime import datetime, timedelta
import sys
import os
sys.path.append(os.getcwd())

from config import API_KEYS

class WorkingAlphaVantageData:
    """Working Alpha Vantage data fetcher"""
    
    def __init__(self):
        self.api_key = API_KEYS['alpha_vantage']
        self.base_url = "https://www.alphavantage.co/query"
        
    def get_data_with_fallback(self, symbol):
        """Try multiple Alpha Vantage functions to get data"""
        
        print(f"Fetching data for {symbol}...")
        
        # Try different functions in order of preference
        functions_to_try = [
            ('TIME_SERIES_DAILY', 'Time Series (Daily)'),
            ('TIME_SERIES_DAILY_ADJUSTED', 'Time Series (Daily)'),
            ('GLOBAL_QUOTE', 'Global Quote')
        ]
        
        for function_name, data_key in functions_to_try:
            print(f"Trying {function_name}...")
            
            params = {
                'function': function_name,
                'symbol': symbol,
                'apikey': self.api_key,
                'outputsize': 'compact'
            }
            
            try:
                response = requests.get(self.base_url, params=params, timeout=15)
                
                if response.status_code != 200:
                    print(f"HTTP Error {response.status_code}")
                    continue
                    
                data = response.json()
                
                # Check for API errors
                if 'Error Message' in data:
                    print(f"API Error: {data['Error Message']}")
                    continue
                    
                if 'Note' in data:
                    print(f"Rate limit: {data['Note']}")
                    continue
                    
                if 'Information' in data:
                    print(f"Info: {data['Information']}")
                    continue
                
                print(f"Got response with keys: {list(data.keys())}")
                
                # Handle Global Quote (single quote)
                if function_name == 'GLOBAL_QUOTE' and 'Global Quote' in data:
                    quote = data['Global Quote']
                    current_price = float(quote['05. price'])
                    change_percent = quote['10. change percent'].replace('%', '')
                    
                    print(f"✅ SUCCESS: {symbol} = ${current_price:.2f} ({change_percent})")
                    return {
                        'symbol': symbol,
                        'price': current_price,
                        'change_percent': change_percent,
                        'source': 'global_quote'
                    }
                
                # Handle time series data
                time_series_keys = [k for k in data.keys() if 'Time Series' in k]
                if time_series_keys:
                    ts_key = time_series_keys[0]
                    ts_data = data[ts_key]
                    
                    # Get most recent price
                    latest_date = max(ts_data.keys())
                    latest_data = ts_data[latest_date]
                    
                    if '4. close' in latest_data:
                        current_price = float(latest_data['4. close'])
                    elif '5. adjusted close' in latest_data:  
                        current_price = float(latest_data['5. adjusted close'])
                    else:
                        current_price = float(list(latest_data.values())[3])  # Usually close price
                    
                    print(f"✅ SUCCESS: {symbol} = ${current_price:.2f} (from {latest_date})")
                    
                    # Convert to DataFrame for compatibility
                    df_data = []
                    for date, values in list(ts_data.items())[:20]:  # Get last 20 days
                        try:
                            row = {
                                'Date': date,
                                'Open': float(values.get('1. open', values.get('01. open', 0))),
                                'High': float(values.get('2. high', values.get('02. high', 0))),
                                'Low': float(values.get('3. low', values.get('03. low', 0))),
                                'Close': float(values.get('4. close', values.get('04. close', values.get('5. adjusted close', 0)))),
                                'Volume': int(values.get('5. volume', values.get('6. volume', 0)))
                            }
                            df_data.append(row)
                        except (KeyError, ValueError) as e:
                            print(f"Skipping date {date}: {e}")
                            continue
                    
                    if df_data:
                        df = pd.DataFrame(df_data)
                        df['Date'] = pd.to_datetime(df['Date'])
                        df.set_index('Date', inplace=True)
                        df.sort_index(inplace=True)
                        
                        return {
                            'symbol': symbol,
                            'price': current_price,
                            'data': df,
                            'source': function_name.lower()
                        }
                
                print(f"No usable data found in response")
                
            except requests.exceptions.Timeout:
                print(f"Timeout for {function_name}")
                continue
            except Exception as e:
                print(f"Error with {function_name}: {e}")
                continue
        
        print(f"❌ All methods failed for {symbol}")
        return None

def test_multiple_symbols():
    """Test with multiple symbols to validate API access"""
    
    print("=" * 60)
    print("TESTING ALPHA VANTAGE API WITH MULTIPLE APPROACHES")
    print("=" * 60)
    
    fetcher = WorkingAlphaVantageData()
    test_symbols = ['AAPL', 'MSFT', 'TSLA']
    
    results = {}
    
    for symbol in test_symbols:
        print(f"\n{'='*40}")
        print(f"Testing {symbol}")
        print('='*40)
        
        result = fetcher.get_data_with_fallback(symbol)
        results[symbol] = result
        
        if result:
            print(f"✅ {symbol}: SUCCESS")
            print(f"   Price: ${result['price']:.2f}")
            print(f"   Source: {result['source']}")
            
            if 'data' in result and not result['data'].empty:
                df = result['data']
                print(f"   Historical data: {len(df)} days")
                print(f"   Date range: {df.index[0].date()} to {df.index[-1].date()}")
        else:
            print(f"❌ {symbol}: FAILED")
        
        # Small delay between requests
        time.sleep(1)
    
    # Summary
    print(f"\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    
    successful = [s for s, r in results.items() if r is not None]
    failed = [s for s, r in results.items() if r is None]
    
    print(f"✅ Successful: {successful}")
    print(f"❌ Failed: {failed}")
    
    if successful:
        print(f"\n🎉 SUCCESS! Your API key works!")
        print(f"You can now use real market data for:")
        print(f"• Realistic backtesting")
        print(f"• Live trading strategies") 
        print(f"• Performance validation")
        
        return True, results
    else:
        print(f"\n❌ API access issues")
        print(f"Check your API key and internet connection")
        return False, results

if __name__ == "__main__":
    success, results = test_multiple_symbols()
    
    if success:
        print(f"\nNext step: Run realistic backtesting with real data!")
    else:
        print(f"\nTroubleshooting needed - will use simulated data for now")