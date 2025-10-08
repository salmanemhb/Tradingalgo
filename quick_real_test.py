#!/usr/bin/env python3
"""
Quick REAL DATA Test - Single Symbol
"""

from working_alpha_vantage import WorkingAlphaVantageData

def quick_real_data_test():
    """Test single symbol real data"""
    
    print("="*50)
    print("🔬 QUICK REAL DATA TEST")
    print("="*50)
    
    fetcher = WorkingAlphaVantageData()
    
    print("📡 Fetching AAPL real data...")
    result = fetcher.get_data_with_fallback('AAPL')
    
    if result and 'data' in result:
        df = result['data']
        price = result['price']
        
        print(f"✅ SUCCESS!")
        print(f"   Current Price: ${price:.2f}")
        print(f"   Data Points: {len(df)}")
        print(f"   Date Range: {df.index[0]} to {df.index[-1]}")
        print(f"   Latest Close: ${df['Close'].iloc[-1]:.2f}")
        print(f"   Latest Volume: {df['Volume'].iloc[-1]:,}")
        
        print(f"\n📊 Sample Data (last 5 days):")
        print(df[['Open', 'High', 'Low', 'Close', 'Volume']].tail())
        
        print(f"\nThis is REAL market data from Alpha Vantage! 🔥")
        
    else:
        print("❌ Failed to get real data")

if __name__ == "__main__":
    quick_real_data_test()