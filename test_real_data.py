#!/usr/bin/env python3
"""
Quick test to show REAL vs SIMULATED data
"""

from final_clean_model import SimpleMLModel
import pandas as pd

def test_data_sources():
    """Test both real and simulated data sources"""
    
    print("="*60)
    print("🔬 TESTING REAL vs SIMULATED DATA")
    print("="*60)
    
    # Test with REAL data
    print("\n📡 TESTING REAL MARKET DATA:")
    real_model = SimpleMLModel(use_real_data=True)
    
    try:
        real_data = real_model.get_stock_data('AAPL', days=100)
        print(f"✅ REAL AAPL data: {len(real_data)} days")
        print(f"   Latest price: ${real_data['Close'].iloc[-1]:.2f}")
        print(f"   Date range: {real_data.index[0].strftime('%Y-%m-%d')} to {real_data.index[-1].strftime('%Y-%m-%d')}")
        print(f"   Volume: {real_data['Volume'].iloc[-1]:,}")
    except Exception as e:
        print(f"❌ Real data error: {e}")
    
    print("\n🎲 TESTING SIMULATED DATA:")
    sim_model = SimpleMLModel(use_real_data=False)
    sim_data = sim_model.get_stock_data('AAPL', days=100)
    print(f"✅ SIMULATED AAPL data: {len(sim_data)} days")
    print(f"   Latest price: ${sim_data['Close'].iloc[-1]:.2f}")
    print(f"   Date range: {sim_data.index[0].strftime('%Y-%m-%d')} to {sim_data.index[-1].strftime('%Y-%m-%d')}")
    print(f"   Volume: {sim_data['Volume'].iloc[-1]:,}")
    
    print("\n" + "="*60)
    print("📊 DATA COMPARISON COMPLETE")
    print("="*60)
    print("✅ You can now see the difference!")
    print("🔥 Real data = Actual market prices from Alpha Vantage")
    print("🎲 Simulated data = Generated for testing")

if __name__ == "__main__":
    test_data_sources()