import yfinance as yf
import pandas as pd
import logging
import sys

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_fetch(ticker, period="3mo", interval="1d"):
    print(f"--- Testing {ticker} ---")
    print(f"Period: {period}, Interval: {interval}")
    
    try:
        # Method 1: Ticker.history
        print("\n[Method 1] yf.Ticker(...).history(...)")
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)
        print(f"Status: {'Success' if not df.empty else 'Empty'}")
        print(f"Shape: {df.shape}")
        if not df.empty:
            print(df.head(2))
            print(df.tail(2))
        else:
            print("Warning: DataFrame is empty!")
            
        # Method 2: yf.download (fallback check)
        print("\n[Method 2] yf.download(...)")
        df_down = yf.download(ticker, period=period, interval=interval, progress=False)
        print(f"Status: {'Success' if not df_down.empty else 'Empty'}")
        print(f"Shape: {df_down.shape}")
        
        return not df.empty
        
    except Exception as e:
        print(f"ERROR: {e}")
        return False

if __name__ == "__main__":
    success = test_fetch("AAPL")
    if not success:
        print("\nTrying fallback ticker 'MSFT'...")
        test_fetch("MSFT")
