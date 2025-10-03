import yfinance as yf
from pathlib import Path
import sys

def fetch_and_save(ticker='AAPL', start='2015-01-01', end='2025-01-01'):
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    df = df.reset_index()[['Date','Open','High','Low','Close','Volume']]
    out = Path('data')
    out.mkdir(exist_ok=True)
    path = out / f"{ticker}.csv"
    df.to_csv(path, index=False)
    print(f"Saved {path} ({len(df)} rows)")

if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else 'AAPL'
    fetch_and_save(ticker)