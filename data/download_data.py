import yfinance as yf  # type: ignore
import os

start_date = "2014-01-01"
end_date = "2024-12-31"

tickers = ["^STOXX", "^GDAXI", "^FCHI", "^FTSE", "^GSPC"]

os.makedirs("data", exist_ok=True)

for ticker in tickers:
    print(f"Downloading {ticker}...")
    data = yf.download(ticker, start=start_date, end=end_date)
    # Flatten multi-level columns yfinance produces (Price/Ticker -> Close/High/...)
    data.columns = data.columns.get_level_values(0)
    safe_ticker = ticker.replace("^", "")
    path = os.path.join("data", f"{safe_ticker}_historical_data.csv")
    data.to_csv(path)
    print(f"Saved {path}")

print("All downloads complete!")
