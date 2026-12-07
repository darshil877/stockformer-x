import time
import pandas as pd
import yfinance as yf

# Starter universe: 30 large Indian stocks (".NS" = National Stock Exchange)
TICKERS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "HINDUNILVR", "ITC", "SBIN",
    "BHARTIARTL", "KOTAKBANK", "LT", "AXISBANK", "ASIANPAINT", "MARUTI", "SUNPHARMA",
    "TITAN", "ULTRACEMCO", "WIPRO", "NESTLEIND", "BAJFINANCE", "HCLTECH", "NTPC",
    "POWERGRID", "ONGC", "TATASTEEL", "M&M", "ADANIENT", "COALINDIA", "TECHM", "JSWSTEEL",
    "BAJAJFINSV", "ADANIPORTS", "BRITANNIA", "CIPLA", "DRREDDY", "EICHERMOT", "GRASIM",
    "HDFCLIFE", "HEROMOTOCO", "HINDALCO", "INDUSINDBK", "SBILIFE", "TATACONSUM",
    "APOLLOHOSP", "BPCL", "DIVISLAB", "BAJAJ-AUTO", "UPL", "AMBUJACEM", "BANKBARODA",
    "BERGEPAINT", "BOSCHLTD", "CHOLAFIN", "COLPAL", "DABUR", "DLF", "GAIL", "GODREJCP",
    "HAVELLS", "ICICIPRULI", "IOC", "INDIGO", "LUPIN", "MARICO", "MUTHOOTFIN",
    "PIDILITIND", "PNB", "SHREECEM", "SIEMENS", "TORNTPHARM", "TVSMOTOR", "VEDL", "ABB",
    "AUROPHARMA", "BANDHANBNK", "BIOCON", "CANBK", "CONCOR", "CUMMINSIND", "HAL",
    "IDFCFIRSTB", "JINDALSTEL", "LICHSGFIN", "MOTHERSON", "NMDC", "OFSS", "PAGEIND",
    "PETRONET", "PFC", "PIIND", "RECLTD", "SAIL", "SRF", "TRENT", "VOLTAS", "ZYDUSLIFE",
    "ASHOKLEY", "BHARATFORG", "COFORGE", "MPHASIS", "PERSISTENT", "FEDERALBNK",
    "TATAPOWER", "IRCTC", "POLYCAB", "NAUKRI",
]

START = "2015-01-01"

frames = []
failed = []

for t in TICKERS:
    try:
        df = yf.download(f"{t}.NS", start=START, auto_adjust=True, progress=False)
    except Exception as e:
        print("ERROR:", t, e)
        failed.append(t)
        continue

    if df is None or df.empty:
        print("NO DATA:", t)
        failed.append(t)
        continue

    # newer yfinance returns two-level column names; keep only the first level
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df["ticker"] = t
    frames.append(df.reset_index())
    print(f"OK: {t:12s} rows={len(df)}  {df.index.min().date()} -> {df.index.max().date()}")
    time.sleep(0.5)  # be gentle with the free server

data = pd.concat(frames, ignore_index=True)
data.to_parquet("data/prices.parquet")

print("\nSaved data/prices.parquet", data.shape)
print("Stocks downloaded:", data["ticker"].nunique(), "| failed:", failed)

idx = yf.download("^NSEI", start=START, auto_adjust=True, progress=False)
if isinstance(idx.columns, pd.MultiIndex):
    idx.columns = idx.columns.get_level_values(0)
idx[["Close"]].reset_index().to_parquet("data/nifty_index.parquet")
print("Saved Nifty index:", len(idx), "rows")