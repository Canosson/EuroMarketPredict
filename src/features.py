import pandas as pd
import pandas_ta as ta # type: ignore

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # moving avgs
    df["ma_20"] = df["Close"].rolling(20).mean()
    df["ma_50"] = df["Close"].rolling(50).mean()
    df["ma_200"] = df["Close"].rolling(200).mean()
    
    # relative position features
    df["price_to_ma20"] = df["Close"] / df["ma_20"]
    df["ma50_ma200_ratio"] = df["ma_50"] / df["ma_200"]
    
    # momentum
    df["rsi_14"] = ta.rsi(df["Close"], length=14)
    macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
    # normalize by Close so values are price-scale invariant across regimes
    df["macd"] = macd["MACD_12_26_9"] / df["Close"]
    df["macd_signal"] = macd["MACDs_12_26_9"] / df["Close"]
    df["daily_return"] = (df["Close"] - df["Open"]) / df["Open"]
    
    # volatility and volume
    df["volatility_20"] = df["Close"].rolling(20).std()
    df["volume_ratio"]  = df["Volume"] / df["Volume"].rolling(20).mean()

    return df

def compute_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    next_close = df["Close"].shift(-1)
    df["target"] = (next_close > df["Close"]).astype(int)
    # drop last row: next_close is NaN there, so target would be a false 0
    return df[next_close.notna()].copy()