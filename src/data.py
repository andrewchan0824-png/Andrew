from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path("data_cache")


def load_ohlcv(
    ticker: str,
    start: str,
    end: str,
    cache_dir: Path = CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_ticker = ticker.upper().strip()
    cache_path = cache_dir / f"{safe_ticker}_{start}_{end}.parquet"

    if cache_path.exists() and not force_refresh:
        df = pd.read_parquet(cache_path)
    else:
        raw = yf.download(
            safe_ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
        if raw.empty:
            raise ValueError(f"No OHLCV data returned for {safe_ticker} ({start} to {end})")

        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        df = raw.rename(columns=str.capitalize)[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df.dropna().sort_index()
        df = df[(df["Close"] > 0) & (df["Volume"] >= 0)]
        df.to_parquet(cache_path)

    return df
