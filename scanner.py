"""
Lightweight live options swing-trading scanner engine with:
- yfinance Daily (1y fetched -> 6mo displayed) & 1H (1mo) OHLCV + 14-period Wilder's RSI
- 5-day FINRA Consolidated NMS short volume with local /cache
- 30-60 DTE option chain inspection (0.45-0.55 delta / ATM) & safety gates
- Dynamic 0-100 BUY confluence scoring with signal source/drivers
- Native Android push notifications via ntfy.sh + optional Discord webhook (1x/day cooldown)
- Paper-tracking Scoreboard (True BUY vs False BUY forward outcome tracker)
- Self-improving weight tuner backed by weights.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

DEFAULT_WATCHLIST: list[str] = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMD",
    "META",
    "AMZN",
    "GOOGL",
    "TSLA",
    "NFLX",
    "JPM",
    "AVGO",
    "CRM",
    "PLTR",
    "COIN",
    "SPY",
]

DEFAULT_WEIGHTS: dict[str, float] = {
    "rsi": 40.0,
    "shadow": 40.0,
    "options_trend": 20.0,
}

FINRA_URL_TEMPLATE = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{yyyymmdd}.txt"
CACHE_DIR = Path("cache")
COOLDOWN_FILE = Path("alert_cooldown.json")
SIGNAL_LOG_FILE = Path("signal_log.csv")
WEIGHTS_FILE = Path("weights.json")
RISK_FREE_RATE = 0.045


@dataclass
class OptionSuggestion:
    contract_symbol: str = "N/A"
    expiration: str = "N/A"
    dte: int = 0
    strike: float = 0.0
    delta: float | None = None
    bid: float = 0.0
    ask: float = 0.0
    last_price: float = 0.0
    spread_pct: float | None = None
    open_interest: int = 0
    implied_volatility: float | None = None
    hv_30: float | None = None
    iv_hv_ratio: float | None = None
    call_put_vol_ratio: float | None = None
    earnings_date: str | None = None
    earnings_within_14d: bool = False
    safety_status: str = "N/A"
    safety_warnings: list[str] = field(default_factory=list)

    def summary_label(self) -> str:
        if self.contract_symbol == "N/A":
            return "—"
        iv_str = f"{self.implied_volatility * 100:.0f}%" if self.implied_volatility else "N/A"
        sp_str = f"{self.spread_pct:.1f}%" if self.spread_pct is not None else "N/A"
        return f"${self.strike:g}C {self.expiration} | IV {iv_str} | Sprd {sp_str}"


@dataclass
class ScanResult:
    ticker: str
    price: float
    daily_rsi: float
    hourly_rsi: float
    hourly_rsi_prev: float
    vol_ratio_20: float
    sma_50: float | None
    sma_200: float | None
    hv_30: float | None
    shadow_5d_avg: float | None
    shadow_5d_trend: float | None
    shadow_daily_series: list[tuple[str, float]]
    rsi_score: float
    shadow_score: float
    options_trend_score: float
    total_score: float
    option: OptionSuggestion
    daily_df: pd.DataFrame
    source_reasons: list[str] = field(default_factory=list)
    weights_used: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    error: str | None = None

    def source_summary(self) -> str:
        return " | ".join(self.source_reasons) if self.source_reasons else "Mixed technicals"


# ---------------------------------------------------------------------------
# Dynamic Weights Persistence (Self-Improving Engine)
# ---------------------------------------------------------------------------

def load_weights(weights_path: Path = WEIGHTS_FILE) -> dict[str, Any]:
    """Load current pillar weights and tuning metadata from weights.json."""
    default_state = {
        "weights": dict(DEFAULT_WEIGHTS),
        "auto_tune": False,
        "last_tuned": None,
        "history": [],
    }
    if not weights_path.exists():
        return default_state
    try:
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        w = data.get("weights", {})
        if all(k in w for k in ("rsi", "shadow", "options_trend")):
            total = sum(float(w[k]) for k in ("rsi", "shadow", "options_trend"))
            if total > 0:
                norm = {k: round(float(w[k]) * 100.0 / total, 1) for k in ("rsi", "shadow", "options_trend")}
                return {
                    "weights": norm,
                    "auto_tune": bool(data.get("auto_tune", False)),
                    "last_tuned": data.get("last_tuned"),
                    "history": data.get("history", [])[-20:],
                }
    except Exception:
        pass
    return default_state


def save_weights(
    weights: dict[str, float],
    auto_tune: bool = False,
    note: str = "manual",
    win_rate: float | None = None,
    weights_path: Path = WEIGHTS_FILE,
) -> dict[str, Any]:
    """Persist normalized pillar weights (summing to 100) and append to tuning history."""
    state = load_weights(weights_path)
    total = sum(float(weights[k]) for k in ("rsi", "shadow", "options_trend"))
    norm = {k: round(float(weights[k]) * 100.0 / total, 1) for k in ("rsi", "shadow", "options_trend")}
    # Fix rounding drift so sum is exactly 100.0
    drift = round(100.0 - sum(norm.values()), 1)
    norm["rsi"] = round(norm["rsi"] + drift, 1)

    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M")
    history = state.get("history", [])
    history.append(
        {
            "timestamp": now_iso,
            "note": note,
            "win_rate": round(win_rate, 1) if win_rate is not None else None,
            "weights": norm,
        }
    )
    new_state = {
        "weights": norm,
        "auto_tune": bool(auto_tune),
        "last_tuned": now_iso,
        "history": history[-20:],
    }
    weights_path.write_text(json.dumps(new_state, indent=2), encoding="utf-8")
    return new_state


# ---------------------------------------------------------------------------
# Technical Indicators
# ---------------------------------------------------------------------------

def compute_wilders_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute 14-period Wilder's RSI using ewm(alpha=1/14, adjust=False)."""
    close = pd.to_numeric(close, errors="coerce")
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def compute_hv30(close: pd.Series) -> float | None:
    """30-trading-day annualized historical volatility from log returns."""
    close = pd.to_numeric(close, errors="coerce").dropna()
    if len(close) < 20:
        return None
    log_ret = np.log(close / close.shift(1)).dropna().tail(30)
    if len(log_ret) < 10:
        return None
    hv = float(log_ret.std(ddof=1) * math.sqrt(252))
    return hv if hv > 0 and not math.isnan(hv) else None


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call_delta(spot: float, strike: float, t_years: float, iv: float, r: float = RISK_FREE_RATE) -> float | None:
    """Black-Scholes call delta without external scipy dependency."""
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv is None or iv <= 0 or math.isnan(iv):
        return None
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t_years) / (iv * math.sqrt(t_years))
    return _norm_cdf(d1)


# ---------------------------------------------------------------------------
# FINRA Consolidated NMS Short Volume (5-day lookback + local cache)
# ---------------------------------------------------------------------------

def _parse_finra_file(path: Path) -> pd.DataFrame:
    """Parse a FINRA CNMSshvol pipe-delimited file, dropping the trailer row."""
    df = pd.read_csv(
        path,
        sep="|",
        dtype={"Date": str, "Symbol": str, "Market": str},
        low_memory=False,
    )
    df.columns = [c.strip() for c in df.columns]
    required = {"Date", "Symbol", "ShortVolume", "TotalVolume"}
    if not required.issubset(set(df.columns)):
        return pd.DataFrame(columns=["Date", "Symbol", "ShortVolume", "TotalVolume"])

    df = df.dropna(subset=["Symbol", "ShortVolume", "TotalVolume"]).copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    df["ShortVolume"] = pd.to_numeric(df["ShortVolume"], errors="coerce").astype(float)
    df["TotalVolume"] = pd.to_numeric(df["TotalVolume"], errors="coerce").astype(float)
    df = df.dropna(subset=["ShortVolume", "TotalVolume"])
    df = df[df["TotalVolume"] > 0.0]

    grouped = (
        df.groupby(["Date", "Symbol"], as_index=False)[["ShortVolume", "TotalVolume"]]
        .sum()
    )
    grouped["ShortRatio"] = grouped["ShortVolume"] / grouped["TotalVolume"]
    return grouped


def fetch_finra_short_data(
    symbols: list[str],
    cache_dir: Path = CACHE_DIR,
    target_days: int = 5,
    max_lookback_days: int = 12,
) -> dict[str, dict[str, Any]]:
    """
    Fetch the latest `target_days` valid trading days of FINRA CNMS short volume.
    Walks backward up to `max_lookback_days` calendar days to skip weekends/holidays.
    Caches each downloaded daily file in `cache_dir` so it is fetched at most once.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    symbol_set = {s.strip().upper() for s in symbols if s.strip()}

    frames: list[pd.DataFrame] = []
    today = date.today()
    session = requests.Session()
    session.headers.update({"User-Agent": "SwingOptionsScanner/1.0"})

    for offset in range(max_lookback_days + 1):
        if len(frames) >= target_days:
            break
        check_date = today - timedelta(days=offset)
        if check_date.weekday() >= 5:
            continue

        yyyymmdd = check_date.strftime("%Y%m%d")
        cache_file = cache_dir / f"CNMSshvol{yyyymmdd}.txt"

        if not cache_file.exists() or cache_file.stat().st_size == 0:
            url = FINRA_URL_TEMPLATE.format(yyyymmdd=yyyymmdd)
            try:
                resp = session.get(url, timeout=12)
                if resp.status_code != 200 or "Symbol|ShortVolume" not in resp.text[:200]:
                    continue
                cache_file.write_text(resp.text, encoding="utf-8")
            except requests.RequestException:
                continue

        try:
            day_df = _parse_finra_file(cache_file)
            if day_df.empty:
                continue
            day_df = day_df[day_df["Symbol"].isin(symbol_set)].copy()
            day_df["TradeDate"] = check_date.strftime("%Y-%m-%d")
            frames.append(day_df)
        except Exception:
            continue

    result: dict[str, dict[str, Any]] = {
        sym: {"avg": None, "trend": None, "series": []} for sym in symbol_set
    }
    if not frames:
        return result

    combined = pd.concat(frames, ignore_index=True).sort_values("TradeDate")
    for sym, grp in combined.groupby("Symbol"):
        grp = grp.sort_values("TradeDate").tail(target_days)
        ratios = grp["ShortRatio"].to_numpy(dtype=float)
        dates = grp["TradeDate"].tolist()
        if len(ratios) == 0:
            continue
        avg_ratio = float(np.mean(ratios))
        if len(ratios) >= 2:
            x = np.arange(len(ratios), dtype=float)
            slope = float(np.polyfit(x, ratios, 1)[0])
        else:
            slope = 0.0
        result[sym] = {
            "avg": avg_ratio,
            "trend": slope,
            "series": list(zip(dates, [float(r) for r in ratios])),
        }
    return result


# ---------------------------------------------------------------------------
# yfinance Data & Option Chain Inspection
# ---------------------------------------------------------------------------

def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    out = df[keep].copy().dropna(subset=["Close"])
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    return out


def _get_next_earnings_date(tk: yf.Ticker) -> date | None:
    today = date.today()
    try:
        cal = tk.calendar
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if isinstance(ed, (list, tuple)) and ed:
                ed = ed[0]
            if isinstance(ed, datetime):
                return ed.date()
            if isinstance(ed, date):
                return ed
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            if "Earnings Date" in cal.index:
                val = cal.loc["Earnings Date"].iloc[0]
                return pd.to_datetime(val).date()
    except Exception:
        pass

    try:
        ed_df = tk.get_earnings_dates(limit=4)
        if ed_df is not None and not ed_df.empty:
            future = [
                pd.to_datetime(idx).date()
                for idx in ed_df.index
                if pd.to_datetime(idx).date() >= today
            ]
            if future:
                return min(future)
    except Exception:
        pass
    return None


def inspect_option_chain(
    tk: yf.Ticker,
    spot_price: float,
    hv_30: float | None,
) -> OptionSuggestion:
    """Inspect 30-60 DTE option chains, pick nearest 0.45-0.55 delta call, and run safety gates."""
    suggestion = OptionSuggestion(hv_30=hv_30)
    today = date.today()

    next_earnings = _get_next_earnings_date(tk)
    if next_earnings is not None:
        days_to_earn = (next_earnings - today).days
        suggestion.earnings_date = next_earnings.isoformat()
        if 0 <= days_to_earn <= 14:
            suggestion.earnings_within_14d = True
            suggestion.safety_warnings.append(f"Earnings in {days_to_earn}d ({next_earnings.isoformat()})")

    try:
        expirations = tk.options or []
    except Exception:
        suggestion.safety_status = "Warn"
        suggestion.safety_warnings.append("Option chain unavailable")
        return suggestion

    valid_exps: list[tuple[int, str]] = []
    for exp_str in expirations:
        try:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").date()
            dte = (exp_dt - today).days
            if 30 <= dte <= 60:
                valid_exps.append((dte, exp_str))
        except ValueError:
            continue

    if not valid_exps:
        suggestion.safety_status = "Warn"
        suggestion.safety_warnings.append("No 30-60 DTE expiration found")
        return suggestion

    dte, chosen_exp = min(valid_exps, key=lambda item: abs(item[0] - 45))
    try:
        chain = tk.option_chain(chosen_exp)
        calls = chain.calls.copy()
        puts = chain.puts.copy()
    except Exception:
        suggestion.safety_status = "Warn"
        suggestion.safety_warnings.append("Failed to load option chain")
        return suggestion

    if calls.empty:
        suggestion.safety_status = "Warn"
        suggestion.safety_warnings.append("No calls for expiration")
        return suggestion

    call_vol = float(pd.to_numeric(calls.get("volume", 0), errors="coerce").fillna(0).sum())
    put_vol = float(pd.to_numeric(puts.get("volume", 0), errors="coerce").fillna(0).sum()) if not puts.empty else 0.0
    if put_vol > 0:
        suggestion.call_put_vol_ratio = call_vol / put_vol
    elif call_vol > 0:
        suggestion.call_put_vol_ratio = 2.0

    t_years = max(dte, 1) / 365.0
    calls["strike"] = pd.to_numeric(calls["strike"], errors="coerce")
    calls["impliedVolatility"] = pd.to_numeric(calls.get("impliedVolatility", np.nan), errors="coerce")
    calls["est_delta"] = calls.apply(
        lambda row: bs_call_delta(spot_price, row["strike"], t_years, row["impliedVolatility"]),
        axis=1,
    )

    in_delta_band = calls[(calls["est_delta"] >= 0.45) & (calls["est_delta"] <= 0.55)]
    if not in_delta_band.empty:
        picked = in_delta_band.iloc[(in_delta_band["est_delta"] - 0.50).abs().argsort()[:1]].iloc[0]
    elif calls["est_delta"].notna().any():
        valid_d = calls[calls["est_delta"].notna()]
        picked = valid_d.iloc[(valid_d["est_delta"] - 0.50).abs().argsort()[:1]].iloc[0]
    else:
        picked = calls.iloc[(calls["strike"] - spot_price).abs().argsort()[:1]].iloc[0]

    bid = float(picked.get("bid", 0.0) or 0.0)
    ask = float(picked.get("ask", 0.0) or 0.0)
    last_p = float(picked.get("lastPrice", 0.0) or 0.0)
    oi_val = picked.get("openInterest", 0)
    oi = int(oi_val) if pd.notna(oi_val) else 0
    iv_val = picked.get("impliedVolatility", np.nan)
    iv = float(iv_val) if pd.notna(iv_val) and float(iv_val) > 0 else None

    spread_pct: float | None = None
    if bid > 0 and ask >= bid:
        mid = 0.5 * (bid + ask)
        if mid > 0:
            spread_pct = ((ask - bid) / mid) * 100.0
    elif ask > 0 and bid == 0:
        spread_pct = 100.0

    iv_hv_ratio = (iv / hv_30) if (iv is not None and hv_30 is not None and hv_30 > 0) else None

    suggestion.contract_symbol = str(picked.get("contractSymbol", "N/A"))
    suggestion.expiration = chosen_exp
    suggestion.dte = dte
    suggestion.strike = float(picked["strike"])
    suggestion.delta = float(picked["est_delta"]) if pd.notna(picked["est_delta"]) else None
    suggestion.bid = bid
    suggestion.ask = ask
    suggestion.last_price = last_p
    suggestion.spread_pct = spread_pct
    suggestion.open_interest = oi
    suggestion.implied_volatility = iv
    suggestion.iv_hv_ratio = iv_hv_ratio

    if oi < 500:
        suggestion.safety_warnings.append(f"Low OI ({oi} < 500)")
    if spread_pct is None:
        suggestion.safety_warnings.append("Missing bid/ask quote")
    elif spread_pct > 10.0:
        suggestion.safety_warnings.append(f"Wide spread ({spread_pct:.1f}%)")
    if iv_hv_ratio is not None and iv_hv_ratio > 1.5:
        suggestion.safety_warnings.append(f"High IV/HV ({iv_hv_ratio:.2f}x)")

    suggestion.safety_status = "Warn" if suggestion.safety_warnings else "Pass"
    return suggestion


# ---------------------------------------------------------------------------
# 0-100 BUY Confluence Scoring + Signal Source Reasons
# ---------------------------------------------------------------------------

def score_rsi_reversal(
    daily_rsi: float,
    hourly_rsi: float,
    hourly_rsi_prev: float,
    vol_ratio_20: float,
) -> tuple[float, list[str]]:
    """Base Technical RSI Reversal (0-40 scale) + human-readable drivers."""
    score = 0.0
    reasons: list[str] = []

    if 30.0 <= daily_rsi <= 45.0:
        score += 18.0
        reasons.append(f"Daily RSI {daily_rsi:.1f} in 30-45 reversal zone")
    elif 25.0 <= daily_rsi < 30.0:
        score += 12.0
        reasons.append(f"Daily RSI {daily_rsi:.1f} deeply oversold")
    elif 45.0 < daily_rsi <= 52.0:
        score += max(0.0, 18.0 * (1.0 - (daily_rsi - 45.0) / 10.0))

    hooking_up = hourly_rsi > hourly_rsi_prev
    if hourly_rsi >= 35.0 and hooking_up:
        if hourly_rsi_prev < 40.0:
            score += 12.0
            reasons.append(f"1H RSI hooked up ({hourly_rsi_prev:.1f} → {hourly_rsi:.1f})")
        elif hourly_rsi <= 55.0:
            score += 9.0
            reasons.append(f"1H RSI rising ({hourly_rsi:.1f})")
        else:
            score += 5.0
    elif 35.0 <= hourly_rsi <= 50.0:
        score += 5.0

    if vol_ratio_20 >= 1.3:
        score += 10.0
        reasons.append(f"Volume surge {vol_ratio_20:.2f}x 20D avg")
    elif vol_ratio_20 >= 1.0:
        score += 10.0 * ((vol_ratio_20 - 1.0) / 0.3)

    return round(min(40.0, max(0.0, score)), 1), reasons


def score_shadow_accumulation(
    shadow_5d_avg: float | None,
    shadow_5d_trend: float | None,
) -> tuple[float, list[str]]:
    """Base Shadow Market Accumulation (0-40 scale) + human-readable drivers."""
    if shadow_5d_avg is None:
        return 0.0, []

    reasons: list[str] = []
    level_pts = 0.0
    if shadow_5d_avg > 0.42:
        level_pts = min(25.0, ((shadow_5d_avg - 0.42) / 0.16) * 25.0)
        if shadow_5d_avg >= 0.48:
            reasons.append(f"FINRA 5D short ratio elevated ({shadow_5d_avg * 100:.1f}%)")

    trend_pts = 0.0
    if shadow_5d_trend is not None and shadow_5d_trend > 0:
        trend_pts = min(15.0, (shadow_5d_trend / 0.015) * 15.0)
        if shadow_5d_trend >= 0.003:
            reasons.append(f"FINRA short ratio trending up (+{shadow_5d_trend * 100:.2f}%/d)")

    return round(min(40.0, level_pts + trend_pts), 1), reasons


def score_options_and_trend(
    price: float,
    sma_50: float | None,
    sma_200: float | None,
    call_put_vol_ratio: float | None,
) -> tuple[float, list[str]]:
    """Base Options Flow & Trend (0-20 scale) + human-readable drivers."""
    score = 0.0
    reasons: list[str] = []

    if call_put_vol_ratio is not None:
        if call_put_vol_ratio >= 1.5:
            score += 10.0
            reasons.append(f"Bullish 30-60 DTE call flow (C/P {call_put_vol_ratio:.2f}x)")
        elif call_put_vol_ratio >= 0.8:
            score += 10.0 * ((call_put_vol_ratio - 0.8) / 0.7)
            if call_put_vol_ratio >= 1.15:
                reasons.append(f"Positive call flow (C/P {call_put_vol_ratio:.2f}x)")

    above_or_near_50 = sma_50 is not None and price >= sma_50 * 0.97
    above_or_near_200 = sma_200 is not None and price >= sma_200 * 0.97

    if above_or_near_50 and above_or_near_200:
        score += 10.0
        reasons.append("Price holding above/near 50 & 200 SMA")
    elif above_or_near_50:
        score += 6.0
        reasons.append("Price near/above 50 SMA")
    elif above_or_near_200:
        score += 6.0
        reasons.append("Price near/above 200 SMA")

    return round(min(20.0, max(0.0, score)), 1), reasons


# ---------------------------------------------------------------------------
# Main Watchlist Scanner
# ---------------------------------------------------------------------------

def scan_watchlist(
    tickers: list[str] | None = None,
    option_precheck_min: float = 25.0,
    weights: dict[str, float] | None = None,
) -> list[ScanResult]:
    """Scan all tickers in the watchlist and return ranked ScanResult objects."""
    symbols = list(dict.fromkeys(t.strip().upper() for t in (tickers or DEFAULT_WATCHLIST) if t.strip()))
    if not symbols:
        return []

    active_weights = dict(weights or load_weights()["weights"])
    finra_map = fetch_finra_short_data(symbols)
    results: list[ScanResult] = []

    for sym in symbols:
        try:
            tk = yf.Ticker(sym)
            daily_full = _normalize_ohlcv(tk.history(period="1y", interval="1d", auto_adjust=False))
            hourly_df = _normalize_ohlcv(tk.history(period="1mo", interval="60m", auto_adjust=False))

            if daily_full.empty or len(daily_full) < 25:
                raise ValueError("Insufficient daily OHLCV history")

            daily_full["RSI_14"] = compute_wilders_rsi(daily_full["Close"], 14)
            daily_full["SMA_50"] = daily_full["Close"].rolling(50).mean()
            daily_full["SMA_200"] = daily_full["Close"].rolling(200).mean()
            daily_full["Vol_MA20"] = daily_full["Volume"].rolling(20).mean()

            daily_6m = daily_full.tail(126).copy()
            latest_daily = daily_6m.iloc[-1]
            price = float(latest_daily["Close"])
            daily_rsi = float(latest_daily["RSI_14"]) if pd.notna(latest_daily["RSI_14"]) else 50.0
            vol_ma20 = float(latest_daily["Vol_MA20"]) if pd.notna(latest_daily["Vol_MA20"]) else 0.0
            vol_ratio_20 = float(latest_daily["Volume"]) / vol_ma20 if vol_ma20 > 0 else 1.0
            sma_50 = float(latest_daily["SMA_50"]) if pd.notna(latest_daily["SMA_50"]) else None
            sma_200 = float(latest_daily["SMA_200"]) if pd.notna(latest_daily["SMA_200"]) else None
            hv_30 = compute_hv30(daily_full["Close"])

            if not hourly_df.empty and len(hourly_df) >= 16:
                hourly_rsi_series = compute_wilders_rsi(hourly_df["Close"], 14).dropna()
                hourly_rsi = float(hourly_rsi_series.iloc[-1]) if len(hourly_rsi_series) >= 1 else 50.0
                hourly_rsi_prev = float(hourly_rsi_series.iloc[-2]) if len(hourly_rsi_series) >= 2 else hourly_rsi
            else:
                hourly_rsi, hourly_rsi_prev = 50.0, 50.0

            finra_info = finra_map.get(sym, {"avg": None, "trend": None, "series": []})
            shadow_avg = finra_info["avg"]
            shadow_trend = finra_info["trend"]
            shadow_series = finra_info["series"]

            raw_rsi, rsi_reasons = score_rsi_reversal(daily_rsi, hourly_rsi, hourly_rsi_prev, vol_ratio_20)
            raw_shadow, shadow_reasons = score_shadow_accumulation(shadow_avg, shadow_trend)

            # Scale by active weights
            rsi_sc = round(raw_rsi * (active_weights["rsi"] / 40.0), 1)
            shadow_sc = round(raw_shadow * (active_weights["shadow"] / 40.0), 1)

            if (raw_rsi + raw_shadow) >= option_precheck_min:
                option = inspect_option_chain(tk, price, hv_30)
            else:
                option = OptionSuggestion(hv_30=hv_30, safety_status="Skipped")

            raw_opt, opt_reasons = score_options_and_trend(
                price=price,
                sma_50=sma_50,
                sma_200=sma_200,
                call_put_vol_ratio=option.call_put_vol_ratio,
            )
            opt_trend_sc = round(raw_opt * (active_weights["options_trend"] / 20.0), 1)
            total_sc = round(min(100.0, rsi_sc + shadow_sc + opt_trend_sc), 1)

            results.append(
                ScanResult(
                    ticker=sym,
                    price=price,
                    daily_rsi=round(daily_rsi, 1),
                    hourly_rsi=round(hourly_rsi, 1),
                    hourly_rsi_prev=round(hourly_rsi_prev, 1),
                    vol_ratio_20=round(vol_ratio_20, 2),
                    sma_50=sma_50,
                    sma_200=sma_200,
                    hv_30=hv_30,
                    shadow_5d_avg=shadow_avg,
                    shadow_5d_trend=shadow_trend,
                    shadow_daily_series=shadow_series,
                    rsi_score=rsi_sc,
                    shadow_score=shadow_sc,
                    options_trend_score=opt_trend_sc,
                    total_score=total_sc,
                    option=option,
                    daily_df=daily_6m,
                    source_reasons=rsi_reasons + shadow_reasons + opt_reasons,
                    weights_used=active_weights,
                )
            )
        except Exception as exc:
            results.append(
                ScanResult(
                    ticker=sym,
                    price=0.0,
                    daily_rsi=0.0,
                    hourly_rsi=0.0,
                    hourly_rsi_prev=0.0,
                    vol_ratio_20=0.0,
                    sma_50=None,
                    sma_200=None,
                    hv_30=None,
                    shadow_5d_avg=None,
                    shadow_5d_trend=None,
                    shadow_daily_series=[],
                    rsi_score=0.0,
                    shadow_score=0.0,
                    options_trend_score=0.0,
                    total_score=0.0,
                    option=OptionSuggestion(safety_status="Error"),
                    daily_df=pd.DataFrame(),
                    source_reasons=[],
                    weights_used=active_weights,
                    error=str(exc),
                )
            )

    results.sort(key=lambda r: r.total_score, reverse=True)
    return results


# ---------------------------------------------------------------------------
# Notifications: Native Android Push (ntfy.sh) & Discord Webhook (1x/day cooldown)
# ---------------------------------------------------------------------------

def _load_cooldown(cooldown_path: Path) -> dict[str, str]:
    if cooldown_path.exists():
        try:
            return json.loads(cooldown_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cooldown(cooldown: dict[str, str], cooldown_path: Path) -> None:
    cooldown_path.write_text(json.dumps(cooldown, indent=2), encoding="utf-8")


def send_ntfy_alert(
    topic: str,
    result: ScanResult,
    cooldown_path: Path = COOLDOWN_FILE,
    bypass_cooldown: bool = False,
) -> bool:
    """Send a free native phone push notification via ntfy.sh with signal source/drivers."""
    clean_topic = topic.strip().removeprefix("https://ntfy.sh/").removeprefix("http://ntfy.sh/").strip("/")
    if not clean_topic:
        return False

    today_str = date.today().isoformat()
    key = f"ntfy:{result.ticker}"
    cooldown = _load_cooldown(cooldown_path)
    if not bypass_cooldown and cooldown.get(key) == today_str:
        return False

    shadow_str = f"{result.shadow_5d_avg * 100:.1f}%" if result.shadow_5d_avg is not None else "N/A"
    drivers = "\n".join(f"• {r}" for r in result.source_reasons) if result.source_reasons else "• Technical confluence"
    warnings = f"Warnings: {', '.join(result.option.safety_warnings)}" if result.option.safety_warnings else "Safety Gate: PASS"

    body = (
        f"Price: ${result.price:.2f} | Score: {result.total_score:.1f}/100\n"
        f"RSI (D/1H): {result.daily_rsi:.1f} / {result.hourly_rsi:.1f} | FINRA 5D: {shadow_str}\n"
        f"Call: {result.option.summary_label()}\n"
        f"{warnings}\n\n"
        f"Why it popped:\n{drivers}"
    )

    headers = {
        "Title": f"BUY Signal: {result.ticker} ({result.total_score:.0f}/100)",
        "Priority": "high" if result.option.safety_status == "Pass" else "default",
        "Tags": "chart_with_upwards_trend,white_check_mark" if result.option.safety_status == "Pass" else "warning",
    }

    try:
        resp = requests.post(f"https://ntfy.sh/{clean_topic}", data=body.encode("utf-8"), headers=headers, timeout=10)
        if 200 <= resp.status_code < 300:
            if not bypass_cooldown:
                cooldown[key] = today_str
                _save_cooldown(cooldown, cooldown_path)
            return True
    except requests.RequestException:
        pass
    return False


def send_test_ntfy(topic: str) -> bool:
    """Send a quick test push notification to verify phone setup."""
    clean_topic = topic.strip().removeprefix("https://ntfy.sh/").removeprefix("http://ntfy.sh/").strip("/")
    if not clean_topic:
        return False
    try:
        resp = requests.post(
            f"https://ntfy.sh/{clean_topic}",
            data="Your Swing Options Scanner push alerts are connected!".encode("utf-8"),
            headers={"Title": "Swing Scanner Connected", "Tags": "rocket"},
            timeout=10,
        )
        return 200 <= resp.status_code < 300
    except requests.RequestException:
        return False


def send_discord_alert(
    webhook_url: str,
    result: ScanResult,
    cooldown_path: Path = COOLDOWN_FILE,
) -> bool:
    """Send a Discord webhook embed with signal sources if not already alerted today."""
    if not webhook_url or not webhook_url.strip().startswith("http"):
        return False

    today_str = date.today().isoformat()
    key = f"discord:{result.ticker}"
    cooldown = _load_cooldown(cooldown_path)
    if cooldown.get(key) == today_str:
        return False

    shadow_str = f"{result.shadow_5d_avg * 100:.1f}%" if result.shadow_5d_avg is not None else "N/A"
    warnings_str = "; ".join(result.option.safety_warnings) if result.option.safety_warnings else "All clear"

    payload = {
        "username": "Swing Options Scanner",
        "embeds": [
            {
                "title": f"BUY Setup: {result.ticker} — Score {result.total_score:.1f}/100",
                "color": 0x22C55E if result.option.safety_status == "Pass" else 0xF59E0B,
                "fields": [
                    {"name": "Price", "value": f"${result.price:.2f}", "inline": True},
                    {"name": "Daily / 1H RSI", "value": f"{result.daily_rsi:.1f} / {result.hourly_rsi:.1f}", "inline": True},
                    {"name": "5D Shadow Short", "value": shadow_str, "inline": True},
                    {"name": "Signal Source / Drivers", "value": result.source_summary(), "inline": False},
                    {"name": "Suggested Call (30-60 DTE)", "value": result.option.summary_label(), "inline": False},
                    {"name": "Safety Gate", "value": f"{result.option.safety_status} ({warnings_str})", "inline": False},
                ],
                "timestamp": datetime.utcnow().isoformat() + "Z",
            }
        ],
    }

    try:
        resp = requests.post(webhook_url.strip(), json=payload, timeout=10)
        if 200 <= resp.status_code < 300:
            cooldown[key] = today_str
            _save_cooldown(cooldown, cooldown_path)
            return True
    except requests.RequestException:
        pass
    return False


# ---------------------------------------------------------------------------
# Paper-Tracking Signal Logger & Scoreboard Evaluator
# ---------------------------------------------------------------------------

SIGNAL_LOG_COLUMNS = [
    "timestamp",
    "date",
    "ticker",
    "price",
    "score",
    "rsi_score",
    "shadow_score",
    "options_trend_score",
    "daily_rsi",
    "hourly_rsi",
    "vol_ratio_20",
    "shadow_5d_pct",
    "contract",
    "expiration",
    "strike",
    "delta",
    "iv_pct",
    "spread_pct",
    "open_interest",
    "safety_gate",
    "warnings",
    "source_summary",
]


def log_signals_to_csv(
    results: list[ScanResult],
    threshold: float,
    csv_path: Path = SIGNAL_LOG_FILE,
) -> int:
    """Append triggered BUY signals (>= threshold) to signal_log.csv once per ticker per day."""
    today_str = date.today().isoformat()
    existing_keys: set[tuple[str, str]] = set()

    if csv_path.exists():
        try:
            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    existing_keys.add((row.get("date", ""), row.get("ticker", "")))
        except Exception:
            pass

    new_rows: list[dict[str, Any]] = []
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for r in results:
        if r.error or r.total_score < threshold:
            continue
        if (today_str, r.ticker) in existing_keys:
            continue
        new_rows.append(
            {
                "timestamp": now_iso,
                "date": today_str,
                "ticker": r.ticker,
                "price": round(r.price, 2),
                "score": r.total_score,
                "rsi_score": r.rsi_score,
                "shadow_score": r.shadow_score,
                "options_trend_score": r.options_trend_score,
                "daily_rsi": r.daily_rsi,
                "hourly_rsi": r.hourly_rsi,
                "vol_ratio_20": r.vol_ratio_20,
                "shadow_5d_pct": round(r.shadow_5d_avg * 100, 2) if r.shadow_5d_avg is not None else "",
                "contract": r.option.contract_symbol,
                "expiration": r.option.expiration,
                "strike": r.option.strike,
                "delta": round(r.option.delta, 2) if r.option.delta is not None else "",
                "iv_pct": round(r.option.implied_volatility * 100, 1) if r.option.implied_volatility else "",
                "spread_pct": round(r.option.spread_pct, 1) if r.option.spread_pct is not None else "",
                "open_interest": r.option.open_interest,
                "safety_gate": r.option.safety_status,
                "warnings": "; ".join(r.option.safety_warnings),
                "source_summary": r.source_summary(),
            }
        )
        existing_keys.add((today_str, r.ticker))

    if not new_rows:
        return 0

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SIGNAL_LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(new_rows)
    return len(new_rows)


def evaluate_scoreboard(
    csv_path: Path = SIGNAL_LOG_FILE,
    target_pct: float = 5.0,
    stop_pct: float = -5.0,
    horizon_days: int = 15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Evaluate every logged BUY signal against subsequent market prices.
    Verdict rules (multi-day to multi-week swing):
    - TRUE BUY: Hits +target_pct (default +5%) before -stop_pct within horizon_days,
                OR closes >= +3% at horizon_days.
    - FALSE BUY: Hits stop_pct (default -5%) first, OR finishes < +3% after horizon_days.
    - OPEN: Still inside horizon_days without hitting target or stop.
    """
    empty_stats = {
        "total": 0,
        "resolved": 0,
        "true_buys": 0,
        "false_buys": 0,
        "open_signals": 0,
        "win_rate_pct": None,
        "avg_return_pct": None,
        "avg_mfe_pct": None,
    }
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return pd.DataFrame(), empty_stats

    df = pd.read_csv(csv_path)
    if df.empty or "ticker" not in df.columns or "date" not in df.columns:
        return pd.DataFrame(), empty_stats

    # Fetch 6mo history once per unique ticker
    price_cache: dict[str, pd.DataFrame] = {}
    for sym in df["ticker"].dropna().unique():
        try:
            hist = _normalize_ohlcv(yf.Ticker(str(sym)).history(period="6mo", interval="1d", auto_adjust=False))
            price_cache[str(sym)] = hist
        except Exception:
            price_cache[str(sym)] = pd.DataFrame()

    evaluated_rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        sym = str(row["ticker"])
        entry_price = float(row["price"])
        entry_dt = pd.to_datetime(row["date"])
        hist = price_cache.get(sym, pd.DataFrame())

        after = hist[hist.index > entry_dt] if not hist.empty else pd.DataFrame()
        window = after.head(horizon_days)
        days_elapsed = len(after)

        if after.empty or entry_price <= 0:
            curr_price = entry_price
            curr_ret = 0.0
            ret_5d = None
            ret_10d = None
            mfe = 0.0
            mae = 0.0
            verdict = "OPEN"
        else:
            curr_price = float(after["Close"].iloc[-1])
            curr_ret = ((curr_price - entry_price) / entry_price) * 100.0
            ret_5d = ((float(after["Close"].iloc[4]) - entry_price) / entry_price) * 100.0 if len(after) >= 5 else None
            ret_10d = ((float(after["Close"].iloc[9]) - entry_price) / entry_price) * 100.0 if len(after) >= 10 else None
            mfe = ((float(window["High"].max()) - entry_price) / entry_price) * 100.0
            mae = ((float(window["Low"].min()) - entry_price) / entry_price) * 100.0

            verdict = "OPEN"
            for _, bar in window.iterrows():
                bar_high_pct = ((float(bar["High"]) - entry_price) / entry_price) * 100.0
                bar_low_pct = ((float(bar["Low"]) - entry_price) / entry_price) * 100.0
                if bar_high_pct >= target_pct:
                    verdict = "TRUE BUY"
                    break
                if bar_low_pct <= stop_pct:
                    verdict = "FALSE BUY"
                    break
            if verdict == "OPEN" and len(after) >= horizon_days:
                close_h_pct = ((float(window["Close"].iloc[-1]) - entry_price) / entry_price) * 100.0
                verdict = "TRUE BUY" if close_h_pct >= 3.0 else "FALSE BUY"

        evaluated_rows.append(
            {
                "date": row["date"],
                "ticker": sym,
                "entry_price": round(entry_price, 2),
                "current_price": round(curr_price, 2),
                "score": float(row.get("score", 0.0)),
                "rsi_score": float(row.get("rsi_score", 0.0)) if pd.notna(row.get("rsi_score")) else 0.0,
                "shadow_score": float(row.get("shadow_score", 0.0)) if pd.notna(row.get("shadow_score")) else 0.0,
                "options_trend_score": float(row.get("options_trend_score", 0.0)) if pd.notna(row.get("options_trend_score")) else 0.0,
                "days_elapsed": days_elapsed,
                "current_return_pct": round(curr_ret, 2),
                "ret_5d_pct": round(ret_5d, 2) if ret_5d is not None else None,
                "ret_10d_pct": round(ret_10d, 2) if ret_10d is not None else None,
                "mfe_pct": round(mfe, 2),
                "mae_pct": round(mae, 2),
                "verdict": verdict,
                "contract": row.get("contract", "N/A"),
                "source_summary": row.get("source_summary", ""),
            }
        )

    scored_df = pd.DataFrame(evaluated_rows)
    true_cnt = int((scored_df["verdict"] == "TRUE BUY").sum())
    false_cnt = int((scored_df["verdict"] == "FALSE BUY").sum())
    open_cnt = int((scored_df["verdict"] == "OPEN").sum())
    resolved = true_cnt + false_cnt

    stats = {
        "total": len(scored_df),
        "resolved": resolved,
        "true_buys": true_cnt,
        "false_buys": false_cnt,
        "open_signals": open_cnt,
        "win_rate_pct": round((true_cnt / resolved) * 100.0, 1) if resolved > 0 else None,
        "avg_return_pct": round(float(scored_df["current_return_pct"].mean()), 2),
        "avg_mfe_pct": round(float(scored_df["mfe_pct"].mean()), 2),
    }
    return scored_df, stats


# ---------------------------------------------------------------------------
# Self-Improving Weight Optimizer
# ---------------------------------------------------------------------------

def compute_self_tuned_weights(
    scored_df: pd.DataFrame,
    current_weights: dict[str, float],
    min_resolved: int = 5,
    learning_rate: float = 0.20,
) -> dict[str, Any]:
    """
    Compare pillar strength on TRUE BUY vs FALSE BUY outcomes and nudge weights
    toward pillars with positive predictive edge, bounded safely to [10, 60].
    """
    if scored_df.empty:
        return {"ready": False, "reason": "No logged signals yet.", "recommended": dict(current_weights), "edges": {}}

    true_df = scored_df[scored_df["verdict"] == "TRUE BUY"]
    false_df = scored_df[scored_df["verdict"] == "FALSE BUY"]
    resolved = len(true_df) + len(false_df)

    if resolved < min_resolved or true_df.empty or false_df.empty:
        return {
            "ready": False,
            "reason": f"Need at least {min_resolved} resolved signals (including both TRUE and FALSE outcomes). Currently {resolved} resolved ({len(true_df)} TRUE / {len(false_df)} FALSE).",
            "recommended": dict(current_weights),
            "edges": {},
        }

    col_map = {
        "rsi": "rsi_score",
        "shadow": "shadow_score",
        "options_trend": "options_trend_score",
    }

    edges: dict[str, float] = {}
    for key, col in col_map.items():
        w = max(float(current_weights.get(key, 1.0)), 1.0)
        t_mean = float(true_df[col].mean()) / w
        f_mean = float(false_df[col].mean()) / w
        edges[key] = round(t_mean - f_mean, 4)

    avg_edge = sum(edges.values()) / len(edges)
    raw_new: dict[str, float] = {}
    for key in ("rsi", "shadow", "options_trend"):
        rel_edge = edges[key] - avg_edge
        adjusted = float(current_weights[key]) * (1.0 + learning_rate * rel_edge)
        raw_new[key] = min(60.0, max(10.0, adjusted))

    total = sum(raw_new.values())
    recommended = {k: round(v * 100.0 / total, 1) for k, v in raw_new.items()}
    drift = round(100.0 - sum(recommended.values()), 1)
    recommended["rsi"] = round(recommended["rsi"] + drift, 1)

    return {
        "ready": True,
        "reason": f"Evaluated {resolved} resolved signals ({len(true_df)} TRUE / {len(false_df)} FALSE).",
        "recommended": recommended,
        "edges": edges,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint for Scheduled Background Scans (GitHub Actions)
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run scheduled swing-options scan & alerts.")
    parser.add_argument("--threshold", type=float, default=float(os.getenv("BUY_THRESHOLD", "75")))
    parser.add_argument("--ntfy-topic", type=str, default=os.getenv("NTFY_TOPIC", ""))
    parser.add_argument("--discord-webhook", type=str, default=os.getenv("DISCORD_WEBHOOK", ""))
    parser.add_argument("--auto-tune", action="store_true", help="Auto-apply self-tuned weights if ready")
    args = parser.parse_args()

    w_state = load_weights()
    results = scan_watchlist(DEFAULT_WATCHLIST, weights=w_state["weights"])
    logged = log_signals_to_csv(results, threshold=args.threshold)

    sent_ntfy = 0
    sent_discord = 0
    for r in results:
        if not r.error and r.total_score >= args.threshold:
            if args.ntfy_topic and send_ntfy_alert(args.ntfy_topic, r):
                sent_ntfy += 1
            if args.discord_webhook and send_discord_alert(args.discord_webhook, r):
                sent_discord += 1

    scored_df, stats = evaluate_scoreboard()
    if (args.auto_tune or w_state.get("auto_tune")) and not scored_df.empty:
        tune = compute_self_tuned_weights(scored_df, w_state["weights"])
        if tune["ready"]:
            save_weights(
                tune["recommended"],
                auto_tune=True,
                note="scheduled_auto_tune",
                win_rate=stats["win_rate_pct"],
            )

    print(
        f"Scan complete | Tickers: {len(results)} | New BUY logged: {logged} | "
        f"ntfy sent: {sent_ntfy} | Discord sent: {sent_discord} | "
        f"Scoreboard Win Rate: {stats['win_rate_pct']}%"
    )


if __name__ == "__main__":
    main()
