"""
data.py — Market Data Fetching and Parameter Estimation
========================================================
Fetches live market data required for model calibration and returns it in
a normalised form ready for use by hull_white.py and equity.py.

Data Sources
------------
US yield curve  : FRED (Federal Reserve Bank of St. Louis) via fredapi.
                  Key series used:
                    DGS3MO  - 3-Month Treasury Constant Maturity
                    DGS6MO  - 6-Month Treasury Constant Maturity
                    DGS1     - 1-Year Treasury Constant Maturity
                    DGS2     - 2-Year Treasury Constant Maturity
                    DGS5     - 5-Year Treasury Constant Maturity
                    DGS7     - 7-Year Treasury Constant Maturity
                    DGS10    - 10-Year Treasury Constant Maturity
                    DGS20    - 20-Year Treasury Constant Maturity
                    DGS30    - 30-Year Treasury Constant Maturity
                  Note: These are Treasury par yields, converted to zero coupon
                  rates via bootstrapping before use in Hull-White calibration.

UK yield curve  : Bank of England (BoE) Statistical Interactive Dataset API.
                  Endpoint: https://www.bankofengland.co.uk/boeapps/database/
                  Series used: IUMABEDR (SONIA) and gilt par yields at standard maturities.
                  Returned as spot (zero coupon) rates via BoE's published zero curve.

Equity history  : Yahoo Finance via yfinance.
                  Used to estimate historical volatility and dividend yield for each
                  equity asset class when sigma_override / div_yield_override are blank.

Usage
-----
    from esg.data import fetch_yield_curve, estimate_equity_params
    curve = fetch_yield_curve("US")       # returns dict {maturity_years: zero_rate}
    params = estimate_equity_params(asset_config, lookback_years=10)
"""

import warnings
import numpy as np
import pandas as pd
from datetime import date, timedelta
from typing import Dict, Optional

# Optional imports — warn clearly if missing rather than crashing at module load.
try:
    import yfinance as yf
except ImportError:
    yf = None

try:
    import fredapi
except ImportError:
    fredapi = None

try:
    import requests
except ImportError:
    requests = None


# ---------------------------------------------------------------------------
# FRED series IDs for US Treasury yields
# Keys are maturity in years; values are FRED series identifiers.
# ---------------------------------------------------------------------------
_FRED_SERIES = {
    0.25: "DGS3MO",
    0.5:  "DGS6MO",
    1.0:  "DGS1",
    2.0:  "DGS2",
    5.0:  "DGS5",
    7.0:  "DGS7",
    10.0: "DGS10",
    20.0: "DGS20",
    30.0: "DGS30",
}

# ---------------------------------------------------------------------------
# BoE API series codes for UK zero coupon gilt yields
# The BoE publishes instantaneous forward rates and spot (zero coupon) rates
# from their fitted yield curve model. We use spot rates directly.
# Series format: IUMABEDR = SONIA overnight, IUDBEDR = 5yr spot, etc.
# Full series list: https://www.bankofengland.co.uk/statistics/yield-curves
# ---------------------------------------------------------------------------
_BOE_SPOT_SERIES = {
    0.5:  "IUDSZPY",   # 6-month spot
    1.0:  "IUDSZY1",   # 1-year spot
    2.0:  "IUDSZY2",   # 2-year spot
    5.0:  "IUDSZY5",   # 5-year spot
    10.0: "IUDSZY10",  # 10-year spot
    20.0: "IUDSZY20",  # 20-year spot
    25.0: "IUDSZY25",  # 25-year spot (longest published)
}
_BOE_BASE_URL = "https://www.bankofengland.co.uk/boeapps/database/fromshowcolumns.asp"


# ---------------------------------------------------------------------------
# US yield curve
# ---------------------------------------------------------------------------

def fetch_us_yield_curve(fred_api_key: Optional[str] = None) -> Dict[float, float]:
    """Fetch the most recent US Treasury yield curve from FRED.

    Fetches par yields at standard maturities and converts to
    continuously-compounded zero coupon rates via bootstrapping.

    Parameters
    ----------
    fred_api_key : str, optional
        FRED API key. If None, attempts to read from the environment variable
        FRED_API_KEY. Register for a free key at https://fred.stlouisfed.org/docs/api/api_key.html

    Returns
    -------
    dict
        Mapping of maturity (years, float) -> continuously-compounded zero rate (float).
        e.g. {0.25: 0.0532, 0.5: 0.0541, 1.0: 0.0523, ...}

    Raises
    ------
    ImportError
        If the fredapi package is not installed.
    ValueError
        If no valid yield data can be retrieved.
    """
    if fredapi is None:
        raise ImportError("fredapi is required for US yield curve fetching. Install with: pip install fredapi")

    import os
    key = fred_api_key or os.environ.get("FRED_API_KEY", "")
    if not key:
        raise ValueError(
            "FRED API key not found. Set the FRED_API_KEY environment variable or pass fred_api_key= to fetch_us_yield_curve(). "
            "Register for a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
        )

    fred = fredapi.Fred(api_key=key)
    par_yields = {}

    for maturity, series_id in _FRED_SERIES.items():
        try:
            series = fred.get_series(series_id)
            series = series.dropna()
            if len(series) == 0:
                warnings.warn(f"FRED series {series_id} returned no data — skipping maturity {maturity}yr.")
                continue
            # FRED reports yields as percentages (e.g. 5.25 means 5.25%)
            par_yields[maturity] = float(series.iloc[-1]) / 100.0
        except Exception as e:
            warnings.warn(f"Failed to fetch FRED series {series_id}: {e}")

    if len(par_yields) < 3:
        raise ValueError(f"Too few yield curve points retrieved from FRED ({len(par_yields)}). Check your API key and network connection.")

    return _bootstrap_zero_rates(par_yields)


def _bootstrap_zero_rates(par_yields: Dict[float, float]) -> Dict[float, float]:
    """Convert par yields to continuously-compounded zero coupon rates.

    Uses simple bootstrapping assuming annual coupon payments.
    For maturities <= 1 year, par yield == zero rate (discount instruments).

    Parameters
    ----------
    par_yields : dict
        Maturity (years) -> par yield (decimal, e.g. 0.05 for 5%).

    Returns
    -------
    dict
        Maturity (years) -> continuously-compounded zero rate (decimal).
    """
    maturities = sorted(par_yields.keys())
    zero_rates = {}

    for T in maturities:
        c = par_yields[T]  # coupon rate = par yield for a par bond

        if T <= 1.0:
            # For short maturities, par yield ≈ zero yield
            # Convert from simple to continuous: r_cont = ln(1 + r_simple)
            zero_rates[T] = np.log(1 + c * T) / T if T > 0 else c
        else:
            # Bootstrap: PV of coupons + PV of principal = 1 (par bond)
            # Sum coupon PVs using already-bootstrapped zero rates (annual coupons assumed)
            coupon_pv = 0.0
            coupon_times = np.arange(1.0, T, 1.0)  # annual coupon dates before maturity

            for t in coupon_times:
                # Interpolate zero rate at t
                z_t = _interp_zero_rate(zero_rates, t)
                coupon_pv += c * np.exp(-z_t * t)

            # Remaining: (1 + c) at maturity T
            # 1 = coupon_pv + (1 + c) * exp(-z_T * T)
            # => exp(-z_T * T) = (1 - coupon_pv) / (1 + c)
            # => z_T = -ln((1 - coupon_pv) / (1 + c)) / T
            disc_T = (1.0 - coupon_pv) / (1.0 + c)
            if disc_T <= 0:
                warnings.warn(f"Bootstrap produced non-positive discount factor at T={T}. Using previous zero rate.")
                zero_rates[T] = _interp_zero_rate(zero_rates, T - 0.001)
            else:
                zero_rates[T] = -np.log(disc_T) / T

    return zero_rates


def _interp_zero_rate(zero_rates: dict, t: float) -> float:
    """Linear interpolation of zero rates for a given maturity t."""
    mats = sorted(zero_rates.keys())
    if len(mats) == 0:
        return 0.03  # fallback

    if t <= mats[0]:
        return zero_rates[mats[0]]
    if t >= mats[-1]:
        return zero_rates[mats[-1]]

    for i in range(len(mats) - 1):
        t1, t2 = mats[i], mats[i + 1]
        if t1 <= t <= t2:
            w = (t - t1) / (t2 - t1)
            return zero_rates[t1] * (1 - w) + zero_rates[t2] * w

    return zero_rates[mats[-1]]


# ---------------------------------------------------------------------------
# UK yield curve
# ---------------------------------------------------------------------------

def fetch_uk_yield_curve() -> Dict[float, float]:
    """Fetch the most recent UK gilt zero coupon yield curve from the Bank of England API.

    Returns
    -------
    dict
        Mapping of maturity (years, float) -> continuously-compounded zero rate (float).

    Raises
    ------
    ImportError
        If the requests package is not installed.
    ValueError
        If the BoE API returns no usable data.
    """
    if requests is None:
        raise ImportError("requests is required for UK yield curve fetching. Install with: pip install requests")

    zero_rates = {}
    today = date.today()
    start = today - timedelta(days=30)  # fetch last 30 days and take most recent

    for maturity, series_code in _BOE_SPOT_SERIES.items():
        try:
            params = {
                "XNSeries": series_code,
                "Datefrom": start.strftime("%d/%b/%Y"),
                "Dateto": today.strftime("%d/%b/%Y"),
                "VPD": "Y",
                "VFD": "N",
            }
            resp = requests.get(_BOE_BASE_URL, params=params, timeout=15)
            resp.raise_for_status()

            # BoE returns CSV-like text; parse the last non-empty numeric value
            lines = [l.strip() for l in resp.text.splitlines() if l.strip()]
            value = None
            for line in reversed(lines):
                parts = line.split(',')
                for part in reversed(parts):
                    try:
                        value = float(part.strip())
                        break
                    except ValueError:
                        continue
                if value is not None:
                    break

            if value is not None:
                # BoE reports as percentage, convert to decimal
                zero_rates[maturity] = value / 100.0

        except Exception as e:
            warnings.warn(f"Failed to fetch BoE series {series_code} for maturity {maturity}yr: {e}")

    if len(zero_rates) < 3:
        raise ValueError(
            f"Too few UK yield curve points retrieved from BoE ({len(zero_rates)}). "
            "Check network connection. BoE API may be temporarily unavailable."
        )

    return zero_rates


# ---------------------------------------------------------------------------
# Equity parameter estimation
# ---------------------------------------------------------------------------

def estimate_equity_params(
    asset_id: str,
    tickers: list,
    weights: list,
    lookback_years: int = 10,
    sigma_override: float = None,
    div_yield_override: float = None,
) -> dict:
    """Estimate annualised volatility and dividend yield from historical price data.

    For blended assets (multiple tickers), computes a weighted blend of
    individual asset returns before estimating vol and yield.

    Parameters
    ----------
    asset_id : str
        Used only for log messages.
    tickers : list of str
        yfinance tickers.
    weights : list of float
        Blend weights.
    lookback_years : int
        Years of history to fetch.
    sigma_override : float, optional
        If provided, skip vol estimation and return this value.
    div_yield_override : float, optional
        If provided, skip yield estimation and return this value.

    Returns
    -------
    dict with keys:
        'sigma'     : float, annualised volatility
        'div_yield' : float, annualised dividend yield
    """
    if yf is None:
        raise ImportError("yfinance is required for equity parameter estimation. Install with: pip install yfinance")

    if sigma_override is not None and div_yield_override is not None:
        return {'sigma': sigma_override, 'div_yield': div_yield_override}

    end = date.today()
    start = end - timedelta(days=int(lookback_years * 365.25))

    blended_returns = None
    blended_div_yield = 0.0

    for ticker, weight in zip(tickers, weights):
        try:
            data = yf.Ticker(ticker)
            hist = data.history(start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), interval='1mo')

            if hist.empty or len(hist) < 12:
                warnings.warn(f"Insufficient history for {ticker} ({asset_id}) — using default parameters.")
                continue

            # Monthly log returns
            prices = hist['Close'].dropna()
            log_returns = np.log(prices / prices.shift(1)).dropna()

            # Annualised vol from monthly returns
            monthly_vol = float(log_returns.std())
            annual_vol = monthly_vol * np.sqrt(12)

            # Dividend yield from yfinance info
            info = data.info
            dy = info.get('dividendYield', None) or info.get('trailingAnnualDividendYield', 0.0) or 0.0

            if blended_returns is None:
                blended_returns = log_returns * weight
            else:
                # Align indices before adding
                blended_returns = blended_returns.add(log_returns * weight, fill_value=0.0)

            blended_div_yield += dy * weight

        except Exception as e:
            warnings.warn(f"Failed to fetch data for {ticker} ({asset_id}): {e}")

    result = {}

    if sigma_override is not None:
        result['sigma'] = sigma_override
    elif blended_returns is not None and len(blended_returns) > 12:
        blended_monthly_vol = float(blended_returns.std())
        result['sigma'] = blended_monthly_vol * np.sqrt(12)
    else:
        warnings.warn(f"Could not estimate sigma for {asset_id} — using default 0.15.")
        result['sigma'] = 0.15

    if div_yield_override is not None:
        result['div_yield'] = div_yield_override
    else:
        result['div_yield'] = blended_div_yield

    return result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def fetch_yield_curve(country: str, fred_api_key: Optional[str] = None) -> Dict[float, float]:
    """Fetch the current yield curve for the specified country.

    Parameters
    ----------
    country : str
        'US' or 'UK'.
    fred_api_key : str, optional
        FRED API key (US only).

    Returns
    -------
    dict
        Maturity (years) -> continuously-compounded zero rate (decimal).
    """
    country = country.upper()
    if country == 'US':
        return fetch_us_yield_curve(fred_api_key=fred_api_key)
    elif country == 'UK':
        return fetch_uk_yield_curve()
    else:
        raise ValueError(f"Unknown country '{country}'. Must be 'US' or 'UK'.")
