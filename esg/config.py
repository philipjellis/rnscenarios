"""
config.py — Configuration Loading and Validation
=================================================
Reads config.json and all referenced parameter files, performs validation,
and provides a single Config dataclass consumed by all other modules.

Responsibilities
----------------
- Parse config.json
- Load and validate asset CSV files (assets_us.csv / assets_uk.csv)
- Load equity stochastic vol parameters CSV
- Load and validate correlation matrix CSV (must be symmetric, positive semi-definite)
- Load Hull-White parameters JSON
- Load credit spreads JSON
- Resolve which country-specific files to use based on config["country"]
- Raise clear, actionable errors if any file is missing or malformed

Usage
-----
    from esg.config import load_config
    cfg = load_config("config.json")
    # cfg.country, cfg.num_scenarios, cfg.assets, cfg.corr_matrix, etc.
"""

import json
import os
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class HullWhiteParams:
    """Parameters for the Hull-White one-factor model.

    Attributes
    ----------
    a : float
        Mean reversion speed (per year).
    sigma : float
        Short rate volatility (per year, in rate units).
    """
    a: float
    sigma: float


@dataclass
class AssetConfig:
    """Configuration for a single asset class.

    Attributes
    ----------
    asset_id : str
        Short identifier used as the output filename stem.
    asset_name : str
        Human-readable name.
    asset_type : str
        One of: 'equity', 'govt_bond', 'corp_bond', 'money_market'.
    tickers : list of str
        yfinance tickers. Empty for money_market and bond assets.
    weights : list of float
        Blend weights (same length as tickers, sum to 1.0).
    target_duration : float or None
        Target duration in years (govt_bond and corp_bond only).
    credit_quality : str or None
        NAIC quality designation (corp_bond only).
    sigma_override : float or None
        Manual annual volatility. None means estimate from history.
    div_yield_override : float or None
        Manual dividend yield. None means estimate from history.
    hist_lookback_years : int
        Years of history to use for parameter estimation.
    """
    asset_id: str
    asset_name: str
    asset_type: str
    tickers: List[str]
    weights: List[float]
    target_duration: Optional[float]
    credit_quality: Optional[str]
    sigma_override: Optional[float]
    div_yield_override: Optional[float]
    hist_lookback_years: int


@dataclass
class EquityVolParams:
    """Stochastic volatility parameters for one equity asset (AAA framework).

    The log-volatility process is:
        v(t+dt) = v(t) + kappa * (mu_v - v(t)) * dt + xi * sqrt(dt) * Z_v

    where v(t) = ln(annualised_volatility(t)).

    The risk-neutral log-return process is:
        ln(S(t+dt)/S(t)) = (r(t) - q - 0.5*exp(2*v(t))) * dt
                           + exp(v(t)) * sqrt(dt) * Z_s

    with Corr(Z_v, Z_s) = rho (the leverage effect).

    Attributes
    ----------
    asset_id : str
    kappa : float
        Mean reversion speed of log-vol (per year).
    mu_v : float
        Long-run mean of log-vol = ln(long_run_annual_vol).
    xi : float
        Volatility of log-vol (vol-of-vol, per year).
    rho : float
        Correlation between log-vol and log-return shocks.
    v0 : float
        Initial log-vol = ln(initial_annual_vol).
    div_yield : float
        Annual dividend yield (used if no historical estimate available).
    """
    asset_id: str
    kappa: float
    mu_v: float
    xi: float
    rho: float
    v0: float
    div_yield: float


@dataclass
class Config:
    """Master configuration object passed to all ESG modules.

    Attributes
    ----------
    country : str
        'US' or 'UK'.
    projection_years : int
    frequency : str
        'monthly' or 'annual'.
    num_scenarios : int
    random_seed : int or None
    output_dir : str
    output_formats : list of str
    params_dir : str
    hw_params : HullWhiteParams
    assets : list of AssetConfig
    equity_vol_params : dict mapping asset_id -> EquityVolParams
    corr_matrix : np.ndarray
        12x12 correlation matrix (11 AAA factors + interest rate).
    corr_factors : list of str
        Factor labels matching rows/columns of corr_matrix.
    credit_spreads : dict
    yield_curve_tenors : list of float
    hist_lookback_years : int
    calibrate_hw_from_market : bool
    """
    country: str
    projection_years: int
    frequency: str
    num_scenarios: int
    random_seed: Optional[int]
    output_dir: str
    output_formats: List[str]
    params_dir: str
    hw_params: HullWhiteParams
    assets: List[AssetConfig]
    equity_vol_params: dict
    corr_matrix: np.ndarray
    corr_factors: List[str]
    credit_spreads: dict
    yield_curve_tenors: List[float]
    hist_lookback_years: int
    calibrate_hw_from_market: bool


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")
    with open(path) as f:
        return json.load(f)


def _load_assets(path: str) -> List[AssetConfig]:
    """Parse the asset configuration CSV.

    Lines beginning with '#' are treated as comments and skipped.
    Empty optional fields are treated as None.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Asset config file not found: {path}")

    rows = []
    with open(path) as f:
        lines = [l for l in f if not l.startswith('#') and l.strip()]

    df = pd.read_csv(pd.io.common.StringIO('\n'.join(lines)))
    df.columns = [c.strip() for c in df.columns]

    for _, row in df.iterrows():
        tickers = [t.strip() for t in str(row.get('tickers', '')).split('|') if t.strip()]
        raw_weights = str(row.get('weights', '1.0'))
        weights = [float(w.strip()) for w in raw_weights.split('|') if w.strip()]

        def _optional_float(val):
            try:
                v = str(val).strip()
                return float(v) if v and v.lower() != 'nan' else None
            except (ValueError, TypeError):
                return None

        def _optional_str(val):
            v = str(val).strip() if val is not None else ''
            return v if v and v.lower() != 'nan' else None

        rows.append(AssetConfig(
            asset_id=str(row['asset_id']).strip(),
            asset_name=str(row['asset_name']).strip(),
            asset_type=str(row['asset_type']).strip(),
            tickers=tickers,
            weights=weights,
            target_duration=_optional_float(row.get('target_duration')),
            credit_quality=_optional_str(row.get('credit_quality')),
            sigma_override=_optional_float(row.get('sigma_override')),
            div_yield_override=_optional_float(row.get('div_yield_override')),
            hist_lookback_years=int(float(str(row.get('hist_lookback_years', 10)).strip()))
            if str(row.get('hist_lookback_years', '')).strip() else 10,
        ))
    return rows


def _load_equity_vol_params(path: str) -> dict:
    """Parse the equity stochastic vol parameters CSV.

    Returns a dict mapping asset_id -> EquityVolParams.
    Lines beginning with '#' are treated as comments.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Equity vol params file not found: {path}")

    with open(path) as f:
        lines = [l for l in f if not l.startswith('#') and l.strip()]

    df = pd.read_csv(pd.io.common.StringIO('\n'.join(lines)))
    df.columns = [c.strip() for c in df.columns]

    result = {}
    for _, row in df.iterrows():
        aid = str(row['asset_id']).strip()
        result[aid] = EquityVolParams(
            asset_id=aid,
            kappa=float(row['kappa']),
            mu_v=float(row['mu_v']),
            xi=float(row['xi']),
            rho=float(row['rho']),
            v0=float(row['v0']),
            div_yield=float(row['div_yield']),
        )
    return result


def _load_corr_matrix(path: str):
    """Parse the correlation matrix CSV.

    The first column is a factor label column (ignored for the matrix values).
    Validates: symmetric, diagonal = 1, positive semi-definite.

    Returns
    -------
    matrix : np.ndarray of shape (N, N)
    factors : list of str
        Factor labels (from the 'factor' column).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Correlation matrix file not found: {path}")

    with open(path) as f:
        lines = [l for l in f if not l.startswith('#') and l.strip()]

    df = pd.read_csv(pd.io.common.StringIO('\n'.join(lines)), index_col=0)
    factors = list(df.index)
    matrix = df.values.astype(float)

    # Validation
    n = matrix.shape[0]
    if matrix.shape != (n, n):
        raise ValueError(f"Correlation matrix in {path} is not square: shape {matrix.shape}")

    if not np.allclose(matrix, matrix.T, atol=1e-6):
        raise ValueError(f"Correlation matrix in {path} is not symmetric.")

    diag = np.diag(matrix)
    if not np.allclose(diag, 1.0, atol=1e-6):
        raise ValueError(f"Correlation matrix diagonal entries are not all 1.0 in {path}.")

    eigenvalues = np.linalg.eigvalsh(matrix)
    if np.any(eigenvalues < -1e-8):
        raise ValueError(
            f"Correlation matrix in {path} is not positive semi-definite. "
            f"Minimum eigenvalue: {eigenvalues.min():.6f}. "
            "Adjust off-diagonal entries or apply a nearest-PSD correction."
        )

    return matrix, factors


def _load_hw_params(path: str) -> HullWhiteParams:
    data = _load_json(path)
    return HullWhiteParams(a=float(data['a']), sigma=float(data['sigma']))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def load_config(config_path: str = "config.json") -> Config:
    """Load and validate the full ESG configuration.

    Parameters
    ----------
    config_path : str
        Path to config.json.

    Returns
    -------
    Config
        Validated configuration object ready for use by other modules.

    Raises
    ------
    FileNotFoundError
        If any required file is missing.
    ValueError
        If any parameter fails validation.
    """
    raw = _load_json(config_path)

    country = str(raw.get('country', 'US')).upper()
    if country not in ('US', 'UK'):
        raise ValueError(f"config.country must be 'US' or 'UK', got '{country}'.")

    params_dir = raw.get('params_dir', './params')

    # --- Hull-White ---
    hw_section = raw.get('hull_white', {})
    hw_key = 'us_params_file' if country == 'US' else 'uk_params_file'
    hw_path = os.path.join(os.path.dirname(config_path), hw_section.get(hw_key, f'params/{country.lower()}_hw_params.json'))
    hw_params = _load_hw_params(hw_path)

    # --- Assets ---
    eq_section = raw.get('equity', {})
    assets_key = 'us_assets_file' if country == 'US' else 'uk_assets_file'
    assets_path = os.path.join(os.path.dirname(config_path), eq_section.get(assets_key, f'params/assets_{country.lower()}.csv'))
    assets = _load_assets(assets_path)

    # --- Equity vol params ---
    evp_key = 'us_equity_params_file' if country == 'US' else 'uk_equity_params_file'
    evp_path = os.path.join(os.path.dirname(config_path), eq_section.get(evp_key, f'params/{country.lower()}_equity_params.csv'))
    equity_vol_params = _load_equity_vol_params(evp_path)

    # --- Correlation matrix ---
    corr_section = raw.get('correlation', {})
    corr_key = 'us_matrix_file' if country == 'US' else 'uk_matrix_file'
    corr_path = os.path.join(os.path.dirname(config_path), corr_section.get(corr_key, f'params/{country.lower()}_correlation_matrix.csv'))
    corr_matrix, corr_factors = _load_corr_matrix(corr_path)

    # --- Credit spreads ---
    spreads_path = os.path.join(os.path.dirname(config_path), raw.get('credit_spreads_file', 'params/credit_spreads.json'))
    credit_spreads = _load_json(spreads_path)

    # --- Output dir ---
    output_dir = raw.get('output_dir', './output')
    os.makedirs(output_dir, exist_ok=True)

    random_seed = raw.get('random_seed')
    if random_seed is not None:
        random_seed = int(random_seed)

    return Config(
        country=country,
        projection_years=int(raw.get('projection_years', 70)),
        frequency=str(raw.get('frequency', 'monthly')),
        num_scenarios=int(raw.get('num_scenarios', 10000)),
        random_seed=random_seed,
        output_dir=output_dir,
        output_formats=list(raw.get('output_format', ['parquet'])),
        params_dir=params_dir,
        hw_params=hw_params,
        assets=assets,
        equity_vol_params=equity_vol_params,
        corr_matrix=corr_matrix,
        corr_factors=corr_factors,
        credit_spreads=credit_spreads,
        yield_curve_tenors=list(raw.get('yield_curve_output_tenors', [0.25, 0.5, 1, 2, 5, 10, 20, 30])),
        hist_lookback_years=int(eq_section.get('hist_lookback_years', 10)),
        calibrate_hw_from_market=bool(hw_section.get('calibrate_from_market', True)),
    )
