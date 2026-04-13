"""
output.py — Scenario Output File Writer
========================================
Writes simulation results to Parquet and/or CSV files in the format:
    - Rows    : time steps (0 to projection_years, one row per step)
    - Columns : scenarios (scenario_0000 to scenario_9999)

One file is written per asset class. The yield curve is written as one
file per tenor (e.g. YIELD_CURVE_10Y.parquet).

Output File Structure
---------------------
For a run with 10,000 scenarios and 70 annual time steps:

    output/
    ├── annual/
    │   ├── US_SP500.parquet          (71 rows × 10,000 cols)  [or .csv]
    │   ├── US_RUSSELL2000.parquet
    │   ├── FOREIGN_EAFE.parquet
    │   ├── AGG_EQUITY.parquet
    │   ├── INT_GOVT_BOND.parquet
    │   ├── LT_CORP_BOND.parquet
    │   ├── MONEY_MARKET.parquet
    │   ├── SHORT_RATE.parquet
    │   ├── YIELD_CURVE_0.25Y.parquet  (yield at 3-month tenor)
    │   ├── YIELD_CURVE_1Y.parquet
    │   ├── ...
    │   └── YIELD_CURVE_30Y.parquet
    └── monthly/
        ├── US_SP500.parquet          (841 rows × 10,000 cols)
        └── ...

Row index: integer time step (0 = start, 1 = end of first period, etc.).
Column names: 'S0000', 'S0001', ..., 'S9999' (zero-padded scenario numbers).

Parquet vs CSV
--------------
Parquet is strongly recommended for large runs (monthly, 70 years, 10,000 scenarios).
CSV files are included for human-readable inspection but are significantly larger.

Usage (via run_esg.py — not typically called directly)
------------------------------------------------------
    from esg.output import write_results
    write_results(results, annual_results, config)
"""

import os
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from esg.config import Config


def _scenario_columns(num_scenarios: int) -> List[str]:
    """Generate column names S0000, S0001, ..., S9999."""
    width = len(str(num_scenarios - 1))
    return [f"S{i:0{width}d}" for i in range(num_scenarios)]


def _make_dataframe(arr: np.ndarray, num_scenarios: int) -> pd.DataFrame:
    """Convert a (num_steps+1, num_scenarios) array to a labelled DataFrame.

    Parameters
    ----------
    arr : np.ndarray, shape (T, N)
    num_scenarios : int

    Returns
    -------
    pd.DataFrame with integer index (time steps) and scenario column labels.
    """
    cols = _scenario_columns(num_scenarios)
    return pd.DataFrame(arr, columns=cols)


def _write_dataframe(df: pd.DataFrame, base_path: str, formats: List[str]):
    """Write a DataFrame to the specified formats.

    Parameters
    ----------
    df : pd.DataFrame
    base_path : str
        Full path without extension (e.g. './output/annual/US_SP500').
    formats : list of str
        e.g. ['parquet', 'csv']
    """
    for fmt in formats:
        if fmt == 'parquet':
            path = base_path + '.parquet'
            df.to_parquet(path, index=True, compression='snappy')
        elif fmt == 'csv':
            path = base_path + '.csv'
            df.to_csv(path, index=True)
        else:
            raise ValueError(f"Unsupported output format: '{fmt}'. Choose 'parquet' or 'csv'.")


def write_results(
    monthly_results: Optional[Dict[str, np.ndarray]],
    annual_results: Dict[str, np.ndarray],
    config: Config,
):
    """Write all simulation results to output files.

    Parameters
    ----------
    monthly_results : dict or None
        Full monthly resolution results from ESGSimulator.run().
        None if simulation was run at annual frequency.
    annual_results : dict
        Annual results (from ESGSimulator.get_annual_results()).
    config : Config
        ESG configuration.
    """
    print(f"\n{'='*60}")
    print("Writing output files...")
    print(f"{'='*60}")

    n = config.num_scenarios
    formats = config.output_formats
    output_dir = config.output_dir
    tenors = config.yield_curve_tenors

    # Create subdirectories
    annual_dir = os.path.join(output_dir, 'annual')
    monthly_dir = os.path.join(output_dir, 'monthly')
    os.makedirs(annual_dir, exist_ok=True)
    if monthly_results is not None:
        os.makedirs(monthly_dir, exist_ok=True)

    t0 = time.time()

    # --- Write annual files ---
    print(f"\nWriting annual files to {annual_dir}/")
    _write_result_set(annual_results, annual_dir, n, formats, tenors)

    # --- Write monthly files ---
    if monthly_results is not None:
        print(f"\nWriting monthly files to {monthly_dir}/")
        _write_result_set(monthly_results, monthly_dir, n, formats, tenors)

    print(f"\nAll files written in {time.time()-t0:.1f}s.")
    _print_file_summary(annual_dir, monthly_dir if monthly_results else None)


def _write_result_set(
    results: Dict[str, np.ndarray],
    output_dir: str,
    num_scenarios: int,
    formats: List[str],
    yield_curve_tenors: List[float],
):
    """Write one complete set of result files (annual or monthly).

    Parameters
    ----------
    results : dict
        Keys are asset_ids (for total return arrays) plus 'short_rate'
        and 'yield_curve'.
    output_dir : str
    num_scenarios : int
    formats : list of str
    yield_curve_tenors : list of float
    """
    for key, arr in results.items():

        if key == 'yield_curve':
            # shape (num_tenors, num_steps+1, num_scenarios)
            # Write one file per tenor
            for i, tenor in enumerate(yield_curve_tenors):
                tenor_arr = arr[i]  # shape (num_steps+1, num_scenarios)
                tenor_label = _format_tenor(tenor)
                base = os.path.join(output_dir, f'YIELD_CURVE_{tenor_label}')
                df = _make_dataframe(tenor_arr, num_scenarios)
                _write_dataframe(df, base, formats)
                print(f"  YIELD_CURVE_{tenor_label}: {df.shape}")

        elif key == 'short_rate':
            base = os.path.join(output_dir, 'SHORT_RATE')
            df = _make_dataframe(arr, num_scenarios)
            _write_dataframe(df, base, formats)
            print(f"  SHORT_RATE: {df.shape}")

        else:
            # Total return index for an asset
            base = os.path.join(output_dir, key)
            df = _make_dataframe(arr, num_scenarios)
            _write_dataframe(df, base, formats)
            print(f"  {key}: {df.shape}")


def _format_tenor(tenor: float) -> str:
    """Format a tenor in years to a file-name-safe string.

    Examples: 0.25 -> '0.25Y', 1.0 -> '1Y', 10.0 -> '10Y'
    """
    if tenor < 1.0:
        return f"{tenor}Y"
    elif tenor == int(tenor):
        return f"{int(tenor)}Y"
    else:
        return f"{tenor}Y"


def _print_file_summary(annual_dir: str, monthly_dir: Optional[str]):
    """Print a summary of files written and their sizes."""
    print("\nFile summary:")

    def _dir_summary(d: str, label: str):
        if not os.path.isdir(d):
            return
        total = 0
        count = 0
        for f in os.listdir(d):
            path = os.path.join(d, f)
            if os.path.isfile(path):
                sz = os.path.getsize(path)
                total += sz
                count += 1
        print(f"  {label}: {count} files, {total / 1e6:.1f} MB total")

    _dir_summary(annual_dir, "Annual")
    if monthly_dir:
        _dir_summary(monthly_dir, "Monthly")
