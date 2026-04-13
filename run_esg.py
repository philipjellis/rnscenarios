"""
run_esg.py — Risk-Neutral Economic Scenario Generator Entry Point
=================================================================
Reads config.json, runs the full ESG simulation, and writes output files.

Usage
-----
    python run_esg.py
    python run_esg.py --config my_config.json
    python run_esg.py --config config.json --fred-key YOUR_FRED_API_KEY

Arguments
---------
--config      Path to config.json (default: config.json in the current directory).
--fred-key    FRED API key for fetching US yield curves. If not provided, reads
              from the FRED_API_KEY environment variable.
              Register for a free key at: https://fred.stlouisfed.org/docs/api/api_key.html

Environment Variables
---------------------
FRED_API_KEY  : FRED API key (alternative to --fred-key argument).

Output
------
Results are written to the directory specified by output_dir in config.json
(default: ./output). Two subdirectories are created:
    output/annual/    — one file per asset, 71 rows × 10,000 columns (for 70yr run)
    output/monthly/   — one file per asset, 841 rows × 10,000 columns

Each file is named after the asset_id (e.g. US_SP500.parquet).
Yield curve files are named YIELD_CURVE_10Y.parquet etc.

Example
-------
    # US run with 70 years, 10,000 scenarios, monthly frequency:
    python run_esg.py

    # UK run (edit config.json to set "country": "UK" first):
    python run_esg.py --config config.json
"""

import argparse
import os
import sys
import traceback

from esg.config import load_config
from esg.simulation import ESGSimulator
from esg.output import write_results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Risk-Neutral Economic Scenario Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--config',
        default='config.json',
        help='Path to config.json (default: config.json)',
    )
    parser.add_argument(
        '--fred-key',
        default=None,
        help='FRED API key for US yield curve data. Falls back to FRED_API_KEY env var.',
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # --- Validate config file exists ---
    if not os.path.exists(args.config):
        print(f"ERROR: Config file not found: {args.config}")
        print("Make sure config.json exists in the current directory, or pass --config <path>.")
        sys.exit(1)

    # --- Load configuration ---
    print(f"Loading configuration from {args.config}...")
    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR loading configuration: {e}")
        sys.exit(1)

    print(f"  Country         : {cfg.country}")
    print(f"  Projection years: {cfg.projection_years}")
    print(f"  Frequency       : {cfg.frequency}")
    print(f"  Scenarios       : {cfg.num_scenarios}")
    print(f"  Random seed     : {cfg.random_seed}")
    print(f"  Output dir      : {cfg.output_dir}")
    print(f"  Output formats  : {cfg.output_formats}")
    print(f"  Assets          : {[a.asset_id for a in cfg.assets]}")

    # --- Run simulation ---
    try:
        simulator = ESGSimulator(cfg, fred_api_key=args.fred_key)
        monthly_results = simulator.run()
    except Exception as e:
        print(f"\nERROR during simulation: {e}")
        traceback.print_exc()
        sys.exit(1)

    # --- Extract annual results ---
    annual_results = simulator.get_annual_results(monthly_results)

    # --- Write output ---
    # For monthly frequency, write both monthly and annual files.
    # For annual frequency, write only annual files.
    try:
        if cfg.frequency == 'monthly':
            write_results(
                monthly_results=monthly_results,
                annual_results=annual_results,
                config=cfg,
            )
        else:
            write_results(
                monthly_results=None,
                annual_results=annual_results,
                config=cfg,
            )
    except Exception as e:
        print(f"\nERROR writing output: {e}")
        traceback.print_exc()
        sys.exit(1)

    print("\nDone.")


if __name__ == '__main__':
    main()
