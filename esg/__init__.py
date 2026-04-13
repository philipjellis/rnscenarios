"""
Risk-Neutral Economic Scenario Generator (ESG)
===============================================
Generates risk-neutral economic scenarios for actuarial and ALM applications.

Modules
-------
config      : Load and validate config.json and all parameter files.
data        : Fetch live market data (yield curves via FRED/BoE, equity history via yfinance).
hull_white  : Hull-White one-factor interest rate model — calibration and simulation.
equity      : Stochastic volatility equity model (AAA framework) — simulation.
bonds       : Duration-based government and corporate bond portfolio total returns.
simulation  : Main simulation engine — orchestrates all models with correlated Brownian motions.
output      : Write scenario output to Parquet and/or CSV files.
"""
