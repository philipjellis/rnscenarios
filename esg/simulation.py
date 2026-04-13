"""
simulation.py — Main ESG Simulation Engine
==========================================
Orchestrates all sub-models (Hull-White, equity stochastic vol, bond portfolios)
into a single coherent risk-neutral simulation.

Architecture
------------
The simulation proceeds in these stages:

1. SETUP
   - Load configuration, market data, and parameters.
   - Calibrate Hull-White model to the current yield curve.
   - Estimate equity parameters from historical data where not overridden.

2. CORRELATION STRUCTURE
   - Apply Cholesky decomposition to the 12-factor correlation matrix.
   - At each time step, generate 12 correlated standard normal innovations
     for all scenarios simultaneously (vectorised over scenarios).
   - Factor assignments:
       Indices 0,1   : Equity asset 1 (log-vol, log-return)
       Indices 2,3   : Equity asset 2 (log-vol, log-return)
       Indices 4,5   : Equity asset 3 (log-vol, log-return)
       Indices 6,7   : Equity asset 4 (log-vol, log-return)
       Index  8      : Money market return
       Index  9      : Intermediate government bond return
       Index  10     : Long-term corporate bond return
       Index  11     : Interest rate (Hull-White short rate innovation)

3. SIMULATION LOOP
   For each time step (vectorised over all scenarios at once):
   a. Advance the Hull-White short rate using the interest rate innovation (index 11).
   b. Update each equity asset's log-vol and log-return using its factor pair.
   c. Accumulate money market at the short rate.
   d. Compute bond portfolio total returns using HW ZCB prices.
   e. Record the yield curve at each output tenor.

4. OUTPUT
   - Collect results into scenario arrays.
   - Optionally downsample monthly results to annual.
   - Hand off to output.py for file writing.

Vectorisation Strategy
----------------------
All operations are vectorised over the num_scenarios dimension using NumPy.
The time loop cannot be fully vectorised (each step depends on the previous)
but each step processes all 10,000 scenarios simultaneously via array operations.

Memory Usage (approximate, 10,000 scenarios, 70 years monthly):
   - Short rates: 840 * 10,000 * 8 bytes = 67 MB
   - Per asset total return: same = 67 MB
   - Yield curve (10 tenors): 840 * 10,000 * 10 * 8 bytes = 672 MB
   Total: ~1.5 GB for the full output. Consider reducing tenors if memory is limited.

Usage
-----
    from esg.simulation import ESGSimulator
    sim = ESGSimulator(config)
    results = sim.run()
    # results is a dict: asset_id -> np.ndarray shape (num_steps+1, num_scenarios)
    # plus 'yield_curve' -> np.ndarray shape (num_tenors, num_steps+1, num_scenarios)
"""

import time
import warnings
import numpy as np
from typing import Dict, Optional

from esg.config import Config
from esg.data import fetch_yield_curve, estimate_equity_params
from esg.hull_white import HullWhiteModel
from esg.equity import EquitySimulator
from esg.bonds import BondPortfolioSimulator


class ESGSimulator:
    """Risk-neutral Economic Scenario Generator.

    Parameters
    ----------
    config : Config
        Fully loaded configuration object from config.load_config().
    fred_api_key : str, optional
        FRED API key for US yield curve fetching.
        If None, reads from the FRED_API_KEY environment variable.
    """

    def __init__(self, config: Config, fred_api_key: Optional[str] = None):
        self.cfg = config
        self.fred_api_key = fred_api_key

        # Derived constants
        self.dt = 1 / 12 if config.frequency == 'monthly' else 1.0
        self.num_steps = config.projection_years * (12 if config.frequency == 'monthly' else 1)

        # Set random seed
        seed = config.random_seed
        self.rng = np.random.default_rng(seed)

        # Results populated by run()
        self._results: Optional[Dict] = None

    # ------------------------------------------------------------------
    # Stage 1: Prepare models
    # ------------------------------------------------------------------

    def _prepare_hull_white(self) -> HullWhiteModel:
        """Fetch yield curve and calibrate Hull-White model."""
        print(f"  Fetching {self.cfg.country} yield curve...", end=' ', flush=True)
        t0 = time.time()

        if self.cfg.calibrate_hw_from_market:
            yield_curve = fetch_yield_curve(self.cfg.country, fred_api_key=self.fred_api_key)
        else:
            raise NotImplementedError(
                "Manual yield curve input is not yet implemented. "
                "Set hull_white.calibrate_from_market=true in config.json."
            )

        print(f"done ({time.time()-t0:.1f}s). Maturities: {sorted(yield_curve.keys())}")

        hw = HullWhiteModel(
            a=self.cfg.hw_params.a,
            sigma=self.cfg.hw_params.sigma,
            yield_curve=yield_curve,
        )
        print(f"  Hull-White: a={hw.a}, sigma={hw.sigma}, r0={hw.r0:.4f}")
        return hw

    def _prepare_equity_params(self) -> Dict[str, dict]:
        """Estimate equity parameters from historical data where not overridden."""
        estimated = {}
        equity_assets = [a for a in self.cfg.assets if a.asset_type == 'equity']

        for asset in equity_assets:
            if asset.sigma_override is not None and asset.div_yield_override is not None:
                # Both overridden — no historical estimation needed
                estimated[asset.asset_id] = {
                    'sigma': asset.sigma_override,
                    'div_yield': asset.div_yield_override,
                }
                print(f"  {asset.asset_id}: using overridden params (sigma={asset.sigma_override:.3f}, q={asset.div_yield_override:.3f})")
                continue

            print(f"  {asset.asset_id}: estimating from {asset.hist_lookback_years}yr history...", end=' ', flush=True)
            t0 = time.time()
            try:
                params = estimate_equity_params(
                    asset_id=asset.asset_id,
                    tickers=asset.tickers,
                    weights=asset.weights,
                    lookback_years=asset.hist_lookback_years,
                    sigma_override=asset.sigma_override,
                    div_yield_override=asset.div_yield_override,
                )
                estimated[asset.asset_id] = params
                print(f"done ({time.time()-t0:.1f}s). sigma={params['sigma']:.3f}, q={params['div_yield']:.3f}")
            except Exception as e:
                warnings.warn(f"Failed to estimate params for {asset.asset_id}: {e}. Using vol params defaults.")
                estimated[asset.asset_id] = {}

        return estimated

    # ------------------------------------------------------------------
    # Stage 2: Correlation structure
    # ------------------------------------------------------------------

    def _compute_cholesky(self) -> np.ndarray:
        """Compute the lower Cholesky factor L of the correlation matrix.

        The correlated innovations at each step are: C = Z @ L.T
        where Z ~ N(0, I_{12}) and C ~ N(0, corr_matrix).
        """
        try:
            L = np.linalg.cholesky(self.cfg.corr_matrix)
        except np.linalg.LinAlgError:
            # Matrix is not positive definite — apply nearest-PSD correction
            warnings.warn(
                "Correlation matrix is not positive definite. "
                "Applying eigenvalue-floor correction (flooring negative eigenvalues to 1e-8)."
            )
            L = self._nearest_psd_cholesky(self.cfg.corr_matrix)
        return L

    @staticmethod
    def _nearest_psd_cholesky(matrix: np.ndarray) -> np.ndarray:
        """Floor negative eigenvalues to a small positive value and recompute Cholesky."""
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        eigenvalues = np.maximum(eigenvalues, 1e-8)
        psd_matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        # Re-normalise to ensure unit diagonal
        d = np.sqrt(np.diag(psd_matrix))
        psd_matrix = psd_matrix / np.outer(d, d)
        return np.linalg.cholesky(psd_matrix)

    def _generate_all_innovations(self, L: np.ndarray) -> np.ndarray:
        """Pre-generate all correlated innovations for the full simulation.

        Generates (num_steps, num_scenarios, 12) independent normals and
        applies the Cholesky factor to correlate them.

        Memory note: for 10,000 scenarios * 840 steps * 12 factors * 8 bytes = ~806 MB.
        If memory is tight, innovations can be generated step-by-step inside the loop.

        Returns
        -------
        np.ndarray, shape (num_steps, num_scenarios, 12)
        """
        print(f"  Generating {self.num_steps} x {self.cfg.num_scenarios} x 12 correlated innovations...",
              end=' ', flush=True)
        t0 = time.time()

        # Independent standard normals
        Z = self.rng.standard_normal((self.num_steps, self.cfg.num_scenarios, 12))

        # Apply Cholesky: for each time step, multiply by L.T
        # Broadcasting: Z @ L.T applies L.T to the last dimension
        C = Z @ L.T  # shape (num_steps, num_scenarios, 12)

        print(f"done ({time.time()-t0:.1f}s).")
        return C

    # ------------------------------------------------------------------
    # Stage 3 & 4: Run simulation and collect results
    # ------------------------------------------------------------------

    def run(self) -> Dict[str, np.ndarray]:
        """Execute the full ESG simulation.

        Returns
        -------
        dict with keys:
            Each asset_id -> np.ndarray of shape (num_steps+1, num_scenarios)
                             Total return index (starts at 1.0).
            'yield_curve'  -> np.ndarray of shape (num_tenors, num_steps+1, num_scenarios)
                             Zero coupon rates at each tenor and time step.
            'short_rate'   -> np.ndarray of shape (num_steps+1, num_scenarios)
                             Simulated Hull-White short rate.
        """
        cfg = self.cfg
        print(f"\n{'='*60}")
        print(f"ESG Simulation: {cfg.country}, {cfg.projection_years}yr, "
              f"{cfg.num_scenarios} scenarios, {cfg.frequency}")
        print(f"{'='*60}")

        # --- Stage 1: Prepare models ---
        print("\n[1/4] Preparing models and data...")
        hw_model = self._prepare_hull_white()
        estimated_equity_params = self._prepare_equity_params()

        equity_sim = EquitySimulator(
            assets=cfg.assets,
            equity_vol_params=cfg.equity_vol_params,
            estimated_params=estimated_equity_params,
        )

        bond_sim = BondPortfolioSimulator(
            assets=cfg.assets,
            hw_model=hw_model,
            credit_spreads=cfg.credit_spreads,
            country=cfg.country,
        )

        # --- Stage 2: Cholesky and innovations ---
        print("\n[2/4] Setting up correlation structure...")
        L = self._compute_cholesky()
        C = self._generate_all_innovations(L)

        # Interest rate innovations are factor index 11
        ir_innovations = C[:, :, 11]  # shape (num_steps, num_scenarios)

        # --- Stage 3: Simulate interest rates ---
        print("\n[3/4] Simulating interest rates and yield curves...")
        t0 = time.time()

        short_rates, _ = hw_model.simulate(
            num_scenarios=cfg.num_scenarios,
            num_steps=self.num_steps,
            dt=self.dt,
            rng=self.rng,
            correlated_innovations=ir_innovations,
        )

        # Compute yield curve at each time step
        times = np.arange(self.num_steps + 1) * self.dt
        num_tenors = len(cfg.yield_curve_tenors)
        yield_curves = np.empty((num_tenors, self.num_steps + 1, cfg.num_scenarios))

        for step in range(self.num_steps + 1):
            yc = hw_model.yield_curve(
                t=times[step],
                tenors=cfg.yield_curve_tenors,
                r=short_rates[step],
            )
            yield_curves[:, step, :] = yc

        print(f"  Interest rate simulation complete ({time.time()-t0:.1f}s).")

        # --- Stage 4: Simulate assets ---
        print("\n[4/4] Simulating asset total returns...")
        t0 = time.time()

        equity_results = equity_sim.simulate(
            short_rates=short_rates,
            correlated_innovations=C,
            dt=self.dt,
        )
        print(f"  Equity simulation complete ({time.time()-t0:.1f}s).")

        t0 = time.time()
        bond_results = bond_sim.simulate(
            short_rates=short_rates,
            dt=self.dt,
        )
        print(f"  Bond/money market simulation complete ({time.time()-t0:.1f}s).")

        # --- Combine results ---
        results = {}
        results.update(equity_results)
        results.update(bond_results)
        results['short_rate'] = short_rates
        results['yield_curve'] = yield_curves

        self._results = results
        print(f"\nSimulation complete. Assets simulated: {[k for k in results if k not in ('short_rate', 'yield_curve')]}")
        return results

    def get_annual_results(self, results: Optional[Dict] = None) -> Dict[str, np.ndarray]:
        """Extract annual time steps from monthly results.

        If the simulation was run at monthly frequency, returns every 12th
        time step (end of year). If already annual, returns results unchanged.

        Parameters
        ----------
        results : dict, optional
            Results from run(). Uses self._results if None.

        Returns
        -------
        dict with same keys, but time dimension reduced to (projection_years+1, num_scenarios).
        """
        if results is None:
            results = self._results
        if results is None:
            raise RuntimeError("No simulation results available. Call run() first.")

        if self.cfg.frequency == 'annual':
            return results

        # Monthly: take every 12th step (step 0, 12, 24, ..., 840 for 70 years)
        annual_indices = np.arange(0, self.num_steps + 1, 12)
        annual = {}

        for key, arr in results.items():
            if key == 'yield_curve':
                # shape (num_tenors, num_steps+1, num_scenarios)
                annual[key] = arr[:, annual_indices, :]
            else:
                # shape (num_steps+1, num_scenarios)
                annual[key] = arr[annual_indices, :]

        return annual
