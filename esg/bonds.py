"""
bonds.py — Duration-Based Bond Portfolio Total Returns
=======================================================
Computes total return indices for government and corporate bond portfolios
directly from the simulated Hull-White yield curve.

This approach is internally consistent with the interest rate model:
the same zero coupon bond prices that define the yield curve are used
to mark the portfolios to market at every time step.

Bond Portfolio Model
--------------------
Each portfolio is modelled as a CONSTANT-DURATION rolling portfolio:
- At each time step, the portfolio holds a bond with a fixed target maturity
  (e.g. 6 years for the Intermediate Government portfolio).
- The bond is repriced each period using the Hull-White analytical zero coupon
  bond price formula.
- After one time step dt, the portfolio has earned:
    - Coupon income: coupon_rate * dt
    - Price return: P(t+dt, T - dt) / P(t, T) - 1
  where T is the current target maturity and T - dt is next period's maturity
  (the bond has aged by dt).

Total Return Index
------------------
    TR(t+dt) = TR(t) * [P(t+dt, T-dt) / P(t, T) + coupon_rate * dt]

where the coupon rate = the par yield at the target maturity at time t
(i.e. the portfolio coupon resets to the current yield each roll period,
approximating a rolling portfolio of newly-issued bonds).

For simplicity we use the zero coupon rate as the coupon rate, which is
accurate for a zero coupon bond. For a coupon-bearing bond the full duration
adjustment would require computing the full cash flow schedule; for a
constant-duration portfolio the zero rate approximation is standard practice
in ESG modelling.

Corporate Bond Spread
---------------------
For the long-term corporate bond portfolio, a constant credit spread (from
credit_spreads.json) is added to the government coupon rate:
    coupon_rate = zero_rate(T) + spread

This raises the coupon received but does not affect the ZCB price used for
marking to market (the spread is treated as deterministic additional income,
not as a separate stochastic process).

Money Market
------------
The money market asset simply accumulates at the instantaneous short rate:
    MM(t+dt) = MM(t) * exp(r(t) * dt)

This represents a rolling overnight deposit earning the risk-free rate.

Usage (via simulation.py — not typically called directly)
---------------------------------------------------------
    from esg.bonds import BondPortfolioSimulator
    bond_sim = BondPortfolioSimulator(assets, hw_model, credit_spreads, country)
    bond_returns = bond_sim.simulate(short_rates, dt)
"""

import numpy as np
from typing import Dict, List, Optional
from esg.config import AssetConfig
from esg.hull_white import HullWhiteModel


class BondPortfolioSimulator:
    """Simulates total return indices for bond and money market assets.

    Parameters
    ----------
    assets : list of AssetConfig
        All asset configs. Only govt_bond, corp_bond, and money_market types
        are processed; equity assets are ignored.
    hw_model : HullWhiteModel
        Calibrated Hull-White model used to price zero coupon bonds.
    credit_spreads : dict
        Credit spreads JSON loaded by config.py.
    country : str
        'US' or 'UK'. Used to look up credit spread tier.
    """

    def __init__(
        self,
        assets: List[AssetConfig],
        hw_model: HullWhiteModel,
        credit_spreads: dict,
        country: str,
    ):
        self.bond_assets = [a for a in assets if a.asset_type in ('govt_bond', 'corp_bond', 'money_market')]
        self.hw = hw_model
        self.credit_spreads = credit_spreads
        self.country = country.lower()

    def _get_credit_spread(self, asset: AssetConfig) -> float:
        """Look up the credit spread (decimal) for a corporate bond asset.

        Returns 0.0 for government bonds and money market.
        """
        if asset.asset_type != 'corp_bond':
            return 0.0

        country_spreads = self.credit_spreads.get(self.country, {})
        lt_corp = country_spreads.get('long_term_corporate', {})
        spreads_bps = lt_corp.get('spreads_bps', {})
        quality = asset.credit_quality or lt_corp.get('default_quality', 'NAIC_2')

        bps = spreads_bps.get(quality, 130)  # default to NAIC_2 if not found
        return bps / 10000.0  # convert basis points to decimal

    def simulate(
        self,
        short_rates: np.ndarray,
        dt: float,
    ) -> Dict[str, np.ndarray]:
        """Simulate total return indices for bond and money market assets.

        Parameters
        ----------
        short_rates : np.ndarray, shape (num_steps+1, num_scenarios)
            Simulated Hull-White short rates.
        dt : float
            Time step in years (e.g. 1/12 for monthly).

        Returns
        -------
        dict
            Mapping of asset_id -> np.ndarray of shape (num_steps+1, num_scenarios).
            Total return index starting at 1.0.
        """
        num_steps = short_rates.shape[0] - 1
        num_scenarios = short_rates.shape[1]

        results = {}

        for asset in self.bond_assets:
            tr = np.ones((num_steps + 1, num_scenarios))

            if asset.asset_type == 'money_market':
                results[asset.asset_id] = self._simulate_money_market(short_rates, dt)

            elif asset.asset_type in ('govt_bond', 'corp_bond'):
                target_dur = asset.target_duration
                if target_dur is None:
                    raise ValueError(
                        f"Asset '{asset.asset_id}' has asset_type '{asset.asset_type}' "
                        "but no target_duration set. Add target_duration to the assets CSV."
                    )
                spread = self._get_credit_spread(asset)
                results[asset.asset_id] = self._simulate_bond_portfolio(
                    short_rates, dt, target_dur, spread
                )

        return results

    def _simulate_money_market(
        self,
        short_rates: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Accumulate money market at the short rate each period.

        MM(t+dt) = MM(t) * exp(r(t) * dt)

        Parameters
        ----------
        short_rates : np.ndarray, shape (num_steps+1, num_scenarios)
        dt : float

        Returns
        -------
        np.ndarray, shape (num_steps+1, num_scenarios)
        """
        num_steps = short_rates.shape[0] - 1
        num_scenarios = short_rates.shape[1]
        tr = np.ones((num_steps + 1, num_scenarios))

        for i in range(num_steps):
            # Short rate at time t (beginning of period) determines return
            r_t = short_rates[i]
            # Floor short rate to zero to avoid negative money market returns
            r_t_floored = np.maximum(r_t, 0.0)
            tr[i + 1] = tr[i] * np.exp(r_t_floored * dt)

        return tr

    def _simulate_bond_portfolio(
        self,
        short_rates: np.ndarray,
        dt: float,
        target_maturity: float,
        spread: float,
    ) -> np.ndarray:
        """Simulate a constant-duration rolling bond portfolio.

        At each time step t_i:
            1. Current bond price: P(t_i, t_i + target_maturity)
               using HW analytical formula evaluated at r(t_i).
            2. Next period price:  P(t_i+1, t_i+1 + target_maturity)
               (the portfolio rolls to maintain constant target maturity).
            3. Coupon accrued over dt:
               coupon_rate = zero_rate(t_i, t_i + target_maturity) + spread
               coupon_accrued = coupon_rate * dt
            4. Period total return:
               TR_factor = P(t_i+1, t_i+1 + target_maturity) / P(t_i, t_i + target_maturity)
                           + coupon_accrued

        Note: Using next-period prices at next-period time and next-period rate
        (rather than aging the current bond) is equivalent to monthly rolling,
        which is the standard assumption for a constant-duration index.

        Parameters
        ----------
        short_rates : np.ndarray, shape (num_steps+1, num_scenarios)
        dt : float
        target_maturity : float
            Target portfolio maturity (years) e.g. 6.0 for intermediate govt.
        spread : float
            Credit spread over government rate (decimal). 0.0 for govt bonds.

        Returns
        -------
        np.ndarray, shape (num_steps+1, num_scenarios)
        """
        num_steps = short_rates.shape[0] - 1
        num_scenarios = short_rates.shape[1]
        tr = np.ones((num_steps + 1, num_scenarios))

        times = np.arange(num_steps + 1) * dt

        for i in range(num_steps):
            t_curr = times[i]
            t_next = times[i + 1]
            r_curr = short_rates[i]    # shape (num_scenarios,)
            r_next = short_rates[i + 1]

            # ZCB prices at current and next time steps
            # Both use the same target_maturity (rolling portfolio assumption)
            T_curr = t_curr + target_maturity
            T_next = t_next + target_maturity

            p_curr = self.hw.zcb_price(t_curr, T_curr, r_curr)  # shape (num_scenarios,)
            p_next = self.hw.zcb_price(t_next, T_next, r_next)

            # Protect against degenerate prices
            p_curr = np.maximum(p_curr, 1e-10)

            # Price return
            price_return = p_next / p_curr

            # Coupon income = (zero rate + spread) * dt
            # Zero rate R(t, T) = -ln(P(t,T)) / (T-t)
            zero_rate_t = -np.log(p_curr) / target_maturity  # shape (num_scenarios,)
            coupon_rate = zero_rate_t + spread
            coupon_income = coupon_rate * dt

            # Total return for this period
            period_tr = price_return + coupon_income

            tr[i + 1] = tr[i] * period_tr

        return tr
