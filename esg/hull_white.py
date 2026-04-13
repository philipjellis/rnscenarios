"""
hull_white.py — Hull-White One-Factor Interest Rate Model
==========================================================
Implements the Hull-White one-factor (HW1F) model for risk-neutral simulation
of the short rate and the full yield curve.

Model
-----
    dr(t) = (theta(t) - a * r(t)) dt + sigma * dW(t)

where:
    r(t)     = instantaneous short rate at time t
    a        = mean reversion speed (from hw_params in config)
    sigma    = short rate volatility (from hw_params in config)
    theta(t) = time-dependent drift, calibrated to fit the initial yield curve exactly
    W(t)     = standard Brownian motion under the risk-neutral measure Q

Calibration
-----------
theta(t) is chosen so that the model reproduces the observed zero coupon
bond prices P(0,T) for all maturities T. This is achieved analytically via:

    theta(t) = df(0,t)/dt + a * f(0,t) + sigma^2/(2a) * (1 - exp(-2at))

where f(0,t) is the instantaneous forward rate at time 0 for maturity t,
computed from the input yield curve.

In practice we work with the "fitting function":
    alpha(t) = f(0,t) + sigma^2/(2a^2) * (1 - exp(-at))^2

and use the exact discrete-time transition:
    r(t+dt) = r(t)*exp(-a*dt) + (alpha(t+dt) - alpha(t)*exp(-a*dt))
              + sigma * sqrt((1 - exp(-2a*dt))/(2a)) * Z

where Z ~ N(0,1).

Analytical Bond Prices
----------------------
The price at time t of a zero coupon bond maturing at T is:

    P(t,T) = A(t,T) * exp(-B(t,T) * r(t))

where:
    B(t,T) = (1 - exp(-a*(T-t))) / a

    ln A(t,T) = ln(P(0,T)/P(0,t))
                + B(t,T) * f(0,t)
                - sigma^2/(4a) * B(t,T)^2 * (1 - exp(-2at))

These formulas allow the full yield curve to be computed at any time step
purely from r(t) and the initial calibration — no path dependence needed.

Usage
-----
    from esg.hull_white import HullWhiteModel
    hw = HullWhiteModel(a=0.05, sigma=0.012, yield_curve={0.25: 0.05, 1.0: 0.051, ...})
    # Simulate short rates: shape (num_steps, num_scenarios)
    short_rates, rand_innovations = hw.simulate(num_scenarios=10000, num_steps=840, dt=1/12, rng=rng)
    # Compute ZCB price P(t, T) for all scenarios at step t
    zcb_prices = hw.zcb_price(t=5.0, T=10.0, r=short_rates[60])   # shape (num_scenarios,)
    # Compute full yield curve at time t
    yields = hw.yield_curve(t=5.0, tenors=[1,2,5,10,20,30], r=short_rates[60])
"""

import numpy as np
from typing import Dict, List, Optional


class HullWhiteModel:
    """Hull-White one-factor model.

    Parameters
    ----------
    a : float
        Mean reversion speed (per year).
    sigma : float
        Short rate volatility (per year).
    yield_curve : dict
        Initial market yield curve: maturity (years) -> zero rate (decimal).
        Used to calibrate theta(t) / alpha(t).
    """

    def __init__(self, a: float, sigma: float, yield_curve: Dict[float, float]):
        if a <= 0:
            raise ValueError(f"Mean reversion speed a must be positive, got {a}")
        if sigma <= 0:
            raise ValueError(f"Short rate volatility sigma must be positive, got {sigma}")
        if len(yield_curve) < 2:
            raise ValueError("yield_curve must contain at least 2 points.")

        self.a = a
        self.sigma = sigma

        # Store sorted yield curve maturities and rates
        sorted_items = sorted(yield_curve.items())
        self._maturities = np.array([m for m, _ in sorted_items])
        self._zero_rates = np.array([r for _, r in sorted_items])

        # Precompute discount factors P(0,T) and initial short rate r(0)
        self._compute_initial_curve()

    # ------------------------------------------------------------------
    # Yield curve utilities
    # ------------------------------------------------------------------

    def _interp_zero_rate(self, t: float) -> float:
        """Linearly interpolate zero rate at maturity t."""
        return float(np.interp(t, self._maturities, self._zero_rates))

    def _zcb_market(self, T: float) -> float:
        """Market zero coupon bond price P(0,T) = exp(-r(0,T)*T)."""
        if T <= 0:
            return 1.0
        z = self._interp_zero_rate(T)
        return np.exp(-z * T)

    def _forward_rate(self, t: float, dt: float = 1e-5) -> float:
        """Instantaneous forward rate f(0,t) = -d/dt ln P(0,t)."""
        if t < dt:
            t = dt
        p_minus = self._zcb_market(t - dt)
        p_plus = self._zcb_market(t + dt)
        return -(np.log(p_plus) - np.log(p_minus)) / (2 * dt)

    def _compute_initial_curve(self):
        """Precompute the initial short rate r(0) = f(0,0)."""
        self.r0 = self._forward_rate(1e-4)

    # ------------------------------------------------------------------
    # Fitting function alpha(t)
    # ------------------------------------------------------------------

    def alpha(self, t: float) -> float:
        """Compute the Hull-White fitting function alpha(t).

        alpha(t) = f(0,t) + sigma^2/(2a^2) * (1 - exp(-a*t))^2

        This is the mean of r(t) under Q when r(0) = 0 (i.e. the
        deterministic component that fits the initial yield curve).
        """
        f = self._forward_rate(t)
        correction = (self.sigma ** 2) / (2 * self.a ** 2) * (1 - np.exp(-self.a * t)) ** 2
        return f + correction

    def alpha_vec(self, t_array: np.ndarray) -> np.ndarray:
        """Vectorised alpha over an array of time values."""
        return np.array([self.alpha(t) for t in t_array])

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def simulate(
        self,
        num_scenarios: int,
        num_steps: int,
        dt: float,
        rng: np.random.Generator,
        correlated_innovations: Optional[np.ndarray] = None,
    ) -> tuple:
        """Simulate short rate paths using exact discrete-time transition.

        The exact discretisation (no Euler error) is:

            r(t+dt) = r(t)*exp(-a*dt)
                      + (alpha(t+dt) - alpha(t)*exp(-a*dt))
                      + sigma * sqrt((1 - exp(-2a*dt))/(2a)) * Z

        Parameters
        ----------
        num_scenarios : int
        num_steps : int
            Total number of time steps (e.g. 840 for 70 years monthly).
        dt : float
            Time step size in years (e.g. 1/12 for monthly).
        rng : np.random.Generator
            Random number generator (for reproducibility).
        correlated_innovations : np.ndarray, optional
            Pre-generated standard normal innovations of shape (num_steps, num_scenarios).
            If provided, these are used directly (this is how the main simulation engine
            injects correlated shocks). If None, independent normals are generated.

        Returns
        -------
        short_rates : np.ndarray, shape (num_steps + 1, num_scenarios)
            Short rate at each time step (row 0 = time 0 = r0).
        innovations : np.ndarray, shape (num_steps, num_scenarios)
            The standard normal innovations used (for correlation tracking).
        """
        # Precompute deterministic components at each time step
        times = np.arange(num_steps + 1) * dt  # shape (num_steps+1,)
        alpha_vals = self.alpha_vec(times)       # shape (num_steps+1,)

        exp_adt = np.exp(-self.a * dt)
        std_step = self.sigma * np.sqrt((1 - np.exp(-2 * self.a * dt)) / (2 * self.a))

        # Short rate array: shape (num_steps+1, num_scenarios)
        short_rates = np.empty((num_steps + 1, num_scenarios))
        short_rates[0, :] = self.r0

        if correlated_innovations is not None:
            innovations = correlated_innovations  # shape (num_steps, num_scenarios)
        else:
            innovations = rng.standard_normal((num_steps, num_scenarios))

        for i in range(num_steps):
            mean = (
                short_rates[i] * exp_adt
                + alpha_vals[i + 1]
                - alpha_vals[i] * exp_adt
            )
            short_rates[i + 1] = mean + std_step * innovations[i]

        return short_rates, innovations

    # ------------------------------------------------------------------
    # Analytical zero coupon bond prices
    # ------------------------------------------------------------------

    def _B(self, tau: float) -> float:
        """B(tau) = (1 - exp(-a*tau)) / a  where tau = T - t."""
        if abs(self.a) < 1e-10:
            return tau
        return (1 - np.exp(-self.a * tau)) / self.a

    def _ln_A(self, t: float, T: float) -> float:
        """Compute ln A(t,T) for the analytical ZCB formula.

            ln A(t,T) = ln(P(0,T)/P(0,t))
                        + B(T-t) * f(0,t)
                        - sigma^2/(4a) * B(T-t)^2 * (1 - exp(-2at))
        """
        tau = T - t
        if tau <= 0:
            return 0.0

        p0T = self._zcb_market(T)
        p0t = self._zcb_market(t) if t > 1e-8 else 1.0
        f0t = self._forward_rate(t) if t > 1e-8 else self.r0
        B_tau = self._B(tau)

        ln_a = np.log(p0T / p0t) + B_tau * f0t
        ln_a -= (self.sigma ** 2 / (4 * self.a)) * B_tau ** 2 * (1 - np.exp(-2 * self.a * t))

        return ln_a

    def zcb_price(self, t: float, T: float, r: np.ndarray) -> np.ndarray:
        """Compute zero coupon bond prices P(t,T) for all scenarios.

            P(t,T) = A(t,T) * exp(-B(T-t) * r(t))

        Parameters
        ----------
        t : float
            Current time (years).
        T : float
            Bond maturity (years). Must be > t.
        r : np.ndarray, shape (num_scenarios,)
            Short rate at time t for each scenario.

        Returns
        -------
        np.ndarray, shape (num_scenarios,)
            Zero coupon bond prices.
        """
        if T <= t:
            return np.ones_like(r)

        tau = T - t
        B_tau = self._B(tau)
        ln_a = self._ln_A(t, T)
        return np.exp(ln_a - B_tau * r)

    def zero_rate(self, t: float, T: float, r: np.ndarray) -> np.ndarray:
        """Compute continuously-compounded zero rates R(t,T).

            R(t,T) = -ln(P(t,T)) / (T-t)

        Parameters
        ----------
        t, T : float
            Current time and maturity (years).
        r : np.ndarray
            Short rate at time t, shape (num_scenarios,).

        Returns
        -------
        np.ndarray, shape (num_scenarios,)
        """
        tau = T - t
        if tau <= 0:
            return r
        prices = self.zcb_price(t, T, r)
        prices = np.maximum(prices, 1e-12)  # guard against numerical zeros
        return -np.log(prices) / tau

    def yield_curve(
        self,
        t: float,
        tenors: List[float],
        r: np.ndarray,
    ) -> np.ndarray:
        """Compute the full yield curve at time t for all scenarios and tenors.

        Parameters
        ----------
        t : float
            Current time (years).
        tenors : list of float
            Maturities relative to today (not to t). E.g. [1, 2, 5, 10, 30].
        r : np.ndarray, shape (num_scenarios,)
            Short rate at time t.

        Returns
        -------
        np.ndarray, shape (len(tenors), num_scenarios)
            Zero coupon rates. Row i corresponds to tenors[i].
        """
        result = np.empty((len(tenors), len(r)))
        for i, tenor in enumerate(tenors):
            T = t + tenor  # absolute maturity
            result[i] = self.zero_rate(t, T, r)
        return result
