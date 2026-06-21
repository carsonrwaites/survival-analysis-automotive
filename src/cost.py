"""
Monte Carlo warranty cost projection for NHTSA F-150 AT complaints.

Mirrors IBNR reserve estimation in actuarial / credit risk work:
  - observed_complaints       ≡  reported claims
  - Weibull development factor ≡  loss development factor (LDF)
  - expected_future_claims    ≡  IBNR (incurred but not reported)
  - dollar reserve            ≡  expected_future_claims × cost_per_claim

Two warranty products are modeled:
  Standard  — 5-year / 60-month powertrain warranty (Ford base coverage)
  Extended  — 10-year / 120-month extended service contract

Portfolio scope is defined by vehicles still within their warranty window as of
the analysis date. Monte Carlo propagates uncertainty in Weibull shape/scale
and repair cost simultaneously.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.survival import fleet_size, _F150_SALES, ANALYSIS_DATE

_ROOT = Path(__file__).parent.parent

# ---------------------------------------------------------------------------
# Product definitions
# ---------------------------------------------------------------------------
WARRANTY_STANDARD_MONTHS: int = 60   # 5-year powertrain
WARRANTY_EXTENDED_MONTHS: int = 120  # 10-year extended service contract

# ---------------------------------------------------------------------------
# Repair cost assumption
# ---------------------------------------------------------------------------
# AT rebuild / replacement: published consumer data ($1,500–$4,000).
# Lognormal is standard for right-skewed repair cost distributions.
COST_MEAN: float = 2_500.0   # mean cost per claim (USD)
COST_CV:   float = 0.40      # coefficient of variation

# ---------------------------------------------------------------------------
# Weibull helpers
# ---------------------------------------------------------------------------

def weibull_cdf(t: np.ndarray | float, beta: float, eta: float) -> np.ndarray | float:
    """Weibull CDF: F(t) = 1 − exp(−(t/η)^β). Array-safe."""
    return 1.0 - np.exp(-((np.asarray(t, dtype=float) / eta) ** beta))


def weibull_sf(t: np.ndarray | float, beta: float, eta: float) -> np.ndarray | float:
    """Weibull survival: S(t) = exp(−(t/η)^β). Array-safe."""
    return np.exp(-((np.asarray(t, dtype=float) / eta) ** beta))


def _lognormal_params(mean: float, cv: float) -> tuple[float, float]:
    """Convert arithmetic mean + CV to lognormal (μ, σ) parameters."""
    sigma2 = np.log(1.0 + cv ** 2)
    mu = np.log(mean) - 0.5 * sigma2
    return mu, np.sqrt(sigma2)


# ---------------------------------------------------------------------------
# Cohort table
# ---------------------------------------------------------------------------

def build_warranty_cohorts(
    df: pl.DataFrame,
    analysis_date: date = ANALYSIS_DATE,
    warranty_months: int = WARRANTY_STANDARD_MONTHS,
    beta: float = 1.084,
    eta: float = 52.1,
    sales_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Build a per-cohort reserve table for vehicles still within their warranty
    window as of analysis_date.

    For each in-warranty model year:
      t_current     = months from Jan 1 of model year to analysis_date
      t_end         = warranty_months (same for all cohorts within a product)
      dev_factor    = [F(t_end) - F(t_current)] / F(t_current)
                      — fraction of additional claims still to emerge relative
                        to claims filed to date (≡ loss development factor)
      expected_future_claims = n_observed × dev_factor

    Parameters
    ----------
    df              : polars DataFrame from clean.load_clean()
    analysis_date   : right-censoring / reserve valuation date
    warranty_months : 60 (standard) or 120 (extended)
    beta, eta       : Weibull shape and scale (months)
    sales_scale     : fleet multiplier for sensitivity analysis

    Returns
    -------
    pd.DataFrame with one row per in-warranty model year, columns:
      model_year, t_current, remaining_months, n_fleet, n_observed,
      f_current, f_end, dev_factor, expected_future_claims
    """
    obs_by_year: dict[int, int] = (
        df.group_by("model_year")
        .agg(pl.len().alias("n"))
        .to_pandas()
        .set_index("model_year")["n"]
        .to_dict()
    )

    a_year, a_month = analysis_date.year, analysis_date.month
    rows = []

    for year in sorted(_F150_SALES):
        t_current = (a_year - year) * 12 + (a_month - 1)
        if t_current <= 0 or t_current >= warranty_months:
            continue  # not yet on sale, or warranty already expired

        remaining = warranty_months - t_current
        n_fleet   = fleet_size(year, sales_scale)
        n_obs     = obs_by_year.get(year, 0)

        f_current = float(weibull_cdf(t_current, beta, eta))
        f_end     = float(weibull_cdf(warranty_months, beta, eta))

        if f_current <= 0:
            continue

        dev_factor              = (f_end - f_current) / f_current
        expected_future_claims  = n_obs * dev_factor

        rows.append({
            "model_year":               year,
            "t_current":                t_current,
            "remaining_months":         remaining,
            "n_fleet":                  n_fleet,
            "n_observed":               n_obs,
            "f_current":                round(f_current, 6),
            "f_end":                    round(f_end, 6),
            "dev_factor":               round(dev_factor, 4),
            "expected_future_claims":   round(expected_future_claims, 3),
        })

    return pd.DataFrame(rows).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Monte Carlo simulation
# ---------------------------------------------------------------------------

def monte_carlo_reserve(
    df: pl.DataFrame,
    analysis_date: date = ANALYSIS_DATE,
    warranty_months: int = WARRANTY_STANDARD_MONTHS,
    n_sim: int = 10_000,
    beta_mean: float = 1.084,
    beta_se: float = 0.035,
    eta_mean: float = 52.1,
    eta_se: float = 2.006,
    cost_mean: float = COST_MEAN,
    cost_cv: float = COST_CV,
    sales_scale: float = 1.0,
    seed: int = 42,
) -> dict:
    """
    Monte Carlo warranty reserve simulation.

    Per simulation draw:
      β            ~ N(beta_mean, beta_se)   clipped to (0.5, 3.0)
      η            ~ N(eta_mean,  eta_se)    clipped to (10, 200)
      cost_per_claim ~ Lognormal(mean=cost_mean, CV=cost_cv)

    For each draw, expected_future_claims is re-computed from the cohort
    development factors (Weibull-dependent), then multiplied by
    cost_per_claim to yield a simulated total reserve.

    Parameters
    ----------
    df              : polars DataFrame from clean.load_clean()
    analysis_date   : valuation date
    warranty_months : 60 (standard) or 120 (extended)
    n_sim           : number of Monte Carlo draws (default 10,000)
    beta_mean/se    : Weibull shape parameter and its standard error
    eta_mean/se     : Weibull scale parameter (months) and its standard error
    cost_mean       : mean repair cost per claim (USD)
    cost_cv         : coefficient of variation for repair cost
    sales_scale     : fleet multiplier for sensitivity analysis
    seed            : random seed for reproducibility

    Returns
    -------
    dict with keys:
      "simulations"    : np.ndarray (n_sim,) — total simulated reserve per draw
      "p50"            : float
      "p75"            : float
      "p90"            : float
      "p95"            : float
      "mean"           : float
      "cohort_summary" : pd.DataFrame — point-estimate cohort table at mean params
    """
    rng = np.random.default_rng(seed)

    # Observed complaints per in-warranty cohort (fixed across simulations)
    obs_by_year: dict[int, int] = (
        df.group_by("model_year")
        .agg(pl.len().alias("n"))
        .to_pandas()
        .set_index("model_year")["n"]
        .to_dict()
    )

    a_year, a_month = analysis_date.year, analysis_date.month
    cohorts: list[dict] = []
    for year in sorted(_F150_SALES):
        t_current = (a_year - year) * 12 + (a_month - 1)
        if t_current <= 0 or t_current >= warranty_months:
            continue
        cohorts.append({
            "year":      year,
            "t_current": t_current,
            "n_obs":     obs_by_year.get(year, 0),
        })

    if not cohorts:
        raise ValueError(
            f"No in-warranty cohorts found for warranty_months={warranty_months} "
            f"as of {analysis_date}. Check analysis_date and warranty_months."
        )

    t_currents = np.array([c["t_current"] for c in cohorts], dtype=float)
    n_obs      = np.array([c["n_obs"]     for c in cohorts], dtype=float)
    t_end      = float(warranty_months)

    # Draw Weibull params (clip to physically plausible range)
    betas = rng.normal(beta_mean, beta_se, size=n_sim).clip(0.5, 3.0)
    etas  = rng.normal(eta_mean,  eta_se,  size=n_sim).clip(10.0, 200.0)

    # Draw cost per claim (lognormal)
    mu_ln, sigma_ln = _lognormal_params(cost_mean, cost_cv)
    costs = rng.lognormal(mu_ln, sigma_ln, size=n_sim)

    # Vectorised simulation: shape (n_sim, n_cohorts)
    # t_currents broadcast: (1, n_cohorts); betas/etas: (n_sim, 1)
    tc   = t_currents[np.newaxis, :]          # (1, C)
    b    = betas[:, np.newaxis]               # (S, 1)
    e    = etas[:, np.newaxis]                # (S, 1)

    f_current = 1.0 - np.exp(-((tc / e) ** b))                  # (S, C)
    f_end_arr = 1.0 - np.exp(-((t_end / e) ** b))               # (S, 1) broadcasts

    # Guard against f_current == 0 (shouldn't occur after clip, but be safe)
    dev_factors = np.where(
        f_current > 0,
        (f_end_arr - f_current) / f_current,
        0.0,
    )

    # expected_future_claims per cohort per sim: (S, C)
    exp_claims = n_obs[np.newaxis, :] * dev_factors              # (S, C)

    # Total claims per simulation, then multiply by per-sim cost
    total_claims = exp_claims.sum(axis=1)                        # (S,)
    total_reserve = total_claims * costs                         # (S,)

    # Point-estimate cohort summary at mean params
    cohort_summary = build_warranty_cohorts(
        df,
        analysis_date=analysis_date,
        warranty_months=warranty_months,
        beta=beta_mean,
        eta=eta_mean,
        sales_scale=sales_scale,
    )

    return {
        "simulations":    total_reserve,
        "mean":           float(np.mean(total_reserve)),
        "p50":            float(np.percentile(total_reserve, 50)),
        "p75":            float(np.percentile(total_reserve, 75)),
        "p90":            float(np.percentile(total_reserve, 90)),
        "p95":            float(np.percentile(total_reserve, 95)),
        "cohort_summary": cohort_summary,
    }


# ---------------------------------------------------------------------------
# Sensitivity wrapper
# ---------------------------------------------------------------------------

def cost_sensitivity(
    cohorts: pd.DataFrame,
    cost_means: tuple[float, ...] = (1_500.0, 2_500.0, 4_000.0),
    cost_cv: float = COST_CV,
) -> pd.DataFrame:
    """
    Dollar reserve at point-estimate Weibull params across a range of
    cost-per-claim assumptions.

    The development factor (IBNR) approach anchors claim *counts* to observed
    complaints — fleet size cancels out. Cost per claim is therefore the
    primary monetary sensitivity. This function shows expected dollar reserve
    per cohort at each cost scenario.

    Parameters
    ----------
    cohorts    : output of build_warranty_cohorts() at base params
    cost_means : iterable of mean cost per claim values (USD)
    cost_cv    : coefficient of variation (kept constant across scenarios)

    Returns
    -------
    pd.DataFrame indexed by model_year, columns = cost scenario labels,
    values = expected dollar reserve (expected_future_claims × cost_mean)
    """
    result = cohorts.set_index("model_year")[["expected_future_claims"]].copy()
    for cm in cost_means:
        result[f"${cm:,.0f}/claim"] = result["expected_future_claims"] * cm
    return result.drop(columns=["expected_future_claims"])
