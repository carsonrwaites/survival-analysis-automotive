"""
Survival analysis utilities for NHTSA F-150 automatic transmission complaints.

Constructs the full survival frame (observed events + synthetic censored
observations) and provides wrappers for KM, Cox PH, and Weibull models.

Censored population approximates the at-risk fleet absent from VOQ data.
Fleet sizes are estimated from Ford annual sales figures (Goodcarbadcar.net
compilation of Ford Motor Company Annual Reports). This is a key assumption —
see build_survival_frame() and sensitivity_bounds() for details.

Financial analogy
-----------------
Each vehicle ≡ a loan; complaint ≡ default event; censored ≡ currently
performing. Survival modeling mirrors PD-curve estimation in credit risk.
Stratified KM ≡ cohort-level PD curves by vintage; Cox PH ≡ multifactor
risk model; reserve estimation ≡ IBNR.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

try:
    from lifelines import (
        KaplanMeierFitter,
        CoxPHFitter,
        WeibullFitter,
        WeibullAFTFitter,
    )
    from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
except ImportError as exc:
    raise ImportError(
        "Install lifelines: .venv\\Scripts\\pip.exe install lifelines"
    ) from exc

_ROOT = Path(__file__).parent.parent
PROCESSED_FILE = _ROOT / "data" / "processed" / "f150_transmission.parquet"
ANALYSIS_DATE = date(2025, 1, 1)

# ---------------------------------------------------------------------------
# Fleet size estimates
# ---------------------------------------------------------------------------
# F-150 US calendar-year sales used as model-year proxy.
# Source: Goodcarbadcar.net compilation of Ford Motor Company Annual Reports.
_F150_SALES: dict[int, int] = {
    1990: 485_000,  1991: 430_000,  1992: 460_000,  1993: 505_000,
    1994: 535_000,  1995: 520_000,  1996: 500_000,  1997: 558_000,
    1998: 578_000,  1999: 668_000,  2000: 780_000,  2001: 706_000,
    2002: 681_000,  2003: 717_000,  2004: 737_000,  2005: 901_000,
    2006: 797_000,  2007: 690_000,  2008: 515_000,  2009: 413_000,
    2010: 529_000,  2011: 584_000,  2012: 645_000,  2013: 763_000,
    2014: 753_000,  2015: 780_000,  2016: 820_000,  2017: 896_000,
    2018: 909_000,  2019: 896_000,  2020: 787_000,  2021: 726_000,
    2022: 653_000,  2023: 750_000,
}


def _at_fraction(year: int) -> float:
    """Estimated AT share of F-150 sales. Manual discontinued after 2008."""
    if year <= 1994:
        return 0.85
    if year <= 2008:
        return 0.92
    return 0.99


def fleet_size(year: int, sales_scale: float = 1.0) -> int:
    """AT-adjusted F-150 fleet estimate for a given model year."""
    return round(_F150_SALES.get(year, 0) * _at_fraction(year) * sales_scale)


def sensitivity_bounds(model_years: list[int]) -> pd.DataFrame:
    """Fleet size at base / -20% / +20% for each model year."""
    return pd.DataFrame([
        {
            "model_year": yr,
            "fleet_m20": fleet_size(yr, 0.8),
            "fleet_base": fleet_size(yr, 1.0),
            "fleet_p20": fleet_size(yr, 1.2),
        }
        for yr in sorted(model_years)
    ])


# ---------------------------------------------------------------------------
# Generation and region mappings
# ---------------------------------------------------------------------------
_GENERATION_MAP: dict[int, str] = {
    **{y: "Gen 8 (1987–91)"  for y in range(1987, 1992)},
    **{y: "Gen 9 (1992–96)"  for y in range(1992, 1997)},
    **{y: "Gen 10 (1997–03)" for y in range(1997, 2004)},
    **{y: "Gen 11 (2004–08)" for y in range(2004, 2009)},
    **{y: "Gen 12 (2009–14)" for y in range(2009, 2015)},
    **{y: "Gen 13 (2015–20)" for y in range(2015, 2021)},
    **{y: "Gen 14 (2021+)"   for y in range(2021, 2030)},
}

_CENSUS_REGIONS: dict[str, str] = {
    **{s: "Northeast" for s in ["CT", "MA", "ME", "NH", "NJ", "NY", "PA", "RI", "VT"]},
    **{s: "Midwest"   for s in ["IA", "IL", "IN", "KS", "MI", "MN", "MO", "ND", "NE", "OH", "SD", "WI"]},
    **{s: "South"     for s in ["AL", "AR", "DC", "DE", "FL", "GA", "KY", "LA", "MD", "MS", "NC", "OK", "SC", "TN", "TX", "VA", "WV"]},
    **{s: "West"      for s in ["AK", "AZ", "CA", "CO", "HI", "ID", "MT", "NM", "NV", "OR", "UT", "WA", "WY"]},
}

GENERATION_ORDER = [
    "Gen 8 (1987–91)", "Gen 9 (1992–96)", "Gen 10 (1997–03)",
    "Gen 11 (2004–08)", "Gen 12 (2009–14)", "Gen 13 (2015–20)", "Gen 14 (2021+)",
]


def add_generation(df: pd.DataFrame) -> pd.DataFrame:
    """Add `generation` column mapping model_year to F-150 platform generation."""
    df = df.copy()
    df["generation"] = df["model_year"].map(_GENERATION_MAP).fillna("Unknown")
    return df


def add_census_region(df: pd.DataFrame) -> pd.DataFrame:
    """Add `region` column (Census Bureau: Northeast/Midwest/South/West)."""
    df = df.copy()
    df["region"] = df["state"].map(_CENSUS_REGIONS).fillna("Unknown")
    return df


# ---------------------------------------------------------------------------
# Survival frame construction
# ---------------------------------------------------------------------------
def build_survival_frame(
    df: pl.DataFrame,
    analysis_date: date = ANALYSIS_DATE,
    sales_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Build the complete survival analysis frame.

    Each complaint row becomes an event row (event=1, weight=1). For each
    model year a single synthetic censored row is added with:
        weight  = fleet_size(year, sales_scale) - observed_complaints(year)
        t       = months from Jan 1 of model year to analysis_date
        event   = 0

    Using one weighted censored row per model year (rather than expanding
    to individual rows) keeps the frame manageable while preserving correct
    denominators for lifelines' weighted KM and Cox estimators.

    Limitation: all non-complainers within a model year share one censoring
    time. In reality, attrition (resale, scrappage) varies. This biases
    censoring time upward for older cohorts — acknowledged as an assumption.

    Parameters
    ----------
    df            : polars DataFrame from clean.load_clean()
    analysis_date : right-censoring date (default Jan 1, 2025)
    sales_scale   : fleet multiplier for sensitivity analysis (e.g., 0.8 or 1.2)

    Returns
    -------
    pandas DataFrame with columns:
      cmplid, t, event, weight, is_censored,
      model_year, generation, region,
      miles, drive_train, num_cyls, orig_owner_yn, crash, fire
    """
    events = (
        df.to_pandas()
        .pipe(add_generation)
        .pipe(add_census_region)
    )
    keep_cols = [
        "cmplid", "t", "event", "model_year", "generation", "region",
        "miles", "drive_train", "num_cyls", "orig_owner_yn", "crash", "fire",
    ]
    events = events[[c for c in keep_cols if c in events.columns]].copy()
    events["weight"] = 1.0
    events["is_censored"] = False

    obs_by_year: dict[int, int] = (
        df.group_by("model_year")
        .agg(pl.len().alias("n"))
        .to_pandas()
        .set_index("model_year")["n"]
        .to_dict()
    )
    years_in_data = set(obs_by_year.keys())

    a_year, a_month = analysis_date.year, analysis_date.month
    censored_rows = []
    for year in sorted(_F150_SALES):
        if year not in years_in_data:
            continue
        n_fleet = fleet_size(year, sales_scale)
        n_censored = max(0, n_fleet - obs_by_year.get(year, 0))
        if n_censored == 0:
            continue
        t_censor = (a_year - year) * 12 + (a_month - 1)
        if t_censor <= 0:
            continue
        censored_rows.append({
            "cmplid": None,
            "t": float(t_censor),
            "event": 0,
            "model_year": year,
            "generation": _GENERATION_MAP.get(year, "Unknown"),
            "region": None,
            "miles": None,
            "drive_train": None,
            "num_cyls": None,
            "orig_owner_yn": None,
            "crash": None,
            "fire": None,
            "weight": float(n_censored),
            "is_censored": True,
        })

    if censored_rows:
        frame = pd.concat([events, pd.DataFrame(censored_rows)], ignore_index=True)
    else:
        frame = events.copy()

    return frame.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def covariate_null_rates(frame: pd.DataFrame, covariates: list[str]) -> pd.DataFrame:
    """Null rates within the events-only subset (censored rows excluded)."""
    events = frame[~frame["is_censored"]]
    rows = []
    for col in covariates:
        if col not in events.columns:
            continue
        n_null = int(events[col].isna().sum())
        rows.append({
            "covariate": col,
            "n_events": len(events),
            "n_null": n_null,
            "null_pct": round(n_null / len(events), 4),
            "n_usable": len(events) - n_null,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Kaplan-Meier
# ---------------------------------------------------------------------------
def fit_km(
    frame: pd.DataFrame,
    strata_col: str | None = None,
    *,
    label_prefix: str = "",
) -> dict[str, KaplanMeierFitter]:
    """
    Fit fleet-weighted Kaplan-Meier estimator(s).

    Returns dict mapping stratum label → fitted KaplanMeierFitter.
    If strata_col is None, returns {"Overall": fitter}.
    """
    fitters: dict[str, KaplanMeierFitter] = {}

    if strata_col is None:
        kmf = KaplanMeierFitter(label=label_prefix or "Overall")
        kmf.fit(
            durations=frame["t"],
            event_observed=frame["event"],
            weights=frame["weight"],
        )
        fitters["Overall"] = kmf
    else:
        for label, grp in frame.groupby(strata_col, sort=False):
            label_str = f"{label_prefix}{label}"
            kmf = KaplanMeierFitter(label=label_str)
            kmf.fit(
                durations=grp["t"],
                event_observed=grp["event"],
                weights=grp["weight"],
            )
            fitters[str(label)] = kmf

    return fitters


# ---------------------------------------------------------------------------
# Cox Proportional Hazards
# ---------------------------------------------------------------------------
def _encode_covariates(
    df: pd.DataFrame, covariates: list[str], drop_first: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode categorical covariates; return encoded df and covariate list."""
    cats = [c for c in covariates if c in df.columns and df[c].dtype == object]
    if cats:
        df = pd.get_dummies(df, columns=cats, drop_first=drop_first, dtype=float)
        dummy_cols = [
            c for c in df.columns
            if any(c.startswith(f"{cat}_") for cat in cats)
        ]
        encoded = [c for c in covariates if c not in cats] + dummy_cols
    else:
        encoded = list(covariates)
    return df, encoded


def fit_cox(
    frame: pd.DataFrame,
    covariates: list[str],
    *,
    penalizer: float = 0.1,
    strata_cols: list[str] | None = None,
) -> CoxPHFitter:
    """
    Fit Cox PH model on events-only subset.

    Rows with any null in `covariates` are dropped; n_used is printed.
    Categorical string columns are one-hot encoded (first level dropped).

    Parameters
    ----------
    frame       : output of build_survival_frame()
    covariates  : covariate column names (pre-encoding)
    penalizer   : L2 regularization strength (default 0.1)
    strata_cols : columns to stratify on (separate baseline hazard per stratum)

    Returns
    -------
    Fitted CoxPHFitter
    """
    events = frame[~frame["is_censored"]].copy()
    before = len(events)
    events = events.dropna(subset=covariates)
    after = len(events)
    if after < before:
        print(f"  Cox: dropped {before - after} rows with null covariates "
              f"({after}/{before} = {after/before:.1%} retained)")

    events, encoded_covs = _encode_covariates(events, covariates)

    fit_cols = ["t", "event"] + encoded_covs
    if strata_cols:
        for sc in strata_cols:
            if sc in events.columns and sc not in fit_cols:
                fit_cols.append(sc)

    fit_df = events[fit_cols].copy()

    cph = CoxPHFitter(penalizer=penalizer)
    kwargs: dict = {}
    if strata_cols:
        kwargs["strata"] = [sc for sc in strata_cols if sc in fit_df.columns]

    cph.fit(fit_df, duration_col="t", event_col="event", **kwargs)
    return cph


def test_ph_assumption(
    cph: CoxPHFitter,
    frame: pd.DataFrame,
    covariates: list[str],
) -> pd.DataFrame:
    """
    Schoenfeld residuals test of the proportional hazards assumption.

    H0: PH holds for each covariate. Low p-value → violation.
    Returns summary DataFrame from lifelines proportional_hazard_test.
    """
    events = frame[~frame["is_censored"]].copy()
    events = events.dropna(subset=covariates)
    events, encoded_covs = _encode_covariates(events, covariates)
    fit_df = events[["t", "event"] + encoded_covs].copy()

    result = proportional_hazard_test(cph, fit_df, time_transform="rank")
    return result.summary


# ---------------------------------------------------------------------------
# Weibull
# ---------------------------------------------------------------------------
def fit_weibull_simple(frame: pd.DataFrame) -> WeibullFitter:
    """
    Fit parametric Weibull on events only (no covariates).

    Describes the timing distribution of complaints among vehicles that
    complain — not the probability of complaining.

    Interpretation of shape parameter (rho_):
      β < 1 → infant mortality (failures concentrated early in vehicle life)
      β ≈ 1 → random failures (constant hazard; exponential special case)
      β > 1 → wear-out (hazard increases with age; most common for AT issues)
    """
    events = frame[~frame["is_censored"]].copy()
    # WeibullFitter requires t > 0; add 0.5-month floor for t=0 records
    # (t=0 means FAILDATE == Jan 1 of model year — likely a default date entry)
    t = events["t"].clip(lower=0.5)
    wbf = WeibullFitter()
    wbf.fit(t, event_observed=events["event"])
    return wbf


def fit_weibull_aft(
    frame: pd.DataFrame,
    covariates: list[str],
) -> WeibullAFTFitter:
    """Fit Weibull AFT model with covariates on events-only subset."""
    events = frame[~frame["is_censored"]].copy()
    events = events.dropna(subset=covariates)
    events["t"] = events["t"].clip(lower=0.5)
    events, encoded_covs = _encode_covariates(events, covariates)
    fit_df = events[["t", "event"] + encoded_covs].copy()

    waf = WeibullAFTFitter()
    waf.fit(fit_df, duration_col="t", event_col="event")
    return waf
