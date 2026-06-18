"""
Cleaning and filtering for NHTSA F-150 automatic transmission complaints.

Produces a DataFrame with one row per observed complaint, ready for survival
analysis. Censored observations (non-complaining vehicles) are constructed
separately in survival.py.

Survival time `t` is months_since_manufacture (derived from FAILDATE and
YEARTXT). MILES is retained as a covariate where reported but is not required
— 54% of raw records have no odometer reading. Using calendar time rather
than mileage recovers those records at the cost of some analytical precision;
this trade-off is documented in the EDA notebook.
"""
from pathlib import Path

import pandas as pd
import polars as pl

_ROOT = Path(__file__).parent.parent
RAW_FILE = _ROOT / "FLAT_CMPL.txt"
PROCESSED_FILE = _ROOT / "data" / "processed" / "f150_transmission.parquet"

_COMPDESC_PREFIX = "POWER TRAIN:AUTOMATIC TRANSMISSION"
_MILES_MAX = 500_000
_YEAR_MIN = 1990  # pre-1990 has <10 records/year, insufficient for stratified analysis
_YEAR_MAX = 2024


def _col_names() -> list[str]:
    return list(pd.read_csv(_ROOT / "column_names.csv", header=None)[0])


def _load_raw(data_path: Path) -> pl.DataFrame:
    return (
        pl.scan_csv(
            data_path,
            separator="\t",
            has_header=False,
            new_columns=_col_names(),
            quote_char=None,        # CDESCR contains bare double-quotes
            infer_schema_length=10_000,
        )
        .filter(pl.col("MAKETXT") == "FORD")
        .filter(pl.col("MODELTXT").is_in(["F-150", "F150"]))
        .filter(pl.col("COMPDESC").str.starts_with(_COMPDESC_PREFIX))
        .collect(engine="streaming")
    )


def _filter_years(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(
        (pl.col("YEARTXT") >= _YEAR_MIN) & (pl.col("YEARTXT") <= _YEAR_MAX)
    )


def _nullify_implausible_miles(df: pl.DataFrame) -> pl.DataFrame:
    """Null out (don't drop) implausible odometer values so records are retained."""
    return df.with_columns(
        pl.when(
            pl.col("MILES").is_not_null()
            & (pl.col("MILES") > 0)
            & (pl.col("MILES") <= _MILES_MAX)
        )
        .then(pl.col("MILES"))
        .otherwise(None)
        .alias("MILES")
    )


def _parse_yyyymmdd(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.String).str.to_date("%Y%m%d", strict=False)


def _add_derived_fields(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df
        .with_columns([
            _parse_yyyymmdd("FAILDATE").alias("fail_date"),
            _parse_yyyymmdd("DATEA").alias("complaint_date"),
            _parse_yyyymmdd("MANUF_DT").alias("manuf_dt"),
        ])
        .filter(pl.col("fail_date").is_not_null())
        .with_columns([
            # Months from Jan 1 of model year to incident date.
            # Treating Jan 1 of YEARTXT as manufacture proxy — a known
            # approximation since F-150 model years typically go on sale
            # ~6 months before the calendar year.
            (
                (pl.col("fail_date").dt.year() - pl.col("YEARTXT")) * 12
                + (pl.col("fail_date").dt.month() - 1)
            ).alias("t"),
            pl.lit(1).cast(pl.Int8).alias("event"),  # 1 = observed failure; censored rows added in survival.py
        ])
        # Negative t means complaint predates Jan 1 of model year — data entry error.
        .filter(pl.col("t") >= 0)
        .rename({
            "CMPLID": "cmplid",
            "VIN": "vin",
            "MILES": "miles",
            "YEARTXT": "model_year",
            "STATE": "state",
            "COMPDESC": "compdesc",
            "CDESCR": "cdescr",
            "DRIVE_TRAIN": "drive_train",
            "TRANS_TYPE": "trans_type",
            "NUM_CYLS": "num_cyls",
            "ORIG_OWNER_YN": "orig_owner_yn",
            "CRASH": "crash",
            "FIRE": "fire",
            "INJURED": "injured",
            "OCCURENCES": "occurences",
            "REPAIRED_YN": "repaired_yn",
        })
        .select([
            "cmplid",
            "vin",
            "t",
            "event",
            "miles",
            "model_year",
            "state",
            "drive_train",
            "trans_type",
            "num_cyls",
            "orig_owner_yn",
            "crash",
            "fire",
            "injured",
            "occurences",
            "repaired_yn",
            "compdesc",
            "fail_date",
            "complaint_date",
            "manuf_dt",
            "cdescr",
        ])
    )


def load_clean(
    data_path: Path = RAW_FILE,
    save_path: Path | None = PROCESSED_FILE,
) -> pl.DataFrame:
    """
    Load and clean F-150 automatic transmission complaints.

    Returns a DataFrame ready for survival analysis with columns:
      t              -- months from Jan 1 of model year to incident (survival time)
      event          -- 1 for all rows (observed failures; censored rows added later)
      miles          -- odometer at complaint (nullable, ~46% present)
      model_year     -- YEARTXT
      state          -- US state abbreviation
      drive_train    -- RWD/4WD/etc (stratification variable)
      trans_type     -- transmission type code
      num_cyls       -- engine cylinder count (proxy for AT variant)
      orig_owner_yn  -- original owner flag
      crash          -- crash involved flag
      fire           -- fire involved flag
      injured        -- injury count
      occurences     -- repeated incident count
      repaired_yn    -- whether vehicle was repaired
      compdesc       -- full NHTSA component description
      fail_date, complaint_date, manuf_dt
      cmplid, vin, cdescr
    """
    raw = _load_raw(data_path)
    df = _filter_years(raw)
    df = _nullify_implausible_miles(df)
    df = _add_derived_fields(df)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(save_path)

    return df


def quality_report(data_path: Path = RAW_FILE) -> None:
    """Print a data quality summary comparing raw vs. clean record counts."""
    raw = _load_raw(data_path)
    after_years = _filter_years(raw)
    after_miles = _nullify_implausible_miles(after_years)
    clean = _add_derived_fields(after_miles)

    print("=== Data Quality Report: F-150 Automatic Transmission ===")
    print(f"  Raw records (post make/model/component filter): {len(raw):>6}")
    print(f"  After year filter ({_YEAR_MIN}–{_YEAR_MAX}):                {len(after_years):>6}")
    print(f"  After FAILDATE filter (t derivable):            {len(clean):>6}")
    print()
    miles_null = raw["MILES"].is_null().sum()
    print(f"  MILES null rate in raw:  {miles_null/len(raw):.1%}  ({miles_null} / {len(raw)})")
    miles_present = clean["miles"].is_not_null().sum()
    print(f"  MILES present in clean:  {miles_present/len(clean):.1%}  ({miles_present} / {len(clean)})")
    print()
    print(f"  t (months) — min: {clean['t'].min()}  median: {clean['t'].median():.0f}  max: {clean['t'].max()}")
    print(f"  miles     — min: {clean['miles'].min():,.0f}  median: {clean['miles'].median():,.0f}  max: {clean['miles'].max():,.0f}")
    print(f"  Model years: {clean['model_year'].min()}–{clean['model_year'].max()}")
    print(f"  States: {clean['state'].n_unique()}")
    print()
    print("  Records by model year:")
    for row in clean["model_year"].value_counts().sort("model_year").iter_rows():
        print(f"    {row[0]}: {row[1]}")


if __name__ == "__main__":
    quality_report()
    df = load_clean()
    print(f"\nSaved to {PROCESSED_FILE}")
    print(df.head())
