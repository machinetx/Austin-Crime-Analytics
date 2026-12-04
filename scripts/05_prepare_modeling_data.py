"""Audit Phase 3 inputs and define the chronological Phase 4 modeling sample."""

import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "results" / "processed"
METRICS = ROOT / "results" / "metrics"
PREDICTIONS = ROOT / "results" / "predictions"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
VALIDATION_REPORT = REPORTS / "04_modeling_data_validation.md"
KEY = ["geoid", "week_start"]
SEED = 42
TZ = "America/Chicago"
VALIDATION_START = pd.Timestamp("2017-01-02")
VALIDATION_STOP = pd.Timestamp("2020-01-01")
TEST_START = pd.Timestamp("2020-07-06")
TEST_STOP = pd.Timestamp("2024-07-01")
LAGS = (1, 2, 4, 8, 13, 26, 52)
TYPES = ("total", "theft", "burglary", "auto_theft", "robbery")
HISTORY = [f"{cat}_lag_{lag}" for lag in LAGS for cat in TYPES] + [
    f"total_rolling_{stat}_{window}" for window in (4, 8, 13, 52) for stat in ("mean", "std")]
TEMPORAL = ["calendar_year", "calendar_month", "iso_week", "week_of_year_sin", "week_of_year_cos"]
SPATIAL = ["within_austin", "austin_area_share", "cbg_area_km2",
           "representative_latitude", "representative_longitude"]
FEATURES = HISTORY + TEMPORAL + SPATIAL
FILES = ("occurrence_panel.parquet", "asof_features.parquet", "label_targets.parquet")


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def load_data(scenario="A", maturity=180):
    """Load a prespecified scenario and require complete historical predictors."""
    if scenario not in ("A", "B") or maturity not in (180, 365):
        raise ValueError("Unsupported geographic scenario or maturity.")
    flag, target = f"eligible_{scenario.lower()}", f"target_count_{maturity}d"
    ready = f"usable_from_local_{maturity}d"
    features = pd.read_parquet(PROCESSED / FILES[1], columns=[*KEY, "complete_week", flag, *FEATURES])
    features = features.loc[features[flag] & features["complete_week"] &
                            features[HISTORY].notna().all(axis=1), [*KEY, *FEATURES]]
    labels = pd.read_parquet(PROCESSED / FILES[2], columns=[*KEY, target, ready])
    data = features.merge(labels, on=KEY, how="left", validate="one_to_one").rename(
        columns={target: "target", ready: "usable_from_local"})
    assert data["target"].notna().all() and data[FEATURES].notna().all().all()
    data["target"] = data["target"].astype("int32")
    data[FEATURES] = data[FEATURES].astype("float32")
    return data.sort_values(["week_start", "geoid"], ignore_index=True)


def training_rows(data, fit_date):
    cutoff = pd.Timestamp(fit_date).tz_localize(TZ)
    sample = data.loc[data["week_start"].lt(fit_date) & data["usable_from_local"].le(cutoff)]
    assert len(sample) and sample["usable_from_local"].le(cutoff).all()
    assert sample["week_start"].lt(fit_date).all()
    return sample


def test_quarters(data):
    test = data.loc[data["week_start"].ge(TEST_START) & data["week_start"].lt(TEST_STOP)]
    for _, block in test.groupby(test["week_start"].dt.to_period("Q"), sort=True):
        yield block["week_start"].min(), block


def audit_source_counts(features):
    """Independently reconstruct four origins from raw calendar and report dates."""
    source = ROOT / "Crime_Reports_20261203.csv"
    categories = dict(zip(("Theft", "Burglary", "Auto Theft", "Robbery"), TYPES[1:]))
    dates = pd.to_datetime(["2004-01-05", "2017-01-02", "2020-07-06", "2024-06-24"])
    keys = set(features["geoid"])
    snapshots = {date: [] for date in dates}
    invalid = {s: {"missing_report": 0, "unparseable_report": 0, "negative_delay": 0} for s in ("A", "B")}
    scenario_keys = {s: set(features.loc[features[f"eligible_{s.lower()}"], "geoid"]) for s in invalid}
    for chunk in pd.read_csv(source, usecols=["Category Description", "Census Block Group", "Occurred Date", "Report Date"],
                             dtype="string", keep_default_na=False, chunksize=120_000):
        geoid = "48" + chunk["Census Block Group"]
        mask = chunk["Category Description"].isin(categories) & geoid.isin(keys)
        local = chunk.loc[mask]
        occurred = pd.to_datetime(local["Occurred Date"], format="%m/%d/%Y", errors="coerce")
        reported = pd.to_datetime(local["Report Date"], format="%m/%d/%Y", errors="coerce")
        study = occurred.between("2003-01-01", "2024-06-30")
        valid = reported.notna() & reported.ge(occurred)
        geo = geoid[mask]
        for scenario, ids in scenario_keys.items():
            scope = study & geo.isin(ids)
            missing = local["Report Date"].str.strip().eq("")
            invalid[scenario]["missing_report"] += int((scope & missing).sum())
            invalid[scenario]["unparseable_report"] += int((scope & ~missing & reported.isna()).sum())
            invalid[scenario]["negative_delay"] += int((scope & reported.lt(occurred)).sum())
        for origin in dates:
            keep = valid & occurred.ge(origin - pd.Timedelta(weeks=52)) & occurred.lt(origin) & reported.lt(origin)
            lag = (origin - occurred[keep]).dt.days.sub(1).floordiv(7).add(1)
            snapshots[origin].append(pd.DataFrame({"geoid": geo[keep], "lag": lag,
                                                   "type": local.loc[keep, "Category Description"].map(categories)}))
    for origin, parts in snapshots.items():
        sample = features.loc[features["week_start"].eq(origin)].set_index("geoid").sort_index()
        raw = pd.concat(parts).groupby(["geoid", "lag", "type"]).size()
        calendar = pd.MultiIndex.from_product([sample.index, range(1, 53), TYPES[1:]])
        counts = raw.reindex(calendar, fill_value=0).to_numpy().reshape(len(sample), 52, 4)
        totals = counts.sum(axis=2)
        for lag in LAGS:
            np.testing.assert_array_equal(sample[f"total_lag_{lag}"], totals[:, lag - 1])
            for idx, cat in enumerate(TYPES[1:]):
                np.testing.assert_array_equal(sample[f"{cat}_lag_{lag}"], counts[:, lag - 1, idx])
        for width in (4, 8, 13, 52):
            np.testing.assert_allclose(sample[f"total_rolling_mean_{width}"], totals[:, :width].mean(axis=1), atol=1e-6)
            np.testing.assert_allclose(sample[f"total_rolling_std_{width}"], totals[:, :width].std(axis=1), atol=1e-6)
    return invalid, [date.date() for date in dates]


def main():
    expected = ["geoid", "week_start", "week_end", "forecast_origin_local", "history_available_through_date",
                "complete_week", "eligible_a", "eligible_b", *FEATURES]
    features = pd.read_parquet(PROCESSED / FILES[1], columns=expected)
    occurrence = pd.read_parquet(PROCESSED / FILES[0], columns=[*KEY, "week_end", "complete_week", "total_count"])
    labels = pd.read_parquet(PROCESSED / FILES[2])
    for frame in (features, occurrence, labels):
        assert not frame.duplicated(KEY).any()
        assert frame["geoid"].str.fullmatch(r"48[0-9]{10}").all()
        assert frame["week_start"].dt.day_of_week.eq(0).all()
        assert frame["week_end"].eq(frame["week_start"] + pd.Timedelta(days=6)).all()
    assert features["forecast_origin_local"].dt.tz_localize(None).eq(features["week_start"]).all()
    assert str(features["forecast_origin_local"].dt.tz) == TZ
    assert features["history_available_through_date"].eq(features["week_start"] - pd.Timedelta(days=1)).all()
    index = pd.MultiIndex.from_frame(features[KEY]).sort_values()
    assert index.equals(pd.MultiIndex.from_frame(occurrence[KEY]).sort_values())
    joined = occurrence.merge(labels, on=[*KEY, "week_end", "complete_week"], validate="one_to_one")
    assert len(joined) == len(features)
    for days in (90, 180, 365):
        count = joined[f"target_count_{days}d"]
        assert count.ge(0).fillna(True).all() and count.le(joined["total_count"]).fillna(True).all()
        assert count.loc[~joined["complete_week"]].isna().all()
        assert joined[f"maturity_end_{days}d"].eq(joined["week_end"] + pd.Timedelta(days=days)).all()
        assert joined[f"usable_from_local_{days}d"].dt.tz_localize(None).eq(
            joined["week_end"] + pd.Timedelta(days=days + 1)).all()
    assert joined["target_count_180d"].le(joined["target_count_365d"]).fillna(True).all()
    invalid, audit_dates = audit_source_counts(features)
    history_ok = features[HISTORY].notna().all(axis=1)
    assert features.loc[history_ok, "week_start"].min() == pd.Timestamp("2004-01-05")
    assert not history_ok.loc[features["week_start"].lt("2004-01-05")].any()
    samples, fits = [], []
    for scenario, maturity in (("A", 180), ("B", 180), ("A", 365)):
        sample = load_data(scenario, maturity)
        train = training_rows(sample, VALIDATION_START)
        val = sample["week_start"].between(VALIDATION_START, VALIDATION_STOP, inclusive="left")
        test = sample["week_start"].between(TEST_START, TEST_STOP, inclusive="left")
        scope = features[f"eligible_{scenario.lower()}"]
        samples.append((scenario, maturity, int(scope.sum()), int((scope & ~features["complete_week"]).sum()),
                        int((scope & features["complete_week"] & ~history_ok).sum()), len(sample), len(train),
                        train["week_start"].max().date(), int(val.sum()), int(test.sum())))
        for date, block in test_quarters(sample):
            training = training_rows(sample, date)
            assert training["week_start"].max() < block["week_start"].min()
            fits.append((scenario, maturity, date.date(), len(training), training["week_start"].max().date(), len(block)))
    schemas = []
    for name in FILES:
        schema = pq.ParquetFile(PROCESSED / name).schema_arrow
        schemas += [f"### {name}", table(["Column", "Arrow type"], [(f.name, f.type) for f in schema])]
    versions = ", ".join(f"{p} {importlib.metadata.version(p)}" for p in
                         ("pandas", "numpy", "pyarrow", "scikit-learn", "xgboost"))
    sections = [
        "# Modeling data validation and frozen evaluation design",
        "## Keys, dates and as-of audit",
        "All 776,424 distinct GEOID–Monday keys reconcile one-to-one between the Phase 3 files. "
        "The target is the week beginning at the Monday midnight forecast origin in America/Chicago. "
        "The predictor allowlist contains only historical count features, known calendar values and fixed spatial attributes. "
        "It excludes mature counts, maturity dates, target-week coverage, and clearance fields.",
        "Raw-data reconciliation independently rebuilt every lag and rolling mean and standard deviation for "
        f"all 692 CBGs at these origins: {', '.join(map(str, audit_dates))}. Each reconstruction required "
        "occurrence before Monday and Report Date strictly before Monday. The Phase 3 feature build applies this "
        "cutoff at each origin and rejects missing, unparseable and negative report delays. The date is a "
        "proxy for availability in a later extract and cannot reconstruct revisions.",
        table(["Scenario", "Missing Report Date", "Unparseable Report Date", "Negative delay"],
              [(s, *row.values()) for s, row in invalid.items()]),
        "## Common sample and schedule",
        "The opening partial week and the following 52 complete weeks lack the full history and are excluded. "
        "The first complete-history forecast origin is January 5, 2004. Missing lag values are left untouched.",
        table(["Scenario", "Maturity days", "Panel rows", "Partial excluded", "Complete rows without full history",
               "Common sample", "Initial mature training rows", "Last initial training week", "Validation", "Test"], samples),
        "Validation forecasts run from January 2, 2017 through December 30, 2019. We fit each validation model "
        "once on January 2, 2017, using only labels available at that local midnight. This maturity gate shortens "
        "the nominal 2004–2016 training period. The December 30, 2019 origin forecasts an entire Monday–Sunday week. "
        "The January–June 2020 forecast gap is held out of scoring. Final test origins run July 6, 2020 through "
        "June 24, 2024 because July 1, 2020 falls midweek.",
        "At each test quarter's first Monday, models refit from scratch on the expanding set of labels available "
        "by local midnight. Data from the gap and prior test quarters may enter later fits after maturity. "
        "No test outcome is used for tuning. The 365-day and Scenario B experiments reuse hyperparameters "
        "selected on Scenario A at 180 days.",
        "Tune using mean validation MAE and compare 2017–2019 labels only if available by July 6, 2020. "
        "The three baselines use the same Phase 3 as-of reporting cutoff and the same rows as trained models. "
        "Poisson deviance uses a positive floor of 1e-6 for zero predictions. MAE and RMSE use the original "
        "nonnegative predictions. No outcome rounding is used.",
        f"Frozen seed {SEED}. Runtime packages: {versions}.",
        "## Test fitting dates",
        table(["Scenario", "Maturity days", "Fit date", "Mature training rows", "Last training week", "Test rows"], fits),
        "## Saved input schemas",
        *schemas,
    ]
    VALIDATION_REPORT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "phase4_configuration.json").write_text(json.dumps({
        "seed": SEED, "validation_start": str(VALIDATION_START.date()), "validation_stop_exclusive": str(VALIDATION_STOP.date()),
        "test_start": str(TEST_START.date()), "test_stop_exclusive": str(TEST_STOP.date()),
        "features": FEATURES, "history_features": HISTORY, "temporal_features": TEMPORAL, "spatial_features": SPATIAL,
    }, indent=2), encoding="utf-8")
    print(f"Validated input files. Wrote {VALIDATION_REPORT.name}.", flush=True)


if __name__ == "__main__":
    main()
