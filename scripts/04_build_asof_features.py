"""Build Monday-origin features and separate, maturity-gated target labels."""

import argparse
from hashlib import file_digest
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

panel_build = import_module("03_build_weekly_panel")
LAGS = (1, 2, 4, 8, 13, 26, 52)
ROLLING = (4, 8, 13, 52)
MATURITY_DAYS = (90, 180, 365)
KEY = panel_build.KEY
WEEKS = panel_build.WEEKS
COUNTS = panel_build.COUNTS
CATEGORIES = list(panel_build.TARGETS.values())
TZ = "America/Chicago"
REPORT_SECTION = "## As-of feature and label construction"


def event_coordinates(events, geoid_index):
    """Index only candidate-universe events with usable report dates for as-of use."""
    assigned = events.loc[events["geoid"].isin(geoid_index)].copy()
    usable = assigned["reported"].notna() & assigned["reported"].ge(assigned["occurred"])
    known = assigned.loc[usable].copy()
    known["cbg_idx"] = geoid_index.get_indexer(known["geoid"])
    known["week_idx"] = WEEKS.get_indexer(known["week_start"])
    known["category_idx"] = pd.Categorical(known["category"], categories=CATEGORIES).codes
    # Report Date has day precision. A Monday report first qualifies the following Monday.
    known["available_idx"] = (known["reported"] - WEEKS[0]).dt.days // 7 + 1
    assert known["available_idx"].gt(known["week_idx"]).all()
    assert known[["cbg_idx", "week_idx", "category_idx"]].ge(0).all().all()
    return assigned, known


def feature_cube(known, geoid_index, history_eligible):
    """Sweep report availability once, then summarize completed occurrence weeks."""
    n_week, n_cbg = len(WEEKS), len(geoid_index)
    history = np.zeros((n_week, n_cbg, len(CATEGORIES)), dtype=np.int32)
    names = [f"{category}_lag_{lag}" for lag in LAGS for category in ("total", *CATEGORIES)]
    names += [f"total_rolling_{metric}_{window}" for window in ROLLING for metric in ("mean", "std")]
    cube = np.full((n_week, n_cbg, len(names)), np.nan, dtype=np.float32)
    arrivals = known.loc[known["available_idx"].lt(n_week)].groupby("available_idx", sort=False)
    samples = {2, 14, 53, n_week // 2, n_week - 1}
    for origin in range(1, n_week):
        if origin in arrivals.indices:
            batch = arrivals.get_group(origin)
            assert batch["reported"].lt(WEEKS[origin]).all()
            assert batch["week_idx"].lt(origin).all()
            np.add.at(history, (batch["week_idx"], batch["cbg_idx"], batch["category_idx"]), 1)
        for idx, lag in enumerate(LAGS):
            prior = origin - lag
            if prior >= 1 and history_eligible[prior]:
                counts = history[prior]
                first = idx * (1 + len(CATEGORIES))
                cube[origin, :, first] = counts.sum(axis=1)
                cube[origin, :, first + 1:first + 1 + len(CATEGORIES)] = counts
        for idx, window in enumerate(ROLLING):
            first_week = origin - window
            if first_week >= 1 and history_eligible[first_week:origin].all():
                totals = history[first_week:origin].sum(axis=2)
                first = len(LAGS) * (1 + len(CATEGORIES)) + idx * 2
                cube[origin, :, first] = totals.mean(axis=0)
                cube[origin, :, first + 1] = totals.std(axis=0, ddof=0)
        if origin in samples:
            # Independently reconstruct each sampled origin from the original report dates.
            eligible = known.loc[known["reported"].lt(WEEKS[origin])]
            assert eligible["week_idx"].lt(origin).all()
            direct = np.zeros_like(history)
            np.add.at(direct, (eligible["week_idx"], eligible["cbg_idx"], eligible["category_idx"]), 1)
            assert np.array_equal(history, direct)
            for lag in LAGS:
                prior = origin - lag
                if prior >= 1 and history_eligible[prior]:
                    total = cube[origin, :, names.index(f"total_lag_{lag}")]
                    assert np.array_equal(total, direct[prior].sum(axis=1))
            for window in ROLLING:
                first_week = origin - window
                if first_week >= 1 and history_eligible[first_week:origin].all():
                    total = direct[first_week:origin].sum(axis=2)
                    assert np.allclose(cube[origin, :, names.index(f"total_rolling_mean_{window}")],
                                       total.mean(axis=0), atol=1e-5)
    assert np.isnan(cube[0]).all()
    assert np.isnan(cube[1]).all()
    assert np.nanmin(cube) >= 0
    return cube, names


def make_features(panel, known, geoid_index, reports):
    # A prior week must show report activity on each day by its Sunday. Do not
    # gate historical features on occurrence counts backfilled after the origin.
    history_eligible = np.array([
        week >= panel_build.START and all(reports[week + pd.Timedelta(days=day)] > 0 for day in range(7))
        for week in WEEKS
    ], dtype=bool)
    cube, names = feature_cube(known, geoid_index, history_eligible)
    metadata = panel.drop(columns=[*COUNTS, "total_count", "study_days"]).sort_values(
        ["week_start", "geoid"], ignore_index=True)
    # Parquet can carry microseconds from newer pandas builds. Compare date
    # values at a common resolution and keep the GEOID order check exact.
    np.testing.assert_array_equal(metadata["week_start"].to_numpy(dtype="datetime64[ns]"),
                                  np.repeat(WEEKS.to_numpy(dtype="datetime64[ns]"), len(geoid_index)))
    np.testing.assert_array_equal(metadata["geoid"].to_numpy(), np.tile(geoid_index.to_numpy(), len(WEEKS)))
    features = pd.concat([metadata, pd.DataFrame(cube.reshape(len(metadata), len(names)), columns=names)], axis=1)
    date = features["week_start"]
    iso = date.dt.isocalendar()
    features["forecast_origin_local"] = date.dt.tz_localize(TZ)
    features["history_available_through_date"] = date - pd.Timedelta(days=1)
    features["calendar_year"] = date.dt.year.astype("int16")
    features["calendar_month"] = date.dt.month.astype("int8")
    features["iso_week"] = iso.week.astype("int8")
    features["iso_year"] = iso.year.astype("int16")
    features["week_of_year_sin"] = np.sin(2 * np.pi * iso.week.astype(float) / 52.1775).astype("float32")
    features["week_of_year_cos"] = np.cos(2 * np.pi * iso.week.astype(float) / 52.1775).astype("float32")
    # Target-week coverage comes from realized data. Keep it out of the features artifact.
    features = features.drop(columns="coverage_proxy")
    assert not features.duplicated(KEY).any()
    assert features["forecast_origin_local"].dt.day_of_week.eq(0).all()
    return features


def report_activity_horizon(reports, occurrences):
    """Use continuous observed report activity, capped at the last observed occurrence date."""
    last_day = min(max(reports), max(occurrences))
    daily = pd.date_range(panel_build.START, last_day, freq="D")
    gaps = [day for day in daily if reports[day] == 0]
    return gaps[0] - pd.Timedelta(days=1) if gaps else last_day


def make_labels(panel, known, coverage_through):
    labels = panel[[*KEY, "week_end", "complete_week", "coverage_proxy"]].copy()
    for window in MATURITY_DAYS:
        value = f"target_count_{window}d"
        end = f"maturity_end_{window}d"
        ready = f"usable_from_local_{window}d"
        labels[end] = labels["week_end"] + pd.Timedelta(days=window)
        labels[ready] = (labels[end] + pd.Timedelta(days=1)).dt.tz_localize(TZ)
        known_end = known["week_start"] + pd.Timedelta(days=6 + window)
        timely = known.loc[known["reported"].le(known_end)]
        counts = timely.groupby(KEY).size().rename(value)
        labels = labels.join(counts, on=KEY, validate="one_to_one")
        can_observe = labels["complete_week"] & labels["coverage_proxy"] & labels[end].le(coverage_through)
        labels[value] = labels[value].fillna(0).astype("Int32").where(can_observe)
        assert labels.loc[~can_observe, value].isna().all()
        assert labels.loc[can_observe, value].notna().all()
        assert (labels[end] - labels["week_end"]).dt.days.eq(window).all()
        assert labels[ready].dt.tz_localize(None).eq(labels[end] + pd.Timedelta(days=1)).all()
        observed_keys = pd.MultiIndex.from_frame(labels.loc[can_observe, KEY])
        assert labels[value].sum() == counts.loc[counts.index.isin(observed_keys)].sum()
    for shorter, longer in zip(MATURITY_DAYS, MATURITY_DAYS[1:]):
        a, b = labels[f"target_count_{shorter}d"], labels[f"target_count_{longer}d"]
        assert a.le(b).fillna(True).all()
    assert labels["target_count_365d"].le(panel["total_count"]).fillna(True).all()
    return labels


def labels_available_at(labels, training_date, window=180):
    """Materialize only matured labels for a simulated local training date or time."""
    if window not in MATURITY_DAYS:
        raise ValueError(f"Unsupported maturity window: {window}")
    at = pd.Timestamp(training_date)
    at = at.tz_localize(TZ) if at.tzinfo is None else at.tz_convert(TZ)
    value, ready = f"target_count_{window}d", f"usable_from_local_{window}d"
    keep = labels[value].notna() & labels[ready].le(at)
    result = labels.loc[keep, [*KEY, value]].rename(columns={value: "target_count"})
    assert labels.loc[keep, ready].le(at).all()
    return result


def maturity_comparison(panel, labels):
    results = []
    common = labels["target_count_365d"].notna()
    for scenario, flag in (("A", "eligible_a"), ("B", "eligible_b")):
        for cohort, recent in (("all_complete_weeks", pd.Series(True, index=panel.index)),
                               ("2024_complete_weeks", panel["week_start"].dt.year.eq(2024))):
            scope = common & panel[flag] & recent
            base = int(panel.loc[scope, "total_count"].sum())
            mature_365 = int(labels.loc[scope, "target_count_365d"].sum())
            for days in MATURITY_DAYS:
                values = labels.loc[scope, f"target_count_{days}d"]
                count = int(values.sum())
                results.append({
                    "scenario": scenario, "cohort": cohort, "maturity_days": days,
                    "eligible_cbgs": panel.loc[scope, "geoid"].nunique(),
                    "common_cbg_weeks": len(values), "occurrence_count": base,
                    "mature_count": count, "zero_label_cbg_weeks": int(values.eq(0).sum()),
                    "rows_different_from_365d": int(values.ne(labels.loc[scope, "target_count_365d"]).sum()),
                    "pct_of_occurrence": 100 * count / base if base else np.nan,
                    "pct_of_365d": 100 * count / mature_365 if mature_365 else np.nan,
                })
    return pd.DataFrame(results)


def update_report(comparison, assigned, known, coverage_through, features):
    report = panel_build.REPORT
    prefix = report.read_text(encoding="utf-8").split(REPORT_SECTION, 1)[0].rstrip()
    all_a = comparison.loc[comparison["scenario"].eq("A") & comparison["cohort"].eq("all_complete_weeks")]
    recent_a = comparison.loc[comparison["scenario"].eq("A") & comparison["cohort"].eq("2024_complete_weeks")]
    overall = all_a.set_index("maturity_days").loc[180]
    recent = recent_a.set_index("maturity_days").loc[180]
    n_bad_report = int(assigned["reported"].isna().sum())
    n_negative = int(assigned["reported"].lt(assigned["occurred"]).sum())
    n_history = int(features["total_rolling_mean_52"].notna().sum())
    markdown = panel_build.markdown_table(comparison.round(3))
    section = "\n\n".join([
        REPORT_SECTION,
        "Each feature row forecasts the week beginning at that Monday midnight in America/Chicago. "
        "Lag 1 is the immediately preceding occurrence week. Report Date has day precision, so only events "
        "with a report date before the forecast Monday can contribute. This is a report-date availability proxy. "
        "It does not recover later record revisions or the exact time an incident entered the source system. "
        "Calendar features describe the target week and are known at the forecast origin.",
        "Features include total and category-specific lags at 1, 2, 4, 8, 13, 26 and 52 weeks, "
        "plus total-count means and population standard deviations over 4, 8, 13 and 52 prior weeks. "
        "A window requires complete prior weeks with citywide report activity on each prior day. "
        "Missing history is null. Static spatial attributes "
        "come from the approved reference vintage and form a retrospective common geography. "
        "No clearance fields, target counts, maturity values, or realized target-week coverage are in the feature file.",
        f"The feature file contains {len(features):,} union CBG-week rows, including {n_history:,} "
        "with usable 52-week rolling history. The first partial week is flagged, has no usable lag history, "
        "and is excluded from labels and from histories. "
        f"Of {len(assigned):,} scenario B occurrence records, {len(known):,} have a usable report date. "
        f"There are {n_bad_report:,} missing or unparseable report dates and {n_negative:,} report dates preceding "
        "Occurred Date. Those records remain in occurrence counts and are excluded from as-of histories and labels.",
        "## Label maturity comparison",
        "Each window counts events in the target week reported through the inclusive Sunday-plus-window cutoff. "
        "The label is usable starting the next local midnight. Comparison uses the same complete, "
        "covered CBG-weeks across all three windows. "
        f"The continuous citywide report-activity proxy, capped at the last observed occurrence date, extends "
        f"through {coverage_through.date()}. This supports follow-up in the extract and is not an official "
        "historical completeness statement.",
        markdown,
        f"Recommend **180 days** as the primary maturity setting. In scenario A it retains "
        f"{overall['pct_of_365d']:.2f}% of the 365-day count overall and {recent['pct_of_365d']:.2f}% "
        "for complete 2024 weeks. Use 365 days as a sensitivity check, particularly for recent cohorts. "
        "Keep 90 days as a shorter-window benchmark.",
        "Labels live in label_targets.parquet. At each simulated training date, call labels_available_at in "
        "04_build_asof_features.py with the date and chosen window, then join the returned keys and target "
        "to the feature file. This gate requires an observed label and a maturity timestamp at or before "
        "that training date. For evaluation, keep the label file outside the predictor matrix and filter the "
        "chosen geographic scenario using its eligibility flag. Keep both geographic rules pending review.",
        "[Geographic comparison](../results/eda/geographic_rule_comparison.csv) · "
        "[Label maturity comparison](../results/eda/label_maturity_comparison.csv)",
    ])
    report.write_text(prefix + "\n\n" + section + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=panel_build.SOURCE)
    args = parser.parse_args()
    processed = panel_build.PROCESSED
    panel = pd.read_parquet(processed / "occurrence_panel.parquet")
    with args.input.open("rb") as handle:
        source_hash = file_digest(handle, "sha256").hexdigest()
    if source_hash not in panel_build.REPORT.read_text(encoding="utf-8").split(REPORT_SECTION, 1)[0]:
        raise ValueError("Source differs from the occurrence build. Rerun script 03 with this input first.")
    events, occurrences, reports = panel_build.read_source(args.input)
    geoid_index = pd.Index(panel["geoid"].unique()).sort_values()
    assigned, known = event_coordinates(events, geoid_index)
    source_counts = assigned.groupby(KEY).size()
    panel_counts = panel.set_index(KEY)["total_count"]
    assert panel_counts.loc[source_counts.index].eq(source_counts).all()
    assert panel_counts.sum() == len(assigned)
    features = make_features(panel, known, geoid_index, reports)
    horizon = report_activity_horizon(reports, occurrences)
    labels = make_labels(panel, known, horizon)
    comparison = maturity_comparison(panel, labels)
    first_ready = labels.loc[labels["target_count_180d"].notna(), "usable_from_local_180d"].min()
    assert labels_available_at(labels, first_ready - pd.Timedelta(seconds=1)).empty
    assert not labels_available_at(labels, first_ready).empty
    features.to_parquet(processed / "asof_features.parquet", index=False, compression="zstd")
    labels.to_parquet(processed / "label_targets.parquet", index=False, compression="zstd")
    comparison.to_csv(panel_build.EDA / "label_maturity_comparison.csv", index=False, float_format="%.6f")
    update_report(comparison, assigned, known, horizon, features)
    print(comparison.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
