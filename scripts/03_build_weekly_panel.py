"""Build the observed occurrence panel for both candidate Austin CBG universes."""

import argparse
from collections import Counter
from hashlib import file_digest
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Crime_Reports_20261203.csv"
GEOGRAPHY = ROOT / "data" / "geography"
PROCESSED = ROOT / "results" / "processed"
EDA = ROOT / "results" / "eda"
REPORT = ROOT / "reports" / "03_weekly_panel_report.md"
START, END = pd.Timestamp("2003-01-01"), pd.Timestamp("2024-06-30")
FIRST_WEEK = START - pd.Timedelta(days=START.day_of_week)
WEEKS = pd.date_range(FIRST_WEEK, END, freq="W-MON", name="week_start")
TARGETS = {"Theft": "theft", "Burglary": "burglary", "Auto Theft": "auto_theft", "Robbery": "robbery"}
COUNTS = [f"{name}_count" for name in TARGETS.values()]
KEY = ["geoid", "week_start"]


def read_source(path):
    """Read string IDs and exact target labels. Keep all dates for coverage checks."""
    columns = ["Category Description", "Census Block Group", "Occurred Date", "Report Date"]
    events, occurrences, reports = [], Counter(), Counter()
    for chunk in pd.read_csv(path, usecols=columns, dtype="string", keep_default_na=False,
                             encoding="utf-8-sig", chunksize=100_000):
        occurred = pd.to_datetime(chunk["Occurred Date"], errors="coerce", format="%m/%d/%Y")
        reported = pd.to_datetime(chunk["Report Date"], errors="coerce", format="%m/%d/%Y")
        occurrences.update(occurred.value_counts().to_dict())
        reports.update(reported.value_counts().to_dict())
        category = chunk["Category Description"].map(TARGETS)
        mask = occurred.between(START, END) & category.notna()
        raw = chunk.loc[mask, "Census Block Group"]
        events.append(pd.DataFrame({
            "raw_cbg": raw,
            "geoid": "48" + raw.where(raw.str.fullmatch(r"[0-9]{10}")),
            "occurred": occurred[mask],
            "reported": reported[mask],
            "category": category[mask],
        }))
    events = pd.concat(events, ignore_index=True)
    events["week_start"] = events["occurred"] - pd.to_timedelta(events["occurred"].dt.day_of_week, unit="D")
    return events, occurrences, reports


def geographic_universe(directory):
    """Measure overlap and representative points on the official 2020 polygons."""
    blocks = gpd.read_file(directory / "tl_2020_48_bg.zip", columns=["GEOID", "COUNTYFP"])
    places = gpd.read_file(directory / "tl_2020_48_place.zip", columns=["GEOID"])
    assert len(places.loc[places["GEOID"].eq("4805000")]) == 1
    assert blocks["GEOID"].is_unique and blocks["GEOID"].str.fullmatch(r"48[0-9]{10}").all()
    city = places.loc[places["GEOID"].eq("4805000")].to_crs(3083).geometry.make_valid().iloc[0]
    # Use a geographic bounding box only as a prefilter. All decisions use projected polygons.
    left, bottom, right, top = places.loc[places["GEOID"].eq("4805000")].to_crs(blocks.crs).total_bounds
    nearby = blocks.cx[left:right, bottom:top].to_crs(3083).copy()
    nearby = nearby.set_geometry(nearby.geometry.make_valid())
    points = nearby.geometry.representative_point()
    overlap = nearby.geometry.intersection(city).area
    latlon = points.to_crs(4326)
    universe = pd.DataFrame({
        "geoid": nearby["GEOID"].astype("string"),
        "county_fips": nearby["COUNTYFP"].astype("string"),
        "eligible_a": points.within(city),
        "eligible_b": overlap.gt(0),
        "within_austin": nearby.geometry.covered_by(city),
        "austin_area_share": overlap / nearby.area,
        "cbg_area_km2": nearby.area / 1e6,
        "representative_latitude": latlon.y,
        "representative_longitude": latlon.x,
    })
    keep = universe["eligible_a"] | universe["eligible_b"]
    assert not (universe["eligible_a"] & ~universe["eligible_b"]).any()
    universe = universe.loc[keep].sort_values("geoid").reset_index(drop=True)
    universe["raw_cbg"] = universe["geoid"].str.slice(2)
    return universe, set(blocks["GEOID"])


def coverage_calendar(occurrences, reports):
    """Require all in-scope days of a week to show citywide source activity."""
    daily = pd.date_range(START, END, freq="D")
    coverage = pd.DataFrame({
        "week_start": daily - pd.to_timedelta(daily.day_of_week, unit="D"),
        "citywide_source_activity": [occurrences[day] > 0 and reports[day] > 0 for day in daily],
    }).groupby("week_start")["citywide_source_activity"].agg(["size", "all"])
    return coverage.rename(columns={"size": "study_days", "all": "coverage_proxy"}).reindex(WEEKS)


def build_panel(events, universe, coverage):
    index = pd.MultiIndex.from_product([universe["geoid"], WEEKS], names=KEY)
    selected = events.loc[events["geoid"].isin(universe["geoid"])]
    counts = selected.groupby([*KEY, "category"]).size().unstack("category")
    counts = counts.reindex(index=index, columns=list(TARGETS.values())).fillna(0).astype("int32")
    counts.columns = COUNTS
    counts["total_count"] = counts[COUNTS].sum(axis=1).astype("int32")
    panel = counts.reset_index().merge(universe, on="geoid", validate="many_to_one")
    panel = panel.join(coverage, on="week_start", validate="many_to_one")
    panel["week_end"] = panel["week_start"] + pd.Timedelta(days=6)
    panel["complete_week"] = panel["study_days"].eq(7)
    eligible_zero = panel["coverage_proxy"]
    for column in [*COUNTS, "total_count"]:
        panel[column] = panel[column].astype("Int32")
        panel.loc[~eligible_zero & panel[column].eq(0), column] = pd.NA
    assert not panel.duplicated(KEY).any()
    assert len(panel) == len(universe) * len(WEEKS)
    assert (panel["week_start"].dt.day_of_week.eq(0) & panel["week_end"].dt.day_of_week.eq(6)).all()
    assert panel[[*COUNTS, "total_count"]].ge(0).fillna(True).all().all()
    assert panel["geoid"].eq("48" + panel["raw_cbg"]).all()
    assert panel.loc[~eligible_zero, "total_count"].fillna(1).gt(0).all()
    zero_keys = pd.MultiIndex.from_frame(panel.loc[panel["total_count"].eq(0).fillna(False), KEY])
    observed_keys = pd.MultiIndex.from_frame(selected[KEY].drop_duplicates())
    assert not zero_keys.isin(observed_keys).any()
    assert len(zero_keys) == int(eligible_zero.sum()) - int((eligible_zero & panel["total_count"].gt(0)).sum())
    assert panel["total_count"].sum() == len(selected)
    assert panel[COUNTS].sum().tolist() == [int(selected["category"].eq(cat).sum()) for cat in TARGETS.values()]
    return panel


def compare(panel, events, official_keys):
    records = []
    missing = events["raw_cbg"].str.strip().eq("")
    matched = events["geoid"].isin(official_keys)
    for name, flag in (("A", "eligible_a"), ("B", "eligible_b")):
        subset = panel.loc[panel[flag]]
        full = subset.loc[subset["complete_week"]]
        covered_zero = subset["total_count"].eq(0).fillna(False)
        included = int(subset["total_count"].sum())
        outside = int(matched.sum()) - included
        assert included + outside + int(missing.sum()) + int((~matched & ~missing).sum()) == len(events)
        records.append({
            "scenario": name,
            "rule": "representative_point_inside" if name == "A" else "positive_area_intersection",
            "eligible_cbgs": subset["geoid"].nunique(),
            "cbg_week_rows": len(subset),
            "complete_cbg_week_rows": len(full),
            "zero_count_rows": int(covered_zero.sum()),
            "complete_zero_count_rows": int(full["total_count"].eq(0).sum()),
            "unverified_coverage_rows": int((~subset["coverage_proxy"]).sum()),
            "eligible_cbgs_without_target_events": int(subset.groupby("geoid")["total_count"].sum().eq(0).sum()),
            "target_records": included,
            "cross_boundary_target_records": int(subset.loc[~subset["within_austin"], "total_count"].sum()),
            "initial_partial_week_records": int(subset.loc[~subset["complete_week"], "total_count"].sum()),
            "temporal_target_records": len(events),
            "missing_cbg_records": int(missing.sum()),
            "unmatched_cbg_records": int((~matched & ~missing).sum()),
            "matched_outside_rule_records": outside,
        })
    return pd.DataFrame(records)


def markdown_table(frame):
    names = list(frame.columns)
    header = "| " + " | ".join(names) + " |"
    separator = "| " + " | ".join(["---"] * len(names)) + " |"
    rows = ["| " + " | ".join(str(x) for x in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def write_occurrence_report(comparison, coverage, source_hash):
    columns = ["scenario", "eligible_cbgs", "cbg_week_rows", "complete_cbg_week_rows", "zero_count_rows",
               "complete_zero_count_rows", "eligible_cbgs_without_target_events", "target_records",
               "cross_boundary_target_records", "initial_partial_week_records"]
    REPORT.write_text("\n\n".join([
        "# Austin weekly panel and as-of feature report",
        "## Geographic scenarios and weekly occurrence counts",
        "The panel uses the official 2020 Texas TIGER/Line block groups and the Austin incorporated place "
        "(GEOID 4805000). Scenario A uses a polygon representative point strictly inside the city. "
        "Scenario B uses any positive-area polygon intersection. Both calculations use projected, valid "
        "geometries in EPSG:3083. The panel stores the union once, with scenario flags. A is a subset of B.",
        markdown_table(comparison[columns]),
        "Representative points determine CBG eligibility. Incident coordinates are absent, so the city membership "
        "of individual incidents in cross-boundary polygons remains unverified. These counts are scenario-based "
        "proxies for city-wide crime. Neither geographic scenario has been finalized.",
        "## Count reconciliation",
        markdown_table(comparison[["scenario", "temporal_target_records", "target_records", "missing_cbg_records",
                                   "unmatched_cbg_records", "matched_outside_rule_records"]]),
        "The source scope and weekly assignment use Occurred Date, treated as a local Austin calendar date. "
        "The four exact Category Description labels are retained. Blank and unmatched CBGs remain in temporal "
        "totals outside the spatial panel. Valid dates are retained when the occurrence timestamp is missing. "
        "Each panel key is a string GEOID and local Monday, with an inclusive Sunday end.",
        "## Coverage and zero counts",
        f"The independent Census universe includes eligible CBGs even if they have no target events. "
        f"All {len(WEEKS):,} in-scope weeks are represented, including the opening partial week "
        f"(December 30, 2002 through January 5, 2003, observed January 1–5). It is excluded from "
        f"training, label comparisons and lag history. Of these weeks, {int(coverage['coverage_proxy'].sum()):,} "
        "pass the coverage proxy. The proxy requires every in-scope day to show both occurrence and report "
        "activity across all records in the imported file. A zero means zero qualifying observed reports "
        "for an eligible, covered CBG-week. Unqualified zero cells are null. Citywide activity is an empirical "
        "coverage check and does not independently establish continuous collection in each CBG.",
        "## Reproduction",
        "Run scripts/03_build_weekly_panel.py and then scripts/04_build_asof_features.py from the Austin "
        "project. Required packages are pandas, NumPy, GeoPandas with Pyogrio, and PyArrow. The Census ZIP "
        "inputs come from data/geography/ and their official links and hashes are in the Phase 2 report. "
        f"The raw CSV SHA-256 is {source_hash}.",
    ]) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--geography-dir", type=Path, default=GEOGRAPHY)
    args = parser.parse_args()
    events, occurrences, reports = read_source(args.input)
    universe, official_keys = geographic_universe(args.geography_dir)
    coverage = coverage_calendar(occurrences, reports)
    panel = build_panel(events, universe, coverage)
    comparison = compare(panel, events, official_keys)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    EDA.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PROCESSED / "occurrence_panel.parquet", index=False, compression="zstd")
    comparison.to_csv(EDA / "geographic_rule_comparison.csv", index=False)
    with args.input.open("rb") as handle:
        source_hash = file_digest(handle, "sha256").hexdigest()
    write_occurrence_report(comparison, coverage, source_hash)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
