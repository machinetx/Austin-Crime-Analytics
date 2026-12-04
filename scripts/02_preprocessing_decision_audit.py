"""Compare Census vintages and audit reporting delays before panel construction."""

import argparse
from hashlib import file_digest
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Crime_Reports_20261203.csv"
GEOGRAPHY = ROOT / "data" / "geography"
TIGER = "https://www2.census.gov/geo/tiger/"
FILES = {
    2010: ("TIGER2010/BG/2010/tl_2010_48_bg10.zip",
           "TIGER2010/PLACE/2010/tl_2010_48_place10.zip"),
    2020: ("TIGER2020/BG/tl_2020_48_bg.zip",
           "TIGER2020/PLACE/tl_2020_48_place.zip"),
}
START, END = pd.Timestamp("2003-01-01"), pd.Timestamp("2024-06-30")
TARGETS = ("Theft", "Burglary", "Auto Theft", "Robbery")
CATEGORY, RAW_CBG = "Category Description", "Census Block Group"
NEAR_METERS = 5_000


def read_incidents(source):
    """Retain target rows for delay analysis and aggregate CBG counts for all scopes."""
    target_parts, cbg_parts = [], []
    date_checks = dict.fromkeys(("timestamp_only", "date_only", "different_dates"), 0)
    fields = [CATEGORY, RAW_CBG, "Occurred Date", "Occurred Date Time", "Report Date"]
    for chunk in pd.read_csv(source, usecols=fields, dtype="string",
                             keep_default_na=False, encoding="utf-8-sig", chunksize=100_000):
        cbg = chunk[RAW_CBG]
        date = pd.to_datetime(chunk["Occurred Date"], format="%m/%d/%Y", errors="coerce")
        study = date.between(START, END)
        labels = chunk[CATEGORY].str.strip()
        exact = labels.isin(TARGETS)
        target = study & exact
        cbg_parts.append(pd.concat({
            "extract_rows": cbg.value_counts(),
            "study_rows": cbg[study].value_counts(),
            "study_target_rows": cbg[target].value_counts(),
        }, axis=1).fillna(0).astype("int64"))

        timestamp_raw = chunk.loc[exact, "Occurred Date Time"].str.strip().str.replace(r"\s+", " ", regex=True)
        timestamp = pd.to_datetime(timestamp_raw, format="%m/%d/%Y %H:%M", errors="coerce").dt.normalize()
        timestamp_study = timestamp.between(START, END)
        date_checks["timestamp_only"] += int((timestamp_study & ~study[exact]).sum())
        date_checks["date_only"] += int((~timestamp_study & study[exact]).sum())
        occurred = timestamp.loc[target[timestamp.index]]
        date_checks["different_dates"] += int((occurred.notna() & occurred.ne(date[target])).sum())

        report_raw = chunk.loc[target, "Report Date"].str.strip()
        reported = pd.to_datetime(report_raw, format="%m/%d/%Y", errors="coerce")
        target_parts.append(pd.DataFrame({
            "category": labels[target],
            "raw_cbg": cbg[target],
            "year": occurred.dt.year.astype("Int64"),
            "report_missing": report_raw.eq(""),
            "report_unparseable": report_raw.ne("") & reported.isna(),
            "occurrence_missing": timestamp_raw.loc[occurred.index].eq(""),
            "occurrence_unparseable": occurred.isna() & timestamp_raw.loc[occurred.index].ne(""),
            "delay": (reported - occurred).dt.days.astype("Int64"),
            "after_cutoff": reported.gt(END),
        }))
    totals = pd.concat(cbg_parts).groupby(level=0).sum().rename_axis("raw_cbg")
    return pd.concat(target_parts, ignore_index=True), totals, date_checks


def geography(vintage, counts, folder):
    """Validate candidate keys and compare matched polygons with the same-vintage place."""
    bg_path, place_path = [folder / Path(path).name for path in FILES[vintage]]
    suffix = "10" if vintage == 2010 else ""
    geoid, county = f"GEOID{suffix}", f"COUNTYFP{suffix}"
    groups = gpd.read_file(bg_path, columns=[geoid, county]).set_index(geoid)
    places = gpd.read_file(place_path, columns=[geoid])
    austin = places.loc[places[geoid].eq("4805000")]
    if len(austin) != 1 or groups.crs is None or austin.crs is None or not groups.index.is_unique:
        raise ValueError(f"Missing or ambiguous Texas geography for {vintage}.")

    result = counts.loc[counts.index.str.strip() != ""].copy()
    raw = result.index.to_series()
    candidate = "48" + raw.where(raw.str.fullmatch(r"[0-9]{10}"))
    result.insert(0, "vintage", vintage)
    result["candidate_geoid"] = candidate
    result["format_valid"] = candidate.notna()
    result["candidate_county_fips"] = candidate.str.slice(2, 5)
    result["matched"] = candidate.isin(groups.index)
    result["matched_geoid"] = candidate.where(result["matched"])
    result["matched_county_fips"] = candidate.map(groups[county])
    result["austin_relation"] = "unmatched"
    result["distance_to_austin_m"] = np.nan
    result["share_of_polygon_area_in_austin_pct"] = np.nan

    matched = result["matched"]
    # NAD83 / Texas Centric Albers Equal Area, in meters.
    city = austin.to_crs(3083).geometry.make_valid().iloc[0]
    shape = groups.loc[candidate[matched].tolist()].to_crs(3083).geometry.make_valid()
    overlap = shape.intersection(city).area.to_numpy()
    distance = shape.distance(city).to_numpy()
    within = shape.covered_by(city).to_numpy()
    result.loc[matched, "austin_relation"] = np.select(
        [within, overlap > 0, distance == 0, distance <= NEAR_METERS],
        ["within", "overlaps", "touches_only", "near_within_5km"], default="beyond_5km",
    )
    result.loc[matched, "distance_to_austin_m"] = distance.round(2)
    result.loc[matched, "share_of_polygon_area_in_austin_pct"] = (100 * overlap / shape.area.to_numpy()).round(4)
    result["austin_overlap"] = result["austin_relation"].isin(["within", "overlaps"])
    hashes = {}
    for path in (bg_path, place_path):
        with path.open("rb") as handle:
            hashes[path.name] = file_digest(handle, "sha256").hexdigest()
    return result.reset_index(), hashes


def delay_summary(rows):
    """Use nonnegative known delays for coverage rates and empirical quantiles."""
    sections = [("all", "All", rows)]
    sections.extend(("category", category, rows.loc[rows["category"].eq(category)]) for category in TARGETS)
    sections.extend(("occurrence_year", str(year), frame)
                    for year, frame in rows.groupby("year", dropna=False, sort=True))
    summary = []
    for group, value, frame in sections:
        delay = frame.loc[frame["delay"].ge(0).fillna(False), "delay"]
        record = {
            "group": group,
            "value": value,
            "target_rows": len(frame),
            "missing_report_date": int(frame["report_missing"].sum()),
            "unparseable_report_date": int(frame["report_unparseable"].sum()),
            "missing_occurrence_timestamp": int(frame["occurrence_missing"].sum()),
            "unparseable_occurrence_timestamp": int(frame["occurrence_unparseable"].sum()),
            "negative_delay": int(frame["delay"].lt(0).sum()),
            "nonnegative_known_delay": len(delay),
            "reported_after_cutoff": int(frame["after_cutoff"].sum()),
            "max_delay_days": delay.max(),
        }
        quantiles = delay.quantile([0.50, 0.90, 0.95, 0.99], interpolation="higher") if len(delay) else {}
        record.update({f"p{int(p * 100)}_days": quantiles[p] for p in quantiles.keys()})
        for day, label in [(0, "same_day"), (1, "within_1d"), (7, "within_7d"),
                           (30, "within_30d"), (90, "within_90d"),
                           (180, "within_180d"), (365, "within_365d")]:
            count = int(delay.le(day).sum())
            record[f"{label}_count"] = count
            record[f"{label}_pct"] = 100 * count / len(delay) if len(delay) else np.nan
        summary.append(record)
    return pd.DataFrame(summary)


def missingness(rows, validation):
    """Separate vintage matches from city polygon eligibility and temporal totals."""
    records = []
    for vintage, geo in validation.groupby("vintage", sort=True):
        matched = set(geo.loc[geo["matched"], "raw_cbg"])
        overlaps = set(geo.loc[geo["austin_overlap"], "raw_cbg"])
        for category in ("All", *TARGETS):
            cbg = rows["raw_cbg"] if category == "All" else rows.loc[rows["category"].eq(category), "raw_cbg"]
            missing = int(cbg.str.strip().eq("").sum())
            valid = int(cbg.isin(matched).sum())
            city = int(cbg.isin(overlaps).sum())
            unmatched = len(cbg) - missing - valid
            assert 0 <= city <= valid and unmatched >= 0
            records.append((vintage, category, len(cbg), valid, missing, unmatched, city, valid - city))
    return pd.DataFrame(records, columns=[
        "vintage", "category", "temporal_target_rows", "valid_cbg_rows", "missing_cbg_rows",
        "unmatched_cbg_rows", "austin_overlap_candidate_rows", "matched_without_austin_overlap_rows",
    ])


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def display(value):
    if pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)) and not value.is_integer():
        return f"{value:.2f}"
    return f"{int(value):,}" if isinstance(value, (int, float, np.integer, np.floating)) else str(value)


def make_report(source, validation, delay, missing, checks, hashes):
    geo_summary, geography_relations, counties = [], [], []
    for vintage, reference in validation.groupby("vintage", sort=True):
        for scope in ("extract_rows", "study_rows", "study_target_rows"):
            subset = reference.loc[reference[scope].gt(0)]
            matched = int(subset["matched"].sum())
            unmatched = len(subset) - matched
            percent = f"{unmatched / len(subset):.2%}" if len(subset) else "—"
            geo_summary.append((str(vintage), scope, len(subset), int(subset["format_valid"].sum()),
                                matched, unmatched, percent))
        target = reference.loc[reference["study_target_rows"].gt(0)]
        for relation, group in reference.groupby("austin_relation"):
            geography_relations.append((str(vintage), relation, len(group), int(group["study_target_rows"].gt(0).sum()),
                                        int(group["study_target_rows"].sum())))
        for county, group in reference.groupby("candidate_county_fips", dropna=False):
            subset = target.loc[target["candidate_county_fips"].eq(county).fillna(False)
                                if pd.notna(county) else target["candidate_county_fips"].isna()]
            counties.append((str(vintage), county if pd.notna(county) else "Invalid format",
                             len(group), int(group["matched"].sum()), len(subset),
                             int(subset["matched"].sum()), int(subset["study_target_rows"].sum())))

    overall = delay.iloc[0]
    coverage = overall["within_90d_pct"]
    recent = delay.loc[delay["group"].eq("occurrence_year") & delay["value"].eq("2024")]
    recent_note = ""
    if not recent.empty:
        row = recent.iloc[0]
        recent_note = (f" For January through June 2024, coverage was {row['within_90d_pct']:.2f}% "
                       f"at 90 days and {row['within_365d_pct']:.2f}% at 365 days.")
    preferred = missing.loc[missing["category"].eq("All")].sort_values(
        ["austin_overlap_candidate_rows", "valid_cbg_rows", "vintage"], ascending=False,
    ).iloc[0]
    sections = [
        "# Austin preprocessing decision audit",
        "## Scope and reproducibility",
        f"The audit reads {source.name}. It uses the Phase 1 occurrence-date field to define January 1, 2003 through "
        "June 30, 2024, then uses the local calendar date from Occurred Date Time for reporting delays and "
        "occurrence-year grouping. Only Theft, Burglary, Auto Theft and Robbery rows with those exact recorded "
        "Category Description labels enter target counts. Whitespace trimming is the only label cleanup. "
        "Blank categories remain unassigned.",
        f"Using the timestamp date instead of Occurred Date would add {checks['timestamp_only']:,} target rows "
        f"and leave {checks['date_only']:,} outside the timestamp-defined cohort. "
        f"Within the audit cohort, {checks['different_dates']:,} "
        "target rows have differing occurrence calendar dates between the two fields.",
        "Run **python scripts/02_preprocessing_decision_audit.py** from the Austin project folder with "
        f"pandas {pd.__version__}, NumPy {np.__version__} and GeoPandas {gpd.__version__} with the Pyogrio reader. "
        "The default geography directory is data/geography/. The optional --input and --geography-dir arguments "
        "select alternative local inputs. The Census archives are read directly without extracting their contents.",
        table(["Vintage", "Role", "Official Census archive", "SHA-256"], [
            (vintage, role, f"[{Path(path).name}]({TIGER}{path})", hashes[Path(path).name])
            for vintage, paths in FILES.items() for role, path in zip(("Block groups", "Places"), paths)
        ]),
        "## A. CBG geography",
        "The crosswalk retains the exact raw string. A nonblank value must be exactly 10 ASCII digits to form "
        "a candidate by prepending 48. The joined Census GEOID confirms existence for that vintage. "
        "Unmatched rows receive no assigned GEOID. County FIPS is the three-digit portion of the candidate, "
        "and the joined county field verifies it for matches.",
        table(["Vintage", "Scope", "Distinct nonblank raw CBGs", "Valid-format candidates",
               "Matched", "Unmatched", "Unmatched %"], [
            [display(value) for value in row] for row in geo_summary
        ]),
        "County FIPS counts use distinct source IDs for each scope. Target rows in the last column include "
        "all nonblank candidates in that county, including unmatched candidates.",
        table(["Vintage", "County FIPS", "Extract IDs", "Extract IDs matched", "Target IDs",
               "Target IDs matched", "Target rows"], [[display(x) for x in row] for row in counties]),
        "For spatial screening, each matched polygon is compared with the same-vintage Census Austin city "
        "place (GEOID 4805000). Within means the city covers the entire polygon. Overlaps means positive shared "
        "area with part of the polygon outside. Touching alone remains separate. Near means within 5 km of the "
        "city without overlap, an exploratory distance threshold. Distances are measured in EPSG:3083. "
        "A block group intersecting Austin does not establish where within that block group an incident occurred. "
        "The same-vintage place boundaries are reference geographies, and historical annexations may change eligibility.",
        table(["Vintage", "Austin relation", "Extract IDs", "Target IDs", "Target rows"], [
            [display(x) for x in row] for row in geography_relations
        ]),
        "## B. Reporting delays",
        "Delay is Report Date minus the calendar date of Occurred Date Time, in local calendar days. "
        "The same-day rate and cumulative rates use nonnegative known delays as the denominator. "
        "Within N days includes day N. Missing, unparseable and negative observations are counted separately. "
        "Percentiles use observed days with higher interpolation. Reports after cutoff include any usable "
        "report date later than June 30, 2024. The CSV may omit incidents reported after extraction, and "
        "delays describe the reports observed in this extract.",
        table(["Metric", "All target rows"], [
            (key, display(value) + ("%" if key.endswith("_pct") else ""))
            for key, value in overall.items() if key not in {"group", "value"}
        ]),
    ]
    columns = ["value", "target_rows", "negative_delay", "nonnegative_known_delay", "same_day_pct",
               "within_1d_pct", "within_7d_pct", "within_30d_pct", "within_90d_pct",
               "p50_days", "p90_days", "p95_days", "p99_days", "max_delay_days", "reported_after_cutoff"]
    headers = ["Group", "Rows", "Negative", "Known ≥0", "Same day %", "≤1d %", "≤7d %", "≤30d %",
               "≤90d %", "P50 days", "P90 days", "P95 days", "P99 days", "Max days", "After cutoff"]
    for group, heading in [("category", "By crime category"), ("occurrence_year", "By occurrence year")]:
        sections += [f"### {heading}", table(headers, [
            [display(x) for x in row] for row in delay.loc[delay["group"].eq(group), columns]
            .itertuples(index=False, name=None)
        ])]
    sections += [
        "A historical lag feature built from the final extract can include reports submitted after the "
        "forecast was issued. For a Monday-start forecast, a proposed cutoff is to use only reports dated "
        "through the prior Sunday in Austin local time, subject to report date being an adequate availability proxy. "
        "Later revisions and backfilled geography can also differ from "
        "what was available at forecast time. Historical label eligibility should use a separate maturity "
        "cutoff so recent target weeks have adequate follow-up.",
        f"Proposed maturity is **90 calendar days after the target week ends**. The known nonnegative delay "
        f"distribution reaches {coverage:.2f}% by day 90 and {overall['within_365d_pct']:.2f}% by day 365."
        f"{recent_note} Check 180- and 365-day sensitivity before adopting a freeze, especially for recent years. "
        "Under a 90-day freeze, count reports available by week end plus 90 days and use only evaluation weeks "
        "with verified follow-up through that date. No maturity filter is applied in this audit.",
        "## C. Geographic missingness",
        "Temporal rows include every exact-label target incident in scope. Valid CBG means an official "
        "GEOID match for the vintage. Austin-overlap candidate rows are a subset that could enter a "
        "city-wide panel after incident eligibility is confirmed. Blank CBGs and unmatched IDs stay "
        "in temporal counts and receive no spatial assignment.",
        table(["Vintage", "Category", "Temporal rows", "Valid CBG", "Missing CBG", "Unmatched CBG",
               "Austin-overlap candidates", "Matched without overlap"], [
            [str(vintage), *(display(x) for x in row)]
            for vintage, *row in missing.itertuples(index=False, name=None)
        ]),
        "## D. Proposed weekly panel",
        "Use Monday through Sunday in America/Chicago based on local occurrence calendar dates. "
        "Treat source timestamps as local wall times for week assignment. The first week begins December 30, "
        "2002 and includes only January 1–5 of the study period. Exclude that incomplete week from training. "
        "June 30, 2024 is a Sunday. The week ending that day can supply a target for the preceding week. "
        "Its own next-week outcome lies beyond the study period.",
        "Define the CBG universe from the approved official vintage, Austin boundary and positive-area "
        "overlap rule, then verify data coverage and eligibility over time. Include eligible CBGs with "
        "zero observed target events even if they never occur in the extract. For CBGs that straddle the "
        "city boundary, require a documented incident-level city or jurisdiction rule. Historical changes "
        "in geography or coverage may require an eligibility interval or a harmonization method.",
        "Build one row per eligible CBG and complete week. Fill zero only for eligible, covered CBG-weeks "
        "with no assignable events. Weeks without verified coverage remain unobserved. Missing or unmatched "
        "incidents must never create a synthetic CBG or justify a zero. The regression target is the combined "
        "count of the four categories in the next calendar week for the same eligible CBG.",
        "## Recommendation and approvals",
        f"Prefer the **{preferred['vintage']} Census vintage** for review because it has the highest number "
        "of study target rows in CBGs overlapping its Austin place boundary, using matched target rows "
        "as the next criterion. Accept the 48 prefix only for verified vintage matches. Approve the vintage "
        "and boundary policy, including unmatched and cross-boundary records, before adopting a spatial universe. "
        "Approve the 90-day maturity rule, the availability cutoff used for lagged features, and the "
        "handling of calendar-date disagreements before building a panel.",
        "[CBG validation](../results/eda/cbg_vintage_validation.csv) · "
        "[Delay summary](../results/eda/reporting_delay_summary.csv) · "
        "[CBG missingness](../results/eda/cbg_missingness.csv)",
    ]
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--geography-dir", type=Path, default=GEOGRAPHY)
    args = parser.parse_args()
    target, counts, checks = read_incidents(args.input)
    assert len(target) == counts["study_target_rows"].sum()
    references, hashes = [], {}
    for vintage in FILES:
        crosswalk, vintage_hashes = geography(vintage, counts, args.geography_dir)
        references.append(crosswalk)
        hashes.update(vintage_hashes)
    validation = pd.concat(references, ignore_index=True)
    delay = delay_summary(target)
    missing = missingness(target, validation)
    assert (missing["temporal_target_rows"] ==
            missing[["valid_cbg_rows", "missing_cbg_rows", "unmatched_cbg_rows"]].sum(axis=1)).all()
    audit = make_report(args.input, validation, delay, missing, checks, hashes)
    eda = ROOT / "results" / "eda"
    eda.mkdir(parents=True, exist_ok=True)
    validation.to_csv(eda / "cbg_vintage_validation.csv", index=False)
    delay.to_csv(eda / "reporting_delay_summary.csv", index=False, float_format="%.6f")
    missing.to_csv(eda / "cbg_missingness.csv", index=False)
    report = ROOT / "reports" / "02_preprocessing_decisions.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(audit, encoding="utf-8")
    print(f"Audited {len(target):,} target rows against {len(FILES)} Census vintages.")


if __name__ == "__main__":
    main()
