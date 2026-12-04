"""Audit the imported Austin crime reports and write aggregate diagnostics."""

import argparse
from collections import Counter
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
START, END = pd.Timestamp("2003-01-01"), pd.Timestamp("2024-06-30")
TARGETS = ("Theft", "Burglary", "Auto Theft", "Robbery")
SCOPES = ("Full extract", "Study period", "Study target rows")
CAT, OFF, CODE = "Category Description", "Highest Offense Description", "Highest Offense Code"
CBG, ID = "Census Block Group", "Incident Number"


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value).replace("|", r"\|") for value in values) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def rate(value, total):
    return f"{value:,} ({value / total:.2%})" if total else "0 (n/a)"


def package(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "unavailable"


def duplicates(parts):
    keys = pd.concat(parts, ignore_index=True)
    keys = keys.loc[keys[ID].ne("")]
    repeated = keys.loc[keys[ID].duplicated(keep=False)]
    groups = repeated.groupby(ID, sort=False)["fingerprint"]
    sizes, variants = groups.size(), groups.nunique()
    return {
        "Distinct nonblank IDs": len(keys) - len(repeated) + len(sizes),
        "Repeated IDs": len(sizes),
        "Rows under repeated IDs": len(repeated),
        "Rows beyond one per repeated ID": len(repeated) - len(sizes),
        "Repeated IDs with matching payloads only": int(variants.eq(1).sum()),
        "Repeated IDs with conflicting payloads": int(variants.gt(1).sum()),
        "Extra matching rows under repeated IDs": int((sizes - variants).sum()),
        "Maximum rows per repeated ID": int(sizes.max()) if len(sizes) else 0,
    }


class Audit:
    def __init__(self):
        self.totals = Counter()
        self.checks = Counter()
        self.missing = {scope: Counter() for scope in SCOPES}
        self.cbgs = {scope: set() for scope in SCOPES}
        self.formats = {scope: Counter() for scope in SCOPES}
        self.categories = {scope: Counter() for scope in SCOPES}
        self.ids = {scope: [] for scope in SCOPES}
        self.offenses = Counter()
        self.monthly = Counter()
        self.study_monthly = Counter()
        self.low, self.high = pd.Timestamp.max, pd.Timestamp.min

    def add(self, raw):
        data = raw.apply(lambda series: series.str.strip())
        date = pd.to_datetime(data["Occurred Date"], format="%m/%d/%Y", errors="coerce")
        timestamp = pd.to_datetime(data["Occurred Date Time"].str.replace(r"\s+", " ", regex=True),
                                   format="%m/%d/%Y %H:%M", errors="coerce")
        reported = pd.to_datetime(data["Report Date"], format="%m/%d/%Y", errors="coerce")
        study = date.between(START, END)
        target = study & data[CAT].isin(TARGETS)
        if date.notna().any():
            self.low, self.high = min(self.low, date.min()), max(self.high, date.max())
        for label, mask in {
            "On or before June 30, 2024": date.le(END),
            "Before January 2003": date.lt(START),
            "After June 30, 2024": date.gt(END),
            "Blank occurrence date": data["Occurred Date"].eq(""),
            "Unparseable nonblank occurrence date": date.isna() & data["Occurred Date"].ne(""),
            "Unparseable nonblank occurrence timestamp": timestamp.isna() & data["Occurred Date Time"].ne(""),
            "Occurrence date differs from timestamp date": date.notna() & timestamp.notna() & date.ne(timestamp.dt.normalize()),
            "Report date precedes occurrence date": reported.lt(date),
            "Study target rows reported after June 30, 2024": target & reported.gt(END),
            **{f"Surrounding whitespace in {col}": raw[col].ne(data[col]) for col in (ID, CBG, CAT)},
        }.items():
            self.checks[label] += int(mask.sum())
        month = date.dt.to_period("M")
        self.monthly.update(month.value_counts().to_dict())
        self.study_monthly.update(pd.DataFrame({"month": month[study], "category": data.loc[study, CAT]})
                                  .value_counts().to_dict())
        self.offenses.update(data.loc[study, [CAT, OFF, CODE]].value_counts().to_dict())
        keys = pd.DataFrame({ID: data[ID], "fingerprint": pd.util.hash_pandas_object(raw, index=False)})
        for scope, mask in zip(SCOPES, (slice(None), study, target)):
            subset = data.loc[mask]
            self.totals[scope] += len(subset)
            self.missing[scope].update(subset.eq("").sum().to_dict())
            present = subset.loc[subset[CBG].ne(""), CBG]
            self.cbgs[scope].update(present.unique())
            digits = present.str.fullmatch(r"[0-9]+")
            self.formats[scope].update({f"{n} ASCII digits": count
                                        for n, count in present[digits].str.len().value_counts().items()})
            self.formats[scope]["Other nonblank"] += int((~digits).sum())
            self.categories[scope].update(subset[CAT].value_counts().to_dict())
            self.ids[scope].append(keys.loc[mask].copy())

    def distributions(self, out):
        study = pd.period_range(START, END, freq="M")
        months = pd.period_range(min(min(self.monthly), study[0]), max(max(self.monthly), study[-1]), freq="M")
        frame = pd.DataFrame({"Full extract": [self.monthly[m] for m in months]}, index=months)
        study_totals = Counter()
        for (month, _), row in self.study_monthly.items():
            study_totals[month] += row
        frame["Study period"] = pd.Series([study_totals[m] for m in study], index=study, dtype="Int64")
        for category in TARGETS:
            frame[category] = pd.Series([self.study_monthly[m, category] for m in study], index=study, dtype="Int64")
        frame.index.name = "Occurrence month"
        annual = frame.groupby(frame.index.year).sum(min_count=1)
        annual.index.name = "Occurrence year"
        assert annual["Full extract"].sum() + self.checks["Blank occurrence date"] + self.checks["Unparseable nonblank occurrence date"] == self.totals[SCOPES[0]]
        assert annual["Study period"].sum() == self.totals[SCOPES[1]]
        assert annual[list(TARGETS)].sum().sum() == self.totals[SCOPES[2]]
        frame.to_csv(out / "monthly_counts.csv")
        annual.to_csv(out / "annual_counts.csv")
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
        annual[["Full extract", "Study period"]].astype(float).plot(ax=axes[0], marker="o", markersize=3)
        axes[0].set(title="Annual incident rows by occurrence year", ylabel="Rows")
        frame.loc[study, list(TARGETS)].astype(float).plot(ax=axes[1])
        axes[1].set(title="Monthly study-period rows by recorded target category", ylabel="Rows")
        for axis in axes:
            axis.grid(axis="y", alpha=0.25)
        fig.savefig(out / "occurrence_distributions.png", dpi=160)
        plt.close(fig)
        return annual

    def offense_tables(self):
        profiles = {cat: Counter() for cat in (*TARGETS, "")}
        for (cat, description, code), count in self.offenses.items():
            if cat in profiles:
                profiles[cat][description, code] += count
        overlaps = []
        for cat in TARGETS:
            pairs = {pair for pair in profiles[cat] if all(pair)}
            descriptions = {description for description, _ in pairs}
            codes = {code for _, code in pairs}
            blank = profiles[""]
            overlaps.append((cat,
                             sum(n for (desc, _), n in blank.items() if desc in descriptions),
                             sum(n for (_, code), n in blank.items() if code in codes),
                             sum(n for pair, n in blank.items() if pair in pairs)))
        return [
            table(["Recorded label", "Most frequent highest offense descriptions", "Code", "Study rows"], [
                (cat or "(blank)", desc or "(blank)", code or "(blank)", f"{count:,}")
                for cat, counts in profiles.items() for (desc, code), count in counts.most_common(8)
            ]),
            table(["Target label", "Blank rows sharing description", "Sharing code", "Sharing both as a pair"],
                  [(cat, *(f"{n:,}" for n in counts)) for cat, *counts in overlaps]),
        ]

    def report(self, source, digest, annual):
        full, study, target = SCOPES
        assert self.checks["On or before June 30, 2024"] == self.totals[study] + self.checks["Before January 2003"]
        assert all(sum(self.formats[s].values()) + self.missing[s][CBG] == self.totals[s] for s in SCOPES)
        dup = {scope: duplicates(self.ids[scope]) for scope in SCOPES}
        sections = [
            "# Austin crime reports data audit",
            "## Workspace and source",
            "The PyCharm workspace is shared with coursework and other projects. Initial inspection found "
            "the Austin project in 犯罪时空分析/ with a single imported CSV. The audit adds scripts/, reports/, "
            "and results/eda/ inside that folder and reads the local CSV directly.",
            table(["Item", "Value"], [
                ("Input", source.relative_to(ROOT.parent).as_posix() if source.is_relative_to(ROOT.parent) else source),
                ("Bytes", f"{source.stat().st_size:,}"), ("SHA-256", digest),
                ("Rows", f"{self.totals[full]:,}"), ("Columns", len(self.missing[full])),
                ("Python", sys.version.split()[0]), ("Interpreter", sys.executable), ("Environment prefix", sys.prefix),
                *[(name, package(name)) for name in ("pandas", "numpy", "matplotlib", "scikit-learn", "xgboost", "torch")],
            ]),
            "The filename suffix 20261203 suggests a December 3, 2026 extraction. The actual extraction time and "
            "historical as-of state are unverified. The study window filters occurrence dates in this extract.",
            "From the Austin project folder, run **python scripts/01_data_audit.py**. "
            "Use **--input** to select a CSV explicitly. The audit uses deterministic counts and a fixed NumPy seed.",
            "## Occurrence dates and study scope",
            f"Parsed occurrence dates span **{self.low.date()} through {self.high.date()}**. "
            f"The inclusive January 2003 through June 30, 2024 study window contains **{self.totals[study]:,} rows**, "
            f"including **{self.totals[target]:,}** with a recorded target label. All figures count source rows.",
            table(["Date or source check", "Rows"], [(key, f"{n:,}") for key, n in self.checks.items()]),
            "The audit parses Occurred Date as MM/DD/YYYY and compares its calendar date with Occurred Date Time. "
            "Date-based counts exclude unparseable and blank dates. Report-date comparisons use usable dates on both sides.",
            "## Schema and missingness",
            "CSV has no declared column types. Pandas reads all columns as strings to retain codes and IDs. "
            "Date fields used in checks are also parsed as separate datetime series. Blank and whitespace-only values "
            "count as missing. Each percentage uses all rows in its scope.",
            table(["Source column", "Ingest dtype", *SCOPES], [
                (col, "string", *[rate(self.missing[s][col], self.totals[s]) for s in SCOPES])
                for col in self.missing[full]
            ]),
            "## Category and highest offense",
            "The provisional audit rule counts exact Category Description labels after trimming surrounding whitespace. "
            "Blank categories remain unassigned. Highest Offense Description and Highest Offense Code are audited below.",
            table(["Recorded category", *SCOPES[:2], "% of study target rows"], [
                (cat or "(blank)", f"{self.categories[full][cat]:,}", f"{self.categories[study][cat]:,}",
                 f"{self.categories[study][cat] / self.totals[target]:.2%}" if cat in TARGETS and self.totals[target] else "—")
                for cat in sorted(set(TARGETS) | self.categories[full].keys(), key=lambda cat: (cat not in TARGETS, cat))
            ]),
            *self.offense_tables(),
            "Overlap counts may share rows across target categories. Matching a label or code does not establish a "
            "mapping. The highest-offense field gives limited visibility into secondary offenses within a report.",
            "## Census Block Group coverage",
            "A full Census block group GEOID has 12 digits. The 12-digit and 10-digit checks below measure "
            "format only. Geographic validity, vintage and the meaning of shorter identifiers remain unresolved. "
            "Distinct values use nonblank trimmed strings without adding prefixes or padding. "
            "[Census Bureau GEOID definitions](https://www.census.gov/programs-surveys/geography/guidance/geo-identifiers.html)",
            "Austin documents state-prefix omission in a related APD NIBRS dataset. This is a candidate explanation "
            "for the local 10-digit values. The local export and its vintage still need confirmation against a "
            "geographic reference before converting identifiers. "
            "[Austin NIBRS metadata](https://data.austintexas.gov/Public-Safety/NIBRS-Group-A-Offense-Crimes/i7fg-wrk5)",
            table(["CBG metric", *SCOPES], [
                ("Distinct nonblank source strings", *[f"{len(self.cbgs[s]):,}" for s in SCOPES]),
                ("Nonblank rows", *[rate(self.totals[s] - self.missing[s][CBG], self.totals[s]) for s in SCOPES]),
                *[(fmt, *[rate(self.formats[s][fmt], self.totals[s]) for s in SCOPES])
                  for fmt in sorted(set(self.formats[full]) | {"10 ASCII digits", "12 ASCII digits"})],
            ]),
            "## Duplicate incident identifiers",
            "The scan checks trimmed nonblank IDs across chunk boundaries. Payload comparisons use a 64-bit hash "
            "of all raw fields. All rows are retained.",
            table(["Metric", *SCOPES], [(key, *[f"{dup[s][key]:,}" for s in SCOPES]) for key in dup[full]]),
            "## Annual and monthly occurrence counts",
            "The full-extract columns count records with usable occurrence dates. The study columns end in June 2024. "
            "Blank cells mark periods outside the study window. Zero counts reflect observed row counts only.",
            "[Monthly counts](../results/eda/monthly_counts.csv) · [Annual counts](../results/eda/annual_counts.csv) · "
            "[Diagnostic figure](../results/eda/occurrence_distributions.png)",
            table(["Year", *annual.columns], [
                (year, *[f"{int(value):,}" if pd.notna(value) else "—" for value in values])
                for year, values in zip(annual.index, annual.itertuples(index=False, name=None))
            ]),
            "## Data quality implications",
            f"- The study has {self.categories[study]['']:,} blank category rows. The offense overlap tables help "
            "evaluate whether a broader target definition is supportable.\n"
            f"- CBG is missing for {rate(self.missing[target][CBG], self.totals[target])} of study target rows. "
            "Geocoded coverage can vary by time and category.\n"
            f"- There are {self.checks['Report date precedes occurrence date']:,} reversed date pairs in the extract "
            f"and {self.checks['Study target rows reported after June 30, 2024']:,} study target rows reported after "
            "the cutoff. Occurrence-based backtests can overstate the data available at forecast time.\n"
            "- Clearance and other fields that can be updated after the event require an availability rule before use.",
            "## Decisions before preprocessing",
            "1. Approve the four exact labels as the target definition or provide an authoritative offense mapping. "
            "Check whether classification coverage changes over time.\n"
            "2. Confirm the CBG encoding, Census vintage, authoritative Austin boundaries and treatment of unresolved IDs.\n"
            "3. Confirm the counting unit and rules for blank or repeated IDs, date anomalies and late reports. "
            "Use availability as of prediction time when creating lagged features.\n"
            "4. Approve the week boundary, handling of partial weeks and CBG universe before zero-filling weeks.",
            "The next stage is to implement the approved filters and mappings, reconcile counts at every step, "
            "and build a CBG-week panel with the following week's combined count as the regression target.",
        ]
        return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "Crime_Reports_20261203.csv")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    args = parser.parse_args()
    source = args.input.resolve()
    np.random.seed(42)
    with source.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    audit = Audit()
    for chunk in pd.read_csv(source, encoding="utf-8-sig", dtype="string",
                             keep_default_na=False, chunksize=args.chunk_size):
        audit.add(chunk)
    if not audit.monthly:
        raise ValueError("No usable occurrence dates in the CSV.")
    out = ROOT / "results" / "eda"
    out.mkdir(parents=True, exist_ok=True)
    annual = audit.distributions(out)
    report = ROOT / "reports" / "01_data_audit.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(audit.report(source, digest, annual), encoding="utf-8")
    print(f"Audited {audit.totals[SCOPES[0]]:,} rows. Wrote {report.name} and EDA diagnostics.")


if __name__ == "__main__":
    main()
