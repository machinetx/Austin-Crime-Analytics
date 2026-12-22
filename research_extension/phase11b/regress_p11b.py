"""Phase 11B Isolated Full Regression Runner (all 11 test files across 10 stages, zero historical modification).

Runs stages: 75 (test_deep.py + test_time.py), 8a, 8b, 8c, 8d, 9, 10a, 10b, 11a, 11b
in isolated subprocesses, redirecting any legacy CSV writes to phase11b/regression/ and
enforcing dual-date < 2024-07-01 holdout quarantine on raw CSV reads.
Aggregates JUnit XMLs into phase11b/test_results.csv.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import pandas as pd

O = pathlib.Path(__file__).resolve().parent
R = O.parent
REG = O / "regression"
REG.mkdir(exist_ok=True)

STAGES = ["75", "8a", "8b", "8c", "8d", "9", "10a", "10b", "11a", "11b"]

os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    OMP_NUM_THREADS="6",
    OPENBLAS_NUM_THREADS="6",
    MKL_NUM_THREADS="6",
)


def run_single_stage(stage: str) -> int:
    folder = R if stage == "75" else R / ("phase" + stage)
    sys.path[:0] = [str(folder), str(R)]
    import config
    import pytest

    config.OUT = REG
    config.OUT.mkdir(exist_ok=True)

    # Dual-date quarantine wrapper for raw CSV reads
    orig_read_csv = pd.read_csv

    def limited(path, *a, **kw):
        result = orig_read_csv(path, *a, **kw)
        if str(path) != str(config.RAW):
            return result

        def historical():
            with result as chunks:
                for x in chunks:
                    keep = True
                    for field in ["Occurred Date", "Report Date"]:
                        keep = keep & (pd.to_datetime(x[field], format="%m/%d/%Y", errors="coerce") < "2024-07-01")
                    yield x.loc[keep]

        return historical()

    pd.read_csv = limited

    # Redirect any legacy writes to historical phase folders into phase11b/regression/
    orig_to_csv = pd.DataFrame.to_csv

    def redirect(self, path=None, *args, **kw):
        if isinstance(path, (pathlib.Path, str)):
            p = pathlib.Path(path)
            if p.parent != O and p.parent != REG and str(p).startswith(str(R)):
                path = REG / p.name
        return orig_to_csv(self, path, *args, **kw)

    pd.DataFrame.to_csv = redirect

    test_files = sorted(map(str, folder.glob("test*.py")))
    assert len(test_files) > 0, f"No test files found for stage {stage} in {folder}"
    return int(
        pytest.main(
            [
                "-q",
                "-p",
                "no:cacheprovider",
                "--tb=short",
                f"--junitxml={REG / (stage + '.xml')}",
                *test_files,
            ]
        )
    )


def main():
    if len(sys.argv) == 2:
        sys.exit(run_single_stage(sys.argv[1]))

    t0 = time.perf_counter()
    rc_map = {}
    for stage in STAGES:
        print(f"[{time.strftime('%H:%M:%S')}] Running stage {stage}...", flush=True)
        rc = subprocess.call([sys.executable, __file__, stage], cwd=O)
        rc_map[stage] = rc
        print(f"  stage {stage} exit={rc}", flush=True)

    rows = []
    for stage in STAGES:
        xml_path = REG / f"{stage}.xml"
        if not xml_path.exists():
            continue
        for tc in ET.parse(xml_path).iter("testcase"):
            issue = next((k for k in tc if k.tag in ["error", "failure", "skipped"]), None)
            rows.append(
                dict(
                    stage=stage,
                    name=tc.get("name"),
                    classname=tc.get("classname"),
                    seconds=float(tc.get("time", 0.0)),
                    status="passed" if issue is None else issue.tag,
                )
            )

    df = pd.DataFrame(rows)
    df.to_csv(O / "test_results.csv", index=False)
    print("\n=== Full Regression Summary ===")
    print(df.groupby(["stage", "status"]).size().to_string())
    print(f"Total tests: {len(df)}, passed: {(df['status'] == 'passed').sum()}, time: {time.perf_counter() - t0:.1f}s")
    assert all(rc == 0 for rc in rc_map.values()), f"Non-zero exit codes: {rc_map}"
    assert (df["status"] == "passed").all()


if __name__ == "__main__":
    main()
