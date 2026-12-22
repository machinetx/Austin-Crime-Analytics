from pathlib import Path
import pandas as pd, numpy as np, sys, importlib, os
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
SRC=Path(os.getenv("AUSTIN_SOURCE",ROOT.parent/"犯罪时空分析")).resolve()
R=SRC/"results"
P=R/"processed"
RAW=SRC/"Crime_Reports_20261203.csv"
sys.path.insert(0,str(ROOT/"scripts"))
mod=importlib.import_module
spec=mod("05_prepare_modeling_data")
spec.PROCESSED=P
EPS=1e-6
SEED=spec.SEED
def save(rows,name):
    pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
