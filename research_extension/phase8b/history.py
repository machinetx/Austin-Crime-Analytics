from pathlib import Path
import sys,runpy,pytest
O=Path(__file__).resolve().parent
a=O.parent/'phase8a'
sys.path[:0]=[str(a),str(O.parent)]
import train
train.O=O
original=pytest.main
def redirected(args):
    return original([s.replace('../test_',str(O.parent/'test_')) for s in args])
pytest.main=redirected
try:runpy.run_path(str(a/'regression.py'))
except SystemExit as e:assert e.code==0

