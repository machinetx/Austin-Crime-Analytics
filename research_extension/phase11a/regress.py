"""各阶段独立运行，旧 CSV 入口沿用 8A 双日期隔离。"""
import os, sys, subprocess, pathlib, time
O=pathlib.Path(__file__).resolve().parent
R=O.parent
os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='6',MKL_NUM_THREADS='6')
if len(sys.argv)==1:
    for stage in ['75','8a','8b','8c','8d','9','10a','10b']:
        print(time.ctime(),stage,flush=True)
        print('exit',subprocess.call([sys.executable,__file__,stage],cwd=O),flush=True)
else:
    stage=sys.argv[1]
    folder=R if stage=='75' else R/('phase'+stage)
    sys.path[:0]=[str(folder),str(R)]
    import config,pytest,pandas as pd
    config.OUT=O/'regression'
    config.OUT.mkdir(exist_ok=True)
    read=pd.read_csv
    def limited(path,*a,**kw):
        result=read(path,*a,**kw)
        if str(path)!=str(config.RAW):return result
        def historical():
            with result as chunks:
                for x in chunks:
                    keep=True
                    for field in ['Occurred Date','Report Date']:
                        keep=keep & (pd.to_datetime(x[field],format='%m/%d/%Y',errors='coerce')<'2024-07-01')
                    yield x.loc[keep]
        return historical()
    pd.read_csv=limited
    original=pd.DataFrame.to_csv
    def redirect(self,path=None,*args,**kw):
        if isinstance(path,pathlib.Path) and path.parent==R/'phase10b':path=config.OUT/path.name
        return original(self,path,*args,**kw)
    pd.DataFrame.to_csv=redirect
    sys.exit(pytest.main(['-q','-p','no:cacheprovider','--tb=short',f'--junitxml=regression/{stage}.xml',*map(str,folder.glob('test*.py'))]))


