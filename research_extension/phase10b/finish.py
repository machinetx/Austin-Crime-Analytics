"""训练完成后串行运行评分、图表和测试，保留 JUnit 明细。"""
import os,sys,subprocess,time,xml.etree.ElementTree as ET
from pathlib import Path
import csv
O=Path(__file__).resolve().parent
os.chdir(O)
os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',OPENBLAS_NUM_THREADS='6')
def execute(args,name):
    start=time.perf_counter()
    print(time.ctime(),args,flush=True)
    with open(name+'.log','w',encoding='utf8') as f:
        r=subprocess.run([sys.executable,'-u',*args.split()],stdout=f,stderr=subprocess.STDOUT)
    print('exit',r.returncode,'seconds',time.perf_counter()-start,flush=True)
    return r.returncode

def record():
    rows=[]
    for stage in ['75','8a','8b','8c','8d','9','10a','10b']:
        for t in ET.parse(O/'regression'/(stage+'.xml')).iter('testcase'):
            issue=next((v for v in t if v.tag in ('failure','error','skipped')),None)
            rows.append(['phase'+('7.5' if stage=='75' else stage),t.get('classname'),t.get('name'),t.get('time'),
                         'passed' if issue is None else issue.tag,'' if issue is None else issue.get('message')])
    with open('test_results.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['suite','classname','name','time_sec','status','message'])
        w.writerows(rows)
    print('tests',len(rows),'passed',sum(r[4]=='passed' for r in rows))
    assert len([r for r in rows if r[0]!='phase10b'])==129
if __name__=='__main__':
    if '--test' not in sys.argv:
        assert sum(1 for f in (O/'runs').glob('*/*.pt'))==600
        if '--resume' not in sys.argv:
            if execute('evaluate_b.py','evaluation'):sys.exit(1)
        if execute('bootstrap.py','bootstrap'):sys.exit(1)
        if execute('diagnostics.py','diagnostics'):sys.exit(1)
        if execute('figures.py','figures'):sys.exit(1)
    rc=execute('-m pytest -p no:cacheprovider -q --tb=short --junitxml=regression/10b.xml test_b10.py','tests')
    record()
    sys.exit(rc)


