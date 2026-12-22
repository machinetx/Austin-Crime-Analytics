from base11 import *
import subprocess,xml.etree.ElementTree as ET
def verify():
    rc=subprocess.call([sys.executable,'-m','pytest','-q','--tb=short','-p','no:cacheprovider','--junitxml=regression/11a.xml','test_11a.py'],cwd=O)
    rows=[]
    for f in sorted((O/'regression').glob('*.xml')):
        for r in ET.parse(f).iter('testcase'):
            issue=next((k for k in r if k.tag in ['error','failure','skipped']),None)
            rows.append(dict(stage=f.stem,name=r.get('name'),classname=r.get('classname'),seconds=r.get('time'),status='passed' if issue is None else issue.tag))
    z=pd.DataFrame(rows)
    save(z,'test_results')
    print(z.groupby(['stage','status']).size(),flush=True)
    assert (z.stage!='11a').sum()==165
    assert z.status.eq('passed').all() and rc==0
if __name__=='__main__':verify()

