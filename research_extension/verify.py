from config import *
import yaml,xml.etree.ElementTree as ET,json
protocol=yaml.safe_load((OUT/'experiment_protocol.yaml').read_text(encoding='utf8'))
assert protocol['seed']==SEED and protocol['epsilon_deviance_only']==EPS
results=[]
for t in ET.parse(OUT/'tests.xml').iter('testcase'):
    issue=next((v for v in t if v.tag in ['error','failure','skipped']),None)
    results.append(dict(test=t.get('name'),file=t.get('classname')+'.py',seconds=t.get('time'),
        status='passed' if issue is None else issue.tag,detail='' if issue is None else issue.text))
save(results,'leakage_test_results')
print(pd.DataFrame(results).status.value_counts())
s=pd.read_csv(OUT/'baseline_reproduction.csv').set_index('model')
assert set(s.index)==set(protocol['baselines'])
assert s.filter(like='delta').abs().max().max()<1e-12
print(s.loc['xgboost'])
a=pd.read_csv(OUT/'asset_inventory.csv')
for r in a[a.path.str.contains('processed/')].itertuples():
    print(r.path,[(k,v[1]) for k,v in json.loads(r.schema).items() if v[1]][:10])
for ext in ['.pt','.joblib','.log','.gpkg','.geojson','.shp']:
    print(ext,a.path.str.endswith(ext).sum())
print(a.path[a.path.str.contains('2017|2018|2019')].to_list()[:30])
assert pd.read_csv(OUT/'level_b.csv').outside.sum()==0
assert pd.read_csv(OUT/'model_alignment.csv')[['excluded','missing','target_mismatch']].sum().sum()==0
for f in ['macro.png','lift_macro.png']:
    from PIL import Image
    Image.open(OUT/f).verify()
assert all(r['status']=='passed' for r in results)
