from pathlib import Path
import sys,time,json,os
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent))
from config import pd,np,RAW,P,spec
A=O.parent/'phase8a';R=O/'results';G=O/'figures'
for f in [R,G]:f.mkdir(exist_ok=True)
def save(x,k):pd.DataFrame(x).to_csv(R/(k+'.csv'),index=False)
def read(k):return pd.read_csv(R/(k+'.csv'))
def data():
    x=pd.read_parquet(A/'validation_predictions.parquet')
    keys=['week_start','geoid']
    assert x.groupby(keys).actual_count.nunique().eq(1).all()
    y=x.drop_duplicates(keys).set_index(keys).actual_count.sort_index()
    m=x.pivot(index=keys,columns='model',values='predicted_count').sort_index()
    assert len(y)==94671 and m.shape==(94671,5) and m.index.equals(y.index) and np.isfinite(m).all().all() and (m>=0).all().all()
    assert x.scenario.eq('A').all() and x.maturity_days.eq(180).all() and x.training_cutoff.le(x.forecast_origin).all()
    return y,m
def design(mu):return np.column_stack([np.ones(len(mu)),np.log(np.maximum(mu,1e-6))])
def weights():
    for k,i in np.load(A/'indices.npz').items():
        w=np.stack([np.bincount(j,minlength=157) for j in i]).astype(float)
        assert w.shape==(5000,157) and (w.sum(1)==157).all()
        yield int(k),w
def groups(z):
    return pd.cut(z,[-1,.25,.5,1,2,4,8,np.inf],right=False).astype(str)
def features(y):
    f=pd.read_parquet(P/spec.FILES[1],filters=[('week_start','>=',pd.Timestamp('2017-01-02')),('week_start','<=',pd.Timestamp('2019-12-30'))])
    f=f.set_index(['week_start','geoid']).loc[y.index]
    assert f.history_available_through_date.lt(f.index.get_level_values(0)).all()
    return f

