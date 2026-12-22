from pathlib import Path
import os,sys,time,json
O=Path(__file__).resolve().parent
R=O.parent
sys.path[:0]=[str(R/p) for p in ('phase9','phase10a','phase8a','phase8d','')]
os.environ.update(OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='6',MKL_NUM_THREADS='6',PYTHONDONTWRITEBYTECODE='1')
from config import pd,np,RAW,spec,P
import prob_metrics as pm
from nb_solver import nb2_loglik_elements
from scipy.special import gammaln,expit,xlogy
from scipy.optimize import minimize
T=['Theft','Burglary','Auto Theft','Robbery']
W=pd.date_range('2003-01-06','2019-12-30',freq='W-MON')
G=603
N=len(W)
start=W.get_loc('2004-01-05')
val=W.get_loc('2017-01-02')
assert N-val==157 and start==52
ids=pd.Index(np.load(R/'phase9/spatial_weights_p9.npz')['geoids'].astype(str))
lags=[1,2,4,8,13]
def save(rows,name):pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False)
def read(name):return pd.read_csv(O/(name+'.csv'))
def events():return pd.read_parquet(O/'events.parquet')
def groups(z):return np.digitize(z,[.25,.5,1,2])
def ready(H):return (H+13)//7
def historical(H,w):return max(0,w-ready(H)+1)
def tensor(e,by_day=False):
    shape=(N,G,4,7) if by_day else (N,G,4)
    return np.bincount(np.ravel_multi_index(tuple(e[x].values for x in (['w','g','j','dow'] if by_day else ['w','g','j'])),shape),minlength=np.prod(shape)).reshape(shape)
def mature(e,H):return e[(e.delay>=0)&(e.age<=H+6)]
def visible(e,t):return e[(e.delay>=0)&(e.r<t)]
def extract():
    cols=['Occurred Date','Report Date','Category Description','Census Block Group']
    parts=[]
    for x in pd.read_csv(RAW,usecols=cols,dtype='string',chunksize=100000,keep_default_na=False):
        o=pd.to_datetime(x[cols[0]],format='%m/%d/%Y',errors='coerce')
        r=pd.to_datetime(x[cols[1]],format='%m/%d/%Y',errors='coerce')
        ok=o.between(W[0],'2020-01-05')&(r<'2024-07-01')
        g='48'+x[cols[3]]
        z=ok&g.isin(ids)&x[cols[2]].isin(T)
        parts.append(pd.DataFrame(dict(o=o[z],r=r[z],geoid=g[z],crime=x.loc[z,cols[2]])))
    e=pd.concat(parts,ignore_index=True)
    e['w']=(e.o-W[0]).dt.days//7
    e['g']=ids.get_indexer(e.geoid)
    e['dow']=e.o.dt.weekday
    e['j']=pd.Categorical(e.crime,T).codes
    e['delay']=(e.r-e.o).dt.days
    e['negative']=e.delay<0
    e['age']=e.delay+e.dow
    # 只使用发生周开始前已报告且落在前52周的事件计算强度
    i=e[(~e.negative)&(e.age<364)]
    add=i.w+i.age//7+1
    diff=np.zeros((N+54,G),int)
    np.add.at(diff,(add,i.g),1)
    np.add.at(diff,(i.w+53,i.g),-1)
    intensity=diff.cumsum(0)[:N]/52
    e['bin']=groups(intensity[e.w,e.g])
    f=pd.read_parquet(P/spec.FILES[1],columns=['week_start','geoid','total_rolling_mean_52','eligible_a'],filters=[('week_start','>=',W[start]),('week_start','<=',W[-1])])
    f=f[f.eligible_a].sort_values(['week_start','geoid'])
    np.testing.assert_array_equal(intensity[start:].ravel().astype('float32'),f.total_rolling_mean_52.to_numpy('float32'))
    for H in (180,365):
        y=tensor(mature(e,H)).sum(2)
        a=pd.read_parquet(P/spec.FILES[2],columns=['week_start','geoid',f'target_count_{H}d'],filters=[('week_start','>=',W[start]),('week_start','<=',W[-1])])
        np.testing.assert_array_equal(y[start:].ravel(),a[a.geoid.isin(ids)].sort_values(['week_start','geoid'])[f'target_count_{H}d'])
    e.to_parquet(O/'events.parquet',index=False)
    np.save(O/'intensity.npy',intensity)
    print(len(e),e.negative.sum(),e.r.max())

def audit():
    p=R/'phase10b'
    scores=pd.read_csv(p/'model_metrics.csv',float_precision='round_trip').set_index('model')
    report=(p/'dynamic_nb_report.md').read_text('utf-8-sig')
    rows=[]
    for k in ['B','C','D','E3','E']:
        z=pd.read_parquet(p/'validation_predictions.parquet',filters=[('model','=',k),('seed','>=',0)])
        for seed,u in z.groupby('seed'):
            u=u.sort_values(['week_start','geoid'])
            if k=='B':ref=u
            for c in ['mu','y','geoid','week_start']:np.testing.assert_array_equal(u[c],ref[c])
            assert len(u)==94671
            mu=u.mu.values; a=u.alpha.values; y=u.y.values
            ll=-nb2_loglik_elements(y,mu,a)
            np.testing.assert_allclose(ll,u.nll,rtol=0,atol=1e-12)
            np.testing.assert_allclose(pm.zero_prob(mu,a),u.p0,atol=1e-12,rtol=0)
            if k in 'CD':
                from scipy.stats import nbinom
                np.testing.assert_allclose(ll,-nbinom.logpmf(y,1/a,1/(1+a*mu)),rtol=0,atol=1e-9)
                np.testing.assert_allclose(pm.discrete_cdf_sweep(y,mu,a,use_cuda=False)['rps'],u.rps,rtol=0,atol=1e-12)
            s=scores.loc[k]
            if isinstance(s,pd.DataFrame):s=s.iloc[0]
            line=f'|{k}|{s.mean_nll:.6f}|{s.discrete_rps:.6f}|'
            if k in 'BCD':assert line in report and abs(s.mean_nll-ll.mean())<1e-13
            rows.append(dict(model=k,seed=seed,n=len(u),mu_mean=mu.mean(),alpha_mean=a.mean(),n_alpha=len(np.unique(a)),
                mean_nll=ll.mean(),rps=u.rps.mean(),csv_seed_mean_nll=s.mean_nll,csv_seed_mean_rps=s.discrete_rps,rounded=line,report_match=line in report))
            if k=='C':ca=a;cl=ll
            if k=='D':print('D-C',ll.mean()-cl.mean(),np.mean(a==ca),np.mean(ll==cl))
    save(rows,'phase10b_audit')
    drift=pd.read_csv(p/'macro_shift.csv')
    print(drift.query("quarter=='2018Q4'")[['feature','mean_z','outside']])
    z=pd.read_csv(p/'quarterly_metrics.csv')
    save(z[(z.group=='2018Q4')&z.seed.isin([0,-2])],'phase10b_shift')
if __name__=='__main__':
    audit()
    extract()

