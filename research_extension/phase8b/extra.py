from common import *
from solvers import *
import xml.etree.ElementTree as ET
import scipy,matplotlib,subprocess
def stress():
    rng=np.random.default_rng(42);n=5000
    z=rng.normal(size=n);x=np.c_[np.ones(n),z];y=rng.poisson(np.exp(.2*z)).astype(float)
    w=np.ones(n);rows=[]
    for key,X,t,a in [('small',x,rng.poisson(.001*np.exp(.2*z)),w),('large',x,rng.poisson(1e5*np.exp(.2*z)),w),('correlated',np.c_[x,z+1e-4*rng.normal(size=n)],y,w),('rank',np.c_[x,z],y,w),('zero',x,y*0,w),('skew_weights',x,y,np.geomspace(1e-5,1e5,n)),('separation',np.c_[np.ones(4),[0,0,1,1]],np.array([1.,2,0,0]),np.ones(4))]:
        runs={'newton':solve(X,t,a),'irls':solve(X,t,a,'irls')}
        for d in ['cpu','cuda']:runs[d]=batch(*[torch.tensor(v,device=d,dtype=torch.float64) for v in (X,t,a[None])])[0]
        for name,r in runs.items():rows.append(dict(case=key,solver=name,**r))
    save(rows,'stress')
    print(pd.DataFrame(rows).pivot(index='case',columns='solver',values='reason'))
def more():
    e=pd.read_parquet(R/'events.parquet');e=e[e.week_start.ge('2017-01-02')&~e.negative]
    # 统一观察到发生后1095天，比较条件于该期限内已报的比例
    fixed=e[e.delay<=1095].copy();fixed['year']=fixed.week_start.dt.year
    out=[]
    for dim in ['crime','year']:
        for k,g in fixed.groupby(dim):
            out.append(dict(dim=dim,group=k,n=len(g),**{'day'+str(j):g.delay.le(j).mean() for j in (0,1,2,3,7,14,30,60,90,180,365)}))
    save(out,'common_horizon')
    print('max delay',e.nlargest(3,'delay')[['o','r','delay','crime']])
    print('zero positive',read('zero_probability').query("model=='poisson' and dim=='geoid'").gap.gt(0).sum())
    print(read('error_decomposition').query("model=='mse_corrected' and dim!='binary'")[['group','n','mae_part','mse_part','bias_part']].round(5).to_string(index=False))
    print(read('bootstrap_results').query("block==13 and ((model=='poisson' and metric in ['pearson','zero_gap']) or model=='MLP-XGB' or (metric in ['slope','intercept'] and model in ['xgboost','mse_corrected']))").round(6).to_string(index=False))
    print(read('dispersion_diagnostics').query("dim=='q10' and model=='poisson'")[['variance','expected_variance','pearson']].round(3))
    print(read('tail').query("threshold==10 and model=='mse_corrected'"))
    print(read('simulation_results').numerical.max())
    print(read('timing100').groupby('solver').total.median())
    print(read('solver_convergence')[['max_iterations','failed']].max())
    tests=[]
    for f in ['old','a','b']:
        for node in ET.parse(O/(f+'.xml')).iter('testcase'):
            issue=next((t for t in node if t.tag in ['error','failure','skipped']),None)
            tests.append(dict(stage=f,test=node.get('name'),seconds=node.get('time'),status='pass' if issue is None else issue.tag))
    save(tests,'test_results')
    assert len(tests)==86 and all(r['status']=='pass' for r in tests)
    print('CPU',os.environ.get('PROCESSOR_IDENTIFIER'),'scipy',scipy.__version__,'matplotlib',matplotlib.__version__)
if __name__=='__main__':stress();more()
