from common import *
from solvers import *
import statsmodels.api as sm,psutil,platform,threading
from threadpoolctl import threadpool_limits,threadpool_info
torch.set_num_threads(4)
def tensors(X,y,w,d):
    return [torch.as_tensor(i,dtype=torch.float64,device=d) for i in (X,y,w)]
def pack(r):
    return dict(r,beta=json.dumps(r['beta'].tolist()))
def accuracy():
    rows=[]
    for n in [1000,10000,100000]:
        for p in [2,5,10]:
            for seed in [42,71]:
                rng=np.random.default_rng(seed)
                X=rng.normal(size=(n,p));X[:,0]=1;b=np.linspace(-.25,.25,p)
                y=rng.poisson(np.exp(X@b)).astype(float)
                ref=solve(X,y,method='reference')
                for name,r in [('reference',ref),('numpy',solve(X,y,method='irls'))]+[(d,batch(*tensors(X,y,np.ones((1,n)),d))[0]) for d in ['cpu','cuda']]:
                    rows.append(dict(n=n,p=p,seed=seed,solver=name,true=json.dumps(b.tolist()),bias=(r['beta']-b).mean(),rmse=np.mean((r['beta']-b)**2)**.5,
                      numerical=max(abs(r['beta']-ref['beta'])),ll_error=abs(r['ll']-ref['ll']),**pack(r)))
    save(rows,'simulation_results')
    assert all(r['converged'] and r['numerical']<1e-7 for r in rows)
def benchmark(X,y,w):
    rows=[];proc=psutil.Process()
    for n in [1,10,100,500,1000]:
        file=R/f'timing{n}.csv'
        if file.exists():continue
        ww=w[:n];local=[]
        for name in ['reference','numpy','cpu','cuda']:
            if name=='reference' and n>100:continue
            for rep in range(3):
                mem=[proc.memory_info().rss];stop=threading.Event()
                def sample():
                    while not stop.wait(.01):mem.append(proc.memory_info().rss)
                watcher=threading.Thread(target=sample);watcher.start()
                torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter()
                if name in ['cpu','cuda']:
                    xx,yy,aa=tensors(X,y,ww,name);sync(name)
                transfer=time.perf_counter()-t
                t=time.perf_counter()
                if name in ['cpu','cuda']:
                    out=[]
                    for z in aa.split(64):out+=batch(xx,yy,z.repeat_interleave(603,dim=1))
                    sync(name)
                else:out=[solve(X,y,j.repeat(603),method=name) for j in ww]
                runtime=time.perf_counter()-t
                stop.set();watcher.join()
                b=np.stack([r['beta'] for r in out]);ll=np.array([r['ll'] for r in out])
                if name==('reference' if n<=100 else 'numpy') and rep==0:ref=b;rl=ll
                local.append(dict(size=n,solver=name,rep=rep,seconds=runtime,transfer=transfer,total=runtime+transfer,
                    rss=max(mem)/2**20,gpu=torch.cuda.max_memory_allocated()/2**20 if name=='cuda' else 0,
                    iterations=np.mean([r['iterations'] for r in out]),rate=np.mean([r['converged'] for r in out]),
                    error=abs(b-ref).max(),ll_error=abs(ll-rl).max()))
            print('timing',n,name,runtime,flush=True)
        save(local,file.stem)
    raw=pd.concat([read('timing'+str(n)) for n in [1,10,100,500,1000]])
    save(raw,'benchmark_repeats')
    for n,g in raw.groupby('size'):
        for name,h in g.groupby('solver'):
            r=h.median(numeric_only=True).to_dict()
            rows.append(dict(r,solver=name,spread=h.total.std(),per_fit=r['total']/n,throughput=n/r['total'],peak_rss=h.rss.max(),peak_gpu=h.gpu.max(),
               reference_speedup=g[g.solver=='reference'].total.median()/r['total'],numpy_speedup=g[g.solver=='numpy'].total.median()/r['total']))
    save(rows,'solver_benchmark')
def formal(y,m):
    checks=[];rng=np.random.default_rng(42)
    for name in m:
        X=design(m[name].values)
        for block,w in weights():
            path=R/f'fits_{name}_{block}.parquet'
            if not path.exists():
                start=time.perf_counter()
                xx,yy,aa=tensors(X,y,w,'cuda')
                rows=[]
                for z in aa.split(96):
                    # 每个周频数映射到该周603条原始预测，不压缩线性预测子
                    for r in batch(xx,yy,z.repeat_interleave(603,dim=1)):
                        b=r.pop('beta')
                        rows.append(dict(r,intercept=b[0],slope=b[1]))
                frame=pd.DataFrame(rows)
                frame['total_seconds']=time.perf_counter()-start
                frame.to_parquet(path,index=False)
                print(name,block,frame.converged.mean(),frame.total_seconds.iloc[0],flush=True)
            frame=pd.read_parquet(path)
            assert len(frame)==5000
            for j in rng.choice(5000,2,replace=False):
                ref=solve(X,y,w[j].repeat(603),method='reference')
                row=frame.iloc[j]
                checks.append(dict(model=name,block=block,draw=j,error=max(abs(ref['beta']-[row.intercept,row.slope])),ll_error=abs(ref['ll']-row.ll),ok=ref['converged'] and row.converged))
        r=solve(X,y,method='irls');ref=solve(X,y,method='reference')
        checks.append(dict(model=name,block=0,draw=-1,error=max(abs(ref['beta']-r['beta'])),ll_error=abs(ref['ll']-r['ll']),ok=ref['converged'] and r['converged'],**pack(r)))
    save(checks,'solver_accuracy')
if __name__=='__main__':
    y,m=data();y=y.to_numpy(float)
    with threadpool_limits(4):
        (R/'environment.json').write_text(json.dumps(dict(python=sys.version,cpu=platform.processor(),gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,statsmodels=sm.__version__,numpy=np.__version__,pandas=pd.__version__,threads=threadpool_info(),seed=42,chunk=96),indent=2))
        if not (R/'simulation_results.csv').exists():accuracy()
        X=design(m.poisson.values);w=next(weights())[1]
        for d in ['cpu','cuda']:batch(*tensors(X,y,w[:10].repeat(603,axis=1),d))
        formal(y,m)
        benchmark(X,y,w)
