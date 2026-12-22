"""单季度门控、按模型/种子/阶段断点续跑；训练过程中不产生外层分数。"""
from panel import O,CFG,get_panel,folds,COLS,NEURAL,np,pd,json
from engine import dataset,fit,linear,grouped,torch
import time,sys,hashlib,psutil

runs=O/'runs'
def version():
    return hashlib.sha256(b''.join((O/k).read_bytes() for k in ['nb.py','panel.py','engine.py','config.json','run.py'])).hexdigest()
def save(path,result,meta):
    state,pred,info,trace=result
    info.update(meta,mean_alpha=pred[:,1].mean(),max_alpha=pred[:,1].max(),
                **dict(zip(['p10','p25','median','p75','p90'],np.quantile(pred[:,1],[.1,.25,.5,.75,.9]))),
                peak_rss_mib=psutil.Process().memory_info().peak_wset/2**20)
    torch.save(dict(state=state,pred=torch.tensor(pred),info=json.dumps(info),trace=trace),path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    return state,pred,info

def runfold(fold,seeds):
    q,b,a,tr,h,c=fold
    root=runs/q
    root.mkdir(parents=True,exist_ok=True)
    origin=str(b.forecast_origin_local.min())
    vals=torch.tensor(h.target.values,device='cuda',dtype=torch.float64)
    datasets={}
    def prepare(tag,u,v,cols,fix):
        if tag not in datasets:
            datasets[tag],sc=dataset(u,v,cols,fix)
            sc['ids']=sorted(map(str,u.geoid.unique()))
            torch.save(sc,root/(tag+'.scaler'))
        return datasets[tag]
    def single(k,seed,stage,fn,sc):
        path=root/f'{k}_{seed}_{stage}.pt'
        if path.exists():
            z=torch.load(path,map_location='cpu',weights_only=True)
            return z['state'],z['pred'].numpy(),json.loads(z['info'])
        result=fn()
        if stage=='fixed':
            np.testing.assert_array_equal(result[1][:,0],b.mu.values)
        print(time.strftime('%H:%M:%S'),q,k,seed,stage,round(result[2]['seconds'],3),flush=True)
        return save(path,result,dict(quarter=q,seed=seed,model=k,stage=stage,origin=origin,scaler=sc,
            last_usable=str((tr if stage=='select' else c if stage=='fixed' else a).usable_from_local.max()),
            val_latest=str(h.usable_from_local.max()) if stage=='select' else None,
            inner_origin=str(h.forecast_origin_local.min()) if stage=='select' else None))
    for k in ['C','D',*list(COLS)[:-1]]:
        data=prepare('D' if k=='C' else k,c,b,COLS.get(k,COLS['D']),True)
        for seed in ([0] if k in ['C','D'] else seeds):
            single(k,seed,'fixed',lambda:grouped(c,b) if k=='C' else linear(data) if k=='D' else
                   fit(data,k,seed,CFG['fixed_epochs'],CFG['fixed_lr']), 'D' if k=='C' else k)
    for seed in seeds:
        selected={}
        for stage,u,v in [('select',tr,h),('refit',a,b)]:
            data=prepare(stage,u,v,NEURAL,False)
            weights={}
            for k in 'FGHJI':
                warm={'I':'J','J':'F'}.get(k)
                budget={'J':CFG['freeze_epochs'],'I':CFG['tune_epochs']}.get(k,CFG['epochs'])
                lr={'J':CFG['fixed_lr'],'I':CFG['tune_lr']}.get(k,CFG['lr'])
                state,pred,info=single(k,seed,stage,lambda:fit(data,k,seed,selected.get(k,budget),lr,
                    vals if stage=='select' else None,weights.get(warm)),stage)
                if k=='J':np.testing.assert_array_equal(pred[:,0],poisson)
                if k=='F':poisson=pred[:,0]
                if k=='G':assert abs(state['raw'].item()+1.5)>1e-6
                weights[k]=state
                selected[k]=info['best_epoch']
        if q=='2017Q1' and seed==42 and not (O/'precision.csv').exists():
            # 同一内部训练集、随机种子与步数，仅更换似然精度
            rows=[]
            for prec in [torch.float32,torch.float64]:
                _,_,inf,_=fit(datasets['select'],'H',seed,2,CFG['lr'],vals,precision=prec)
                rows.append(dict(dtype=str(prec),**inf))
            pd.DataFrame(rows).to_csv(O/'precision.csv',index=False)
    return root

def collect():
    infos=[]
    traces=[]
    for p in sorted(runs.glob('*/*.pt')):
        z=torch.load(p,map_location='cpu',weights_only=True)
        meta=json.loads(z['info'])
        infos.append(meta)
        for t in z['trace']:traces.append({**{k:meta[k] for k in ('model','seed','quarter','stage')},**t})
    pd.DataFrame(infos).to_csv(O/'training_manifest.csv',index=False)
    pd.DataFrame(traces).to_csv(O/'trajectories.csv',index=False)

def main():
    start=time.perf_counter()
    runs.mkdir(exist_ok=True)
    tag=runs/'version.txt'
    if tag.exists():assert tag.read_text()==version(),'training code changed'
    else:tag.write_text(version())
    print(time.ctime(),version(),torch.__version__,torch.cuda.get_device_name(),flush=True)
    d=get_panel()
    d.loc[d.week_start>='2017-01-02',['week_start','geoid','target','mu','global_alpha','bin','total_rolling_mean_52',
        'total_rolling_std_52','zero52','s1_nbr_roll52','calendar_month','week_of_year_sin','week_of_year_cos',
        'forecast_origin_local','usable_from_local','history_available_through_date']].to_parquet(O/'validation_keys.parquet',index=False)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for fold in folds(d):
            if fold[0]=='2017Q1':
                root=runfold(fold,[42])
                assert len(list(root.glob('*.pt')))>=18
                print('PILOT PASS',time.ctime(),flush=True)
                if '--pilot' in sys.argv:break
            runfold(fold,CFG['seeds'])
            print('DONE',fold[0],time.perf_counter()-start,flush=True)
    collect()
    print('COMPLETE',time.ctime(),time.perf_counter()-start)
if __name__=='__main__':main()

