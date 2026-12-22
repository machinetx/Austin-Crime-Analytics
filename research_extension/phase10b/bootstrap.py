"""复用 Phase 8A 配对周索引与 10A 引擎。主估计量先按周平均各种子损失。"""
from panel import O,R,pm,np,pd,CFG
from evaluate_b import seeds
INDICES=R/'phase8a/indices.npz'

def verify_indices():
    rng=np.random.default_rng(CFG['bootstrap_seed'])
    for b in CFG['blocks']:
        n=157
        starts=rng.integers(0,n-b+1,(CFG['draws'],(n+b-1)//b))
        ix=(starts[:,:,None]+np.arange(b)).reshape(5000,-1)[:,:n]
        np.testing.assert_array_equal(ix,np.load(INDICES)[str(b)])

def compare(raw,pairs):
    weekly={}
    comparisons=[]
    for k,g in raw.groupby('model'):
        singles=g[g.seed>=0].drop(columns=['model','estimate','seed'])
        weekly[k]=singles.groupby('week_start',as_index=False).mean()
        assert weekly[k].shape[0]==157 and weekly[k].n.eq(603).all()
        for s,u in g.groupby('seed'):
            weekly[f'{k}:{s}']=u.sort_values('week_start')
    for pair in pairs:
        a,b=pair.split('-')
        comparisons.append((pair,a,b))
        if seeds(a)==seeds(b)==[0]:continue
        for s in CFG['seeds']+[-1]:
            if s==-1 and not (a+':-1' in weekly or b+':-1' in weekly):continue
            comparisons.append((pair,a+':'+str(s if seeds(a)!=[0] else 0),
                                b+':'+str(s if seeds(b)!=[0] else 0)))
    metrics=('mean_nll','discrete_rps','abs_zero_gap')
    df=pm.paired_block_bootstrap(weekly,comparisons,INDICES,metrics=metrics)
    df['estimate']=np.select([df.model_a.str.contains(':-1')|df.model_b.str.contains(':-1'),
        df.model_a.str.contains(':')],['mixture','paired_seed'],default='main')
    df['relative_pct']=-100*df.delta/df.point_b
    df['primary']=(df.estimate=='main')&(df.comparison=='E-B')&(df.block==13)&(df.metric!='abs_zero_gap')
    df['practical_gain']=(df.relative_pct>=CFG['practical_relative_percent'])&(df.metric!='abs_zero_gap')
    df['stat_gain']=df.upper<0
    df['confirmatory_gain']=False
    gate=True
    for m in metrics[:2]:
        ix=df.primary&(df.metric==m)
        gate=gate and bool(df.loc[ix,'stat_gain'].item())
        df.loc[ix,'confirmatory_gain']=gate
    return df

def main():
    verify_indices()
    w=pd.read_csv(O/'weekly_scores.csv')
    df=compare(w,['E-B']+CFG['secondary'])
    df.to_csv(O/'bootstrap_results.csv',index=False)
    print(df[df.primary].to_string(index=False))

if __name__=='__main__':main()

