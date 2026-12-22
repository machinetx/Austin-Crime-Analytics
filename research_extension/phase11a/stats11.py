"""整周配对移动块。RMSE 先重采样周 MSE 再开根号。"""
from base11 import *
def indices():
    rng=np.random.default_rng(42)
    saved=np.load(R/'phase8a/indices.npz')
    for b in [13,4,26]:
        starts=rng.integers(0,158-b,(5000,(156+b)//b))
        ix=(starts[:,:,None]+np.arange(b)).reshape(5000,-1)[:,:157]
        np.testing.assert_array_equal(ix,saved[str(b)])
        yield b,ix
def compare(z,pairs,fields,stage,field,H,rows):
    for b,ix in indices():
        cache={}
        for k,w in z.groupby('model'):
            w=w.sort_values('week_start')
            np.testing.assert_array_equal(pd.to_datetime(w.week_start),W[val:])
            for met in fields:
                v=w['mse' if met=='rmse' else met].values
                z0=v.mean();zn=v[ix].mean(1)
                if met=='rmse':z0=z0**.5;zn=zn**.5
                if met=='abs_bias':z0=abs(z0);zn=abs(zn)
                cache[k,met]=(z0,zn)
        for a,c in pairs:
            for met in fields:
                x,xx=cache[a,met];y,yy=cache[c,met]
                lo,hi=np.quantile(xx-yy,[.025,.975])
                pct=100*(y-x)/abs(y) if y and met!='bias' else np.nan
                main=(H==180 and ((stage=='nowcast' and field=='lag1' and a=='N3' and c=='N0' and met=='rmse') or
                    (stage=='forecast' and a=='F3' and c=='F0' and met in ['deviance','rmse'])))
                rows.append(dict(stage=stage,field=field,H=H,comparison=a+'-'+c,metric=met,block=b,draws=len(ix),
                    candidate=x,reference=y,delta=x-y,relative_gain_pct=pct,lower=lo,upper=hi,excludes_zero=lo>0 or hi<0,
                    practical_gain=pct>=.5 if met in ['rmse','mae','deviance'] else None,primary=main and b==13))
def main():
    rows=[]
    u=read('nowcast_weekly').rename(columns={'method':'model'})
    for (H,k),w in u.groupby(['H','field']):
        w=w.assign(abs_bias=w.bias)
        compare(w,[(a,b) for a,b in [('N1','N0'),('N2','N0'),('N3','N0'),('N3','N1'),('N3','N2'),('N4','N3')]],
            ['rmse','mae','bias','abs_bias'],'nowcast',k,H,rows)
    z=read('forecast_weekly')
    z=z.assign(mse=z.sse/G,mae=z.sae/G,deviance=z.dev/G,bias=z.signed/G,abs_bias=z.signed/G)
    compare(z,[(a,'F0') for a in ['F1','F2','F3','F4','Oracle']]+[('F2','F1'),('F3','F2'),('F4','F3')],
        ['deviance','rmse','mae','bias','abs_bias','hit5','hit10','hit20','lift5','lift10','lift20'],'forecast','next_week',180,rows)
    for r in rows:
        if r['metric'].startswith(('hit','lift')):r['relative_gain_pct']*=-1
    save(rows,'bootstrap_results')
    print(pd.DataFrame(rows).query('primary').to_string(index=False))
if __name__=='__main__':main()

