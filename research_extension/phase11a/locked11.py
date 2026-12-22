"""严格冻结普通监督训练和校准标签至 2016 年末。仅用于敏感性。"""
import downstream as ds
from downstream import *
from stats11 import compare
def freeze(H):
    z=get_params(H)
    fixed=z['2017Q3']
    assert H==180 and W[int(fixed['end'])-1]==pd.Timestamp('2016-12-26')
    for q,s in list(z.items()):
        if q>'2017Q3':
            # 当前可见强度仍使用真实时钟；季节系数、构成、先验和报告概率不再重估
            wk=s['wk']
            z[q]=dict(fixed,wk=wk,bins=s['bins'],p1=fixed['p0']*fixed['factor'][W[wk].month-1,None])
    return z
def main():
    ds.get_params=freeze
    h=histories(events())
    i=(val-start)*G
    u=matrix('F0').iloc[i:].reset_index(drop=True)
    g=pd.DataFrame(dict(geoid=np.tile(ids,157)))
    orig=pd.read_parquet(O/'downstream_predictions.parquet')
    pred=[];ws=[]
    for k in ['F0','F1','F2','F3','F4']:
        if k in ['F1','F2']:
            add=h[k].iloc[i:].reset_index(drop=True)
            v=spatial(pd.concat([g,add],axis=1))
            shifted=pd.concat([add[spec.HISTORY],v],axis=1)
            z=u.copy()
            z[shifted.columns]=shifted
            if k=='F2':fusion=pd.concat([u,shifted.add_prefix('eb_')],axis=1)
        elif k=='F0':z=u
        elif k=='F3':z=fusion
        else:z=pd.concat([fusion,h['unc'].iloc[i:].reset_index(drop=True)],axis=1)
        b=orig[orig.model==k].reset_index(drop=True).copy()
        prior=b.quarter<='2017Q3'
        np.testing.assert_array_equal(z[prior],matrix(k).iloc[i:].reset_index(drop=True)[prior])
        path=R/'phase9/runs/2017Q3/xgb_s1_m1/model.ubj' if k=='F0' else models/f'2017Q3_{k}.ubj'
        net=p9.xgboost.XGBRegressor(n_jobs=6)
        net.load_model(path)
        mask=b.quarter>='2017Q3'
        p=net.predict(z[mask])
        np.testing.assert_array_equal(p[:sum(b.quarter=='2017Q3')],b.loc[b.quarter=='2017Q3','predicted_count'])
        b.loc[mask,'predicted_count']=p.astype(float)
        b.loc[mask,'fit']=b.loc[mask,'fit'].min()
        pred.append(b)
        ws.append(weekly(b).assign(model=k))
    pd.concat(pred).to_parquet(O/'locked_predictions.parquet',index=False)
    w=pd.concat(ws)
    save([dict(model=k,**metrics(v)) for k,v in w.groupby('model')],'locked_metrics')
    rows=[]
    compare(w.assign(mse=w.sse/G,mae=w.sae/G,deviance=w.dev/G,bias=w.signed/G),
            [(k,'F0') for k in ['F1','F2','F3','F4']],['deviance','rmse','mae','bias'],'locked','next_week',180,rows)
    save(rows,'locked_bootstrap')
    print('locked complete')
if __name__=='__main__':main()

