"""按键核验 8A 面板、9 均值与 10A OOF，不执行旧主程序。"""
from pathlib import Path
import os,sys,json
O=Path(__file__).resolve().parent
R=O.parent
CFG=json.loads((O/'config.json').read_text('utf-8-sig'))
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='6',MKL_NUM_THREADS='6')
sys.path[:0]=[str(R/d) for d in ['phase9','phase10a','phase8d','phase8a','']]
import train_p9 as p9
from config import R as storage, spec
import numpy as np,pandas as pd
import prob_metrics as pm
from nb_solver import solve_alpha_profile
from train_d import EarlyStopper,scale_float64_centered
KEY=['week_start','geoid']
V=['total_rolling_std_'+str(k) for k in [4,13,52]]
L=['total_rolling_mean_'+str(k) for k in [4,13,52]]
S=p9.S1_COLS
M=p9.M1_COLS
BASE=['mu']+L+V+['zero52','week_of_year_sin','week_of_year_cos']
COLS={'E0':['mu'],'E1':['mu']+L,'E2':['mu']+V,'E3':BASE,'E4':BASE+S,'E':BASE+S+M,'D':BASE+S+M}
NEURAL=p9.S0_MLP_COLS+S+M

def get_panel():
    d=p9.p8a_train.load()
    assert d.week_start.min()==pd.Timestamp(CFG['start']) and d.week_start.max()==pd.Timestamp(CFG['validation'][1])
    weights,ids,_=p9.load_p9_weights()
    s=p9.build_s1_features(d,weights['W_dist_decay'],ids)
    m=p9.build_m1_features(d,ids)
    d=pd.concat([d,s,m],axis=1)
    d['geo']=ids.get_indexer(d.geoid)
    assert d.geo.min()==0
    # 只读取历史和验证范围内的序列行，按键定位，逐批核对
    path=storage/'deep_learning'
    ix=pd.read_parquet(path/'mlp_tabular.parquet',columns=KEY+['sequence_row'],filters=[
        ('week_start','>=',d.week_start.min()),('week_start','<=',d.week_start.max())])
    ix=d[KEY].merge(ix,on=KEY,how='left',validate='1:1').sequence_row
    seq=np.load(path/'cnn_asof_sequences.npy',mmap_mode='r')
    zero=[]
    for j in range(0,len(d),32768):
        x=seq[ix.iloc[j:j+32768].to_numpy()].sum(2)
        w=d.iloc[j:j+32768]
        np.testing.assert_allclose(x.mean(1),w[L[-1]],rtol=1e-7)
        np.testing.assert_allclose(x.std(1),w[V[-1]],rtol=1e-7)
        zero.append((x==0).mean(1))
    d['zero52']=np.concatenate(zero)
    d['bin']=np.digitize(d[L[-1]],pm.DEFAULT_INTENSITY_BINS)-1
    o=pd.read_parquet(R/'phase10a/results/xgb_historical_oof.parquet')
    assert len(o)==141102 and not o.duplicated(KEY).any()
    assert (o.last_train_usable_local<=o.fit_origin_local).all()
    assert (o.fit_origin_local<=o.week_start.dt.tz_localize(spec.TZ)).all()
    audit=[]
    for q,w in o.groupby('oof_quarter'):
        a=spec.training_rows(d,w.week_start.min())
        assert w.fit_origin_local.eq(w.week_start.min().tz_localize(spec.TZ)).all()
        assert w.n_train.eq(len(a)).all() and w.last_train_usable_local.eq(a.usable_from_local.max()).all()
        assert w.week_start.dt.to_period('Q').astype(str).eq(q).all()
        audit.append(dict(quarter=q,train_rows=len(a),latest=a.usable_from_local.max(),origin=w.fit_origin_local.min(),rows=len(w)))
    pd.DataFrame(audit).to_csv(O/'oof_audit.csv',index=False)
    d=d.merge(o[KEY+['mu_oof','y_true','usable_from_local']],on=KEY+['usable_from_local'],how='left',validate='1:1')
    mask=d.mu_oof.notna()
    assert mask.sum()==len(o) and d.target[mask].eq(d.y_true[mask]).all()
    val=d.week_start>=spec.VALIDATION_START
    def read(path,model):
        u=pd.read_parquet(R/path,filters=[('model','=',model)]).sort_values(KEY)
        for c in KEY+['actual_count']:
            np.testing.assert_array_equal(u[c].values,d.loc[val,'target' if c=='actual_count' else c].values)
        return u
    p=read('phase9/validation_predictions.parquet','xgb_s1_m1')
    b=read('phase10a/validation_predictions_p10a.parquet','xgb_global_nb_oof')
    for u in [p,read('phase10a/validation_predictions_p10a.parquet','xgb_poisson')]:
        np.testing.assert_array_equal(u.predicted_count.values,b.predicted_count.values)
    d['mu']=d.mu_oof
    d.loc[val,'mu']=p.predicted_count.to_numpy(float)
    d.loc[val,'global_alpha']=b.alpha.to_numpy(float)
    np.testing.assert_allclose(d.loc[val&mask,'mu'],d.loc[val&mask,'mu_oof'],rtol=0,atol=1e-5)
    assert val.sum()==94671 and d.geoid.nunique()==603
    return d

def folds(d):
    tab=pd.read_csv(R/'phase10a/xgb_alpha_oof_vs_insample.csv').set_index('quarter')
    for q,b,a,tr,h in p9.p8a_train.splits(d):
        c=a.tail(52*603).copy()
        c['mu']=c.mu_oof
        t=b.forecast_origin_local.min()
        assert c.mu.gt(0).all() and c.week_start.nunique()==52
        assert a.usable_from_local.max()<=t and h.usable_from_local.max()<=t
        assert tr.usable_from_local.max()<=h.forecast_origin_local.min()
        assert str(c.week_start.min().date())==tab.loc[q,'oof_52_start']
        assert str(c.week_start.max().date())==tab.loc[q,'oof_52_end']
        np.testing.assert_allclose(b.global_alpha,tab.loc[q,'alpha_oof_52w'],rtol=1e-12)
        yield q,b,a,tr,h,c

if __name__=='__main__':
    d=get_panel()
    for q,b,a,tr,h,c in folds(d):
        print(q,len(b),len(a),len(tr),len(c),c.usable_from_local.max(),flush=True)

