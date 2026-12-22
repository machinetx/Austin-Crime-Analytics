from config import *
from inventory import boundary,profile
import types,json
# 多边形运算不在本次重建范围。仅移除未安装的 GIS 导入，保留原始面板算法。
name='03_build_weekly_panel'
path=ROOT/'scripts'/(name+'.py')
panel=types.ModuleType(name)
panel.__file__=str(path)
sys.modules[name]=panel
exec(compile(path.read_text(encoding='utf8').replace('import geopandas as gpd',''),str(path),'exec'),vars(panel))
asof=mod('04_build_asof_features')
def universe():
    p=pd.read_parquet(P/spec.FILES[0])
    return p.loc[p.week_start.eq(p.week_start.min())].drop(columns=[*panel.COUNTS,'total_count','week_start','week_end','study_days','complete_week','coverage_proxy']).sort_values('geoid').reset_index(drop=True)
def main():
    events,occ,rep=panel.read_source(RAW)
    u=universe()
    keys=boundary(SRC/'data/geography/tl_2020_48_bg.zip')
    matched=events.geoid.isin(keys)
    print('dates',min(occ),max(occ),min(rep),max(rep),'target',len(events),'matched',matched.sum(),'missing',events.geoid.isna().sum())
    print('A/B',u.eligible_a.sum(),u.eligible_b.sum(),'coordinates missing',u.isna().sum().sum())
    idx=pd.Index(u.geoid)
    assigned,known=asof.event_coordinates(events,idx)
    print('assigned valid',len(assigned),len(known),'last continuous',asof.report_activity_horizon(rep,occ))
    print('post study active days',sum(day>panel.END for day in occ))
    p=panel.build_panel(events,u,panel.coverage_calendar(occ,rep))
    print('coverage',p.coverage_proxy.mean(),'A counts',p.loc[p.eligible_a,'total_count'].sum())
    f=asof.make_features(p,known,idx,rep)
    l=asof.make_labels(p,known,asof.report_activity_horizon(rep,occ))
    for x,file in zip([p,f,l],spec.FILES):
        old=pd.read_parquet(P/file)
        pd.testing.assert_frame_equal(x.sort_values(spec.KEY,ignore_index=True),old.sort_values(spec.KEY,ignore_index=True),check_dtype=False,check_exact=True,check_like=True)
        print('identical',file,len(x))
    # 用已验证的历史特征直接生成无参数基准的样本外预测
    d=spec.load_data()
    val=d.loc[d.week_start.between(spec.VALIDATION_START,spec.VALIDATION_STOP,inclusive='left')]
    assert val.usable_from_local.max()<=spec.TEST_START.tz_localize(spec.TZ)
    b=mod('06_train_baselines').BASELINES
    out=val[spec.KEY+['target','usable_from_local']].copy()
    for k,c in b.items():out[k]=val[c]
    out['zero_prediction']=0
    out['forecast_origin']=out.week_start.dt.tz_localize(spec.TZ)
    out.assign(scenario='A',maturity_days=180).to_parquet(OUT/'validation_baselines.parquet',index=False)
    print('validation',len(out),out.usable_from_local.max())
    print('event schema',events.dtypes,events.isna().sum(),events.duplicated().sum())
if __name__=='__main__':main()
