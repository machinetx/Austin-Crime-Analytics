from common import *
import re
# 只比较历史 cohort 内日期与更细时间字段的日期部分，不推断事后修订原因
e=pd.read_parquet(R/'events.parquet')
ids=set(e.geoid)
parts=[]
for x in pd.read_csv(RAW,usecols=['Occurred Date','Report Date','Occurred Date Time','Report Date Time','Category Description','Census Block Group'],dtype='string',keep_default_na=False,chunksize=100000):
    o=pd.to_datetime(x['Occurred Date'],format='%m/%d/%Y',errors='coerce')
    r=pd.to_datetime(x['Report Date'],format='%m/%d/%Y',errors='coerce')
    mask=o.between('2017-01-02','2020-01-05')&(r<'2024-07-01')&x['Category Description'].isin(e.crime.unique())&('48'+x['Census Block Group']).isin(ids)
    z=pd.DataFrame({'long':(r[mask]-o[mask]).dt.days>365})
    for name,dates in [('Occurred',o),('Report',r)]:
        raw=x.loc[mask,name+' Date Time']
        fine=pd.to_datetime(raw.str.extract(r'(\d{1,2}/\d{1,2}/\d{4})',expand=False),format='%m/%d/%Y',errors='coerce')
        z[name+'_unparsed']=fine.isna()
        z[name+'_mismatch']=fine.notna()&fine.ne(dates[mask])
        z[name+'_time_present']=raw.str.contains(r'\d+:\d+')
        z[name+'_tz_marker']=raw.str.contains(r'(?:Z|[+-]\d\d:?\d\d|CST|CDT)$')
    parts.append(z)
z=pd.concat(parts)
assert len(z)==read('reporting_delay').n.iloc[0]
s=z.groupby('long').sum();s['n']=z.groupby('long').size()
save(s.reset_index(),'date_checks');print(s.to_string())
# 使用共同的 1095 日观察上限，补充按发生年份/季度的结果
from delay import describe
v=e[e.week_start.ge('2017-01-02')]
save([dict(dim=k,group=str(j),**describe(g)) for k,var in [('year',v.o.dt.year),('quarter',v.o.dt.to_period('Q'))] for j,g in v.groupby(var)],'occurrence_cohorts')
print('negative (history included)',e.negative.sum())
print(read('common_horizon').to_string(index=False))
print(read('bootstrap_results').query("model=='poisson' and metric in ['pearson','zero_gap']").to_string(index=False))
print(read('solver_convergence').to_string(index=False))
print(read('tail').query("threshold==10 and model=='mse_corrected'").to_string(index=False))
