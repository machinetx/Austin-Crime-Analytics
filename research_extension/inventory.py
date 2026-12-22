from config import *
import hashlib,zipfile,struct,json,platform,importlib.metadata as md
def digest(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def profile(x):
    d=dict(rows=len(x),cols=len(x.columns),duplicates=int(x.duplicated().sum()),
           schema=json.dumps({k:[str(v.dtype),int(v.isna().sum())] for k,v in x.items()}))
    if 'week_start' in x:
        w=x.week_start
        d.update(first=w.min(),last=w.max(),weeks=w.nunique(),missing_weeks=len(pd.date_range(w.min(),w.max(),freq='7D'))-w.nunique())
    if 'geoid' in x:
        d.update(geoids=x.geoid.nunique(),invalid=int((~x.geoid.astype('string').str.fullmatch(r'48\d{10}',na=False)).sum()))
        keys=[k for k in ['geoid','week_start','scenario','maturity_days','model'] if k in x]
        d['duplicate_keys']=x.duplicated(keys).sum()
    return d
def boundary(f):
    # 按 DBF 字段描述符读取字符串，保留前导零
    with zipfile.ZipFile(f) as z:
        b=z.read(next(k for k in z.namelist() if k.endswith('.dbf')))
        print(f.name,z.read(next(k for k in z.namelist() if k.endswith('.prj'))))
        n,h,r=struct.unpack_from('<IHH',b,4)
        pos=1
        for i in range(32,h-1,32):
            width=b[i+16]
            if b[i:i+5]==b'GEOID':
                return [b[j+pos:j+pos+width].decode().strip() for j in range(h,h+n*r,r)]
            pos+=width
def main():
    print(platform.platform(),sys.version)
    print({x:md.version(x) for x in ['pytest','numpy','pandas','scipy','matplotlib','pyarrow','scikit-learn','torch','joblib','xgboost']})
    doc=(ROOT/'data/README.md').read_text(encoding='utf8')
    assets=[]
    for base in [ROOT,SRC]:
        for f in sorted(base.rglob('*')):
            if not f.is_file() or set(f.relative_to(base).parts)&{'.git','.r-env-cache','research_extension','__pycache__','.venv'}:continue
            d=dict(path=Path(os.path.relpath(f,ROOT)).as_posix(),bytes=f.stat().st_size)
            if f.suffix not in ['.joblib','.npy'] or 'poisson_main' in str(f):d['sha256']=digest(f)
            if f==RAW or f.name.startswith('tl_') and f.suffix=='.zip':
                print(f.name,'hash match',d['sha256'] in doc)
                assert d['sha256'] in doc
            if f.suffix=='.parquet':d.update(profile(pd.read_parquet(f)))
            elif f.suffix in ['.csv','.gz'] and f!=RAW:
                try:d.update(profile(pd.read_csv(f)))
                except Exception as e:d['error']=str(e)
            elif f==RAW:
                nulls=0;ids=[];hashes=[]
                for x in pd.read_csv(f,chunksize=100000,dtype='string'):
                    nulls+=x.isna().sum()
                    ids.extend(x['Incident Number'])
                    hashes.append(pd.util.hash_pandas_object(x,index=False))
                d.update(rows=len(ids),cols=len(x.columns),duplicate_keys=pd.Series(ids).duplicated().sum(),
                         duplicates=pd.concat(hashes).duplicated().sum(),schema=json.dumps({k:['string',int(v)] for k,v in nulls.items()}))
                print('raw',d)
            assets.append(d)
    save(assets,'asset_inventory')
    g=SRC/'data/geography'
    keys=boundary(g/'tl_2020_48_bg.zip')
    assert len(keys)==len(set(keys)) and '4805000' in boundary(g/'tl_2020_48_place.zip')
    panel=pd.read_parquet(P/'occurrence_panel.parquet')
    assert set(panel.geoid)<=set(keys)
    print('universe',len(keys),panel.geoid.nunique(),panel.eligible_a.sum(),panel.total_count.sum())
    a=pd.DataFrame(assets).set_index('path')
    print('script differences',[k for k in a.index if k.startswith('scripts/') and a.loc[k,'sha256']!=a.sha256.get('../犯罪时空分析/'+k)])
if __name__=='__main__':main()
