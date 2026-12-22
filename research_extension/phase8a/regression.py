from train import O,pd
import config,pytest,sys
# 旧测试只在隔离输出目录执行。原始记录在进入旧处理函数前按两种日期截断
config.OUT=O/'regression'
config.OUT.mkdir(exist_ok=True)
read=pd.read_csv
def limited(path,*args,**kw):
    result=read(path,*args,**kw)
    if str(path)!=str(config.RAW):return result
    def historical():
        with result as chunks:
            for x in chunks:
                keep=True
                for field in ['Occurred Date','Report Date']:
                    keep=keep & (pd.to_datetime(x[field],format='%m/%d/%Y',errors='coerce')<'2024-07-01')
                yield x.loc[keep]
    return historical()
pd.read_csv=limited
sys.exit(pytest.main(['-q','-p','no:cacheprovider','--tb=short','--junitxml=old.xml','../test_time.py','../test_deep.py']))
