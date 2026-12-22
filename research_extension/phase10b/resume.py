"""每两个季度退出子进程释放 CUDA Graph 保留区；仅复用训练代码及配置哈希一致的检查点。"""
from pathlib import Path
import time,sys,subprocess,os
O=Path(__file__).resolve().parent
os.chdir(O)
if len(sys.argv)>1:
    import run
    old=run.folds
    run.folds=lambda d:(f for f in old(d) if f[0] in sys.argv[1:])
    run.main()
else:
    q=[f'{yr}Q{i}' for yr in range(2017,2020) for i in range(1,5)]
    start=time.perf_counter()
    for j in range(0,12,2):
        qs=[s for s in q[j:j+2] if len(list((O/'runs'/s).glob('*.pt')))!=50]
        if qs:subprocess.run([sys.executable,'-u',__file__,*qs],check=True)
    print('TRAINING FINISHED',time.ctime(),time.perf_counter()-start,flush=True)
    subprocess.run([sys.executable,'-u','finish.py'],check=True)

