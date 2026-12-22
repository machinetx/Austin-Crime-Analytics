from config import *
import torch,pytest,tempfile
from unittest.mock import patch
dl=mod('12_prepare_dl_data')
torch.set_num_threads(4)
def test_sequences():
    # 从 CSV 重放所有报告到达事件，临时序列与原存档逐批比对
    d=spec.load_data()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp,patch.object(spec,'ROOT',SRC):
        path=Path(tmp)/'check.npy'
        dl.write_sequences(d,pd.Index(sorted(d.geoid.unique())),path)
        new=np.load(path,mmap_mode='r')
        old=np.load(R/'deep_learning/cnn_asof_sequences.npy',mmap_mode='r')
        assert old.shape==new.shape
        for i in range(0,len(new),8192):np.testing.assert_array_equal(old[i:i+8192],new[i:i+8192])
        del new,old
@pytest.mark.parametrize('arch',['cnn','mlp'])
def test_deep_scaler(arch):
    module=mod('13_train_mlp')
    # 原拟合记录使用 CUDA，按原设备和归约路径复核，不放宽误差界限
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.use_deterministic_algorithms(True)
    ds=module.Dataset(arch,device,directory=R/'deep_learning')
    train=spec.training_rows(ds.rows,spec.TEST_START)
    center,scale=ds.scaler(ds.indexes(train.index))
    center,scale=center.cpu(),scale.cpu()
    for loss in module.LOSSES:
        p=SRC/'models/deep_learning'/f'{arch}_{loss}'/'2020-07-06.pt'
        cp=torch.load(p,map_location='cpu',weights_only=True)
        assert cp['n_cbgs']==train.geoid.nunique()
        torch.testing.assert_close(cp['scaler_center'],center,rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(cp['scaler_scale'],scale,rtol=1e-4,atol=1e-5)
