from config import *
import torch
torch.set_num_threads(4)
dl=mod('13_train_mlp')
ds=dl.Dataset('mlp',torch.device('cpu'),directory=R/'deep_learning')
train=spec.training_rows(ds.rows,spec.TEST_START)
idx=ds.indexes(train.index)
# 独立修复实现：先中心化，再使用双精度计算总体标准差，避免大数相减
def stable_scaler(x):
    z=x.double()
    center=z.mean(0)
    var=(z-center).square().mean(0)
    return center,torch.where(var>1e-9,var.sqrt(),torch.ones_like(var))
mean,sd=stable_scaler(ds.x[idx])
np.testing.assert_allclose(sd.numpy(),ds.x[idx].numpy().astype(float).std(0),atol=1e-10)
print('cuda',torch.cuda.is_available(),torch.__version__)
for loss in dl.LOSSES:
    cp=torch.load(SRC/'models/deep_learning'/f'mlp_{loss}'/'2020-07-06.pt',map_location='cpu',weights_only=True)
    print(loss,'calendar_year: n, saved, CPU32, centered64, full sample mean, train mean, saved mean',len(idx),cp['scaler_scale'][43].item(),ds.scaler(idx)[1][43].item(),sd[43].item(),ds.x[:,43].double().mean().item(),mean[43].item(),cp['scaler_center'][43].item())
    change=(ds.x[idx,43]-cp['scaler_center'][43])*(1/cp['scaler_scale'][43]-1/ds.scaler(idx)[1][43])
    print('changed inputs',torch.count_nonzero(change).item(),'max',change.abs().max().item())
