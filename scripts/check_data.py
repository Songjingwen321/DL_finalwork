import argparse, json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--data',default='data/pneumoniamnist.npz'); args=p.parse_args()
path=Path(args.data)
if not path.exists(): raise SystemExit(f'找不到数据: {path}')
d=np.load(path)
print('NPZ keys:',d.files)
for k in d.files:
 a=d[k]; print(f'{k:15s} shape={a.shape}, dtype={a.dtype}, min={a.min()}, max={a.max()}')
 if 'labels' in k:
  vals,counts=np.unique(a,return_counts=True); print('  label counts:',dict(zip(vals.tolist(),counts.tolist())))
print('\n检查结束。这里只检查数据结构，没有训练模型，也没有产生模型性能结果。')
