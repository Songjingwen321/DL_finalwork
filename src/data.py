from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

class NPZImageDataset(Dataset):
    def __init__(self, images, labels):
        x = np.asarray(images)
        if x.ndim == 3: x = x[:, None, :, :]
        elif x.ndim == 4 and x.shape[-1] in (1, 3): x = np.transpose(x, (0, 3, 1, 2))
        self.images = torch.from_numpy(x.astype(np.float32) / 255.0)
        self.labels = torch.from_numpy(np.asarray(labels).reshape(-1).astype(np.int64))
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.images[idx], self.labels[idx]

def load_npz(path, calibration_fraction=0.5, seed=1, batch_size=64, num_workers=0):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件 {path}。请参照 README 下载数据或检查配置中的 data_path。")
    data = np.load(path)
    required = ['train_images','train_labels','val_images','val_labels','test_images','test_labels']
    missing = [k for k in required if k not in data]
    if missing: raise ValueError(f"NPZ 缺少键: {missing}; 实际键: {data.files}")
    train = NPZImageDataset(data['train_images'], data['train_labels'])
    val_all_x, val_all_y = data['val_images'], np.asarray(data['val_labels']).reshape(-1)
    val_idx, cal_idx = train_test_split(np.arange(len(val_all_y)), test_size=calibration_fraction,
        random_state=seed, stratify=val_all_y)
    val = NPZImageDataset(val_all_x[val_idx], val_all_y[val_idx])
    cal = NPZImageDataset(val_all_x[cal_idx], val_all_y[cal_idx])
    test = NPZImageDataset(data['test_images'], data['test_labels'])
    def loader(ds, shuffle=False):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    meta = {k: {'shape': list(data[k].shape), 'dtype': str(data[k].dtype)} for k in required}
    return loader(train, True), loader(val), loader(cal), loader(test), meta
