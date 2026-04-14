import numpy as np
import torch
from torch.utils.data import Dataset
import os

class CoreDataset(Dataset):
    def __init__(self, raw_file_path, size=(300, 300, 300), dtype=np.uint8, labels=None):
        """
        Sandstone S1-S9 数据集加载器
        """
        self.raw_file_path = raw_file_path
        self.size = size
        self.dtype = dtype
        self.labels = labels

    def __len__(self):
        return 1 

    def __getitem__(self, idx):
        # 读取 300x300x300 的二进制数据
        data_1d = np.fromfile(self.raw_file_path, dtype=self.dtype)
        
        # 重塑为 3D 立方体
        data_3d = data_1d.reshape(self.size)
        
        tensor_3d = torch.from_numpy(data_3d).float()
        
        # 归一化到 [0, 1]
        if tensor_3d.max() > 1.0:
            tensor_3d = tensor_3d / 255.0
            
        # 增加 Channel 维度 -> (1, 300, 300, 300)
        tensor_3d = tensor_3d.unsqueeze(0) 

        if self.labels is not None:
            # S1-S9 仅预测绝对渗透率，所以这里是一个数值
            labels_tensor = torch.tensor([self.labels], dtype=torch.float32)
            return tensor_3d, labels_tensor
        else:
            return tensor_3d