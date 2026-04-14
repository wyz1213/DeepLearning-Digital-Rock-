import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os

class CoreDataset(Dataset):
    def __init__(self, raw_file_path, size=(400, 400, 400), dtype=np.uint8, labels=None):
        """
        数字岩心数据集加载器
        :param raw_file_path: .raw 文件的绝对或相对路径
        :param size: 图像的 3D 尺寸，Berea 默认为 (400, 400, 400)
        :param dtype: 数据类型，uchar 对应 np.uint8
        :param labels: 对应的渗透率真实标签 (字典或列表形式)
        """
        self.raw_file_path = raw_file_path
        self.size = size
        self.dtype = dtype
        self.labels = labels

    def __len__(self):
        # 目前我们是单块岩石处理，如果是 S1-S9 批量处理，这里会返回样本总数
        return 1 

    def __getitem__(self, idx):
        # 1. 使用 Numpy 读取纯二进制文件
        data_1d = np.fromfile(self.raw_file_path, dtype=self.dtype)
        
        # 2. 将一维数组重塑 (Reshape) 为 3D 立方体
        # 根据 nhdr 文件，尺寸是 400x400x400
        data_3d = data_1d.reshape(self.size)
        
        # 3. 转换为深度学习模型需要的 PyTorch Tensor，并转为浮点型
        tensor_3d = torch.from_numpy(data_3d).float()
        
        # 4. 归一化 
        if tensor_3d.max() > 1.0:
            tensor_3d = tensor_3d / 255.0
            
        # 5. 增加 Channel (通道) 维度
        tensor_3d = tensor_3d.unsqueeze(0) 

        # 如果有标签，就一起返回；否则只返回图像张量（用于测试）
        if self.labels is not None:
            # 假设我们传入的是一个包含多个预测目标的张量
            labels_tensor = torch.tensor(self.labels, dtype=torch.float32)
            return tensor_3d, labels_tensor
        else:
            return tensor_3d

# ==========================================
# 本地测试代码 (仅在直接运行此文件时执行)
# ==========================================
if __name__ == "__main__":

    test_file_path = r'C:\Users\wuyinzheng\Desktop\Core\Berea\Berea.raw'
    
    if os.path.exists(test_file_path):
        print(f"读取文件: {test_file_path} ...")

        dataset = CoreDataset(raw_file_path=test_file_path)
        
        rock_tensor = dataset[0]
        
        print(f"转换后的 Tensor 形状 (Channel, Depth, Height, Width): {rock_tensor.shape}")
        print(f"数据类型: {rock_tensor.dtype}")
        print(f"数据最大值: {rock_tensor.max()}, 最小值: {rock_tensor.min()}")
    else:
        print(f"找不到文件 {test_file_path}，请检查路径是否正确")