import torch.nn as nn

def get_data_driven_loss():
    """
    纯数据驱动的损失函数
    使用 MSE (Mean Squared Error) 均方误差
    """
    return nn.MSELoss()