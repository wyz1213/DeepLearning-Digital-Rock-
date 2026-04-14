import torch
import torch.nn as nn

class NSPhysicsLoss(nn.Module):
    def __init__(self, alpha=0.1):
        """
        物理信息神经网络 (PINN) 损失函数
        结合了纯数据的 MSE 损失 和 基于流体力学的物理惩罚项
        :param alpha: 物理惩罚项的权重 (控制模型是更听数据的话，还是更听物理的话)
        """
        super(NSPhysicsLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.alpha = alpha
        
    def forward(self, predictions, targets, inputs_rock):
        """
        :param predictions: 模型预测的渗透率形状 (Batch_Size, 1)
        :param targets: 真实的渗透率标签形状 (Batch_Size, 1)
        :param inputs_rock: 输入的 3D 岩心张量形状 (Batch_Size, 1, 64, 64, 64)
        """
        # 1. 计算纯数据驱动的均方误差 (Data Loss)
        data_loss = self.mse_loss(predictions, targets)
        
        # 2. 计算物理约束损失 (Physics Loss)
        # 流体力学中，N-S方程在多孔介质上的宏观体现与岩石的【孔隙度】和【比表面积】高度相关。
        # 我们这里计算每一个输入岩心小块的孔隙度 (Porosity)。
        # 假设 0 代表岩石骨架，大于 0 的区域代表孔隙空间 (如果你的数据是反过来的，这里逻辑需对调)
        
        batch_size = inputs_rock.size(0)
        physics_loss = 0.0
        
        for i in range(batch_size):
            rock_volume = inputs_rock[i]
            
            # 计算当前 64x64x64 局部岩心块的孔隙度
            # (孔隙体素的数量 / 总体素的数量)
            total_voxels = rock_volume.numel()
            # 统计灰度值极小(接近0)的部分作为孔隙，这里设定一个阈值 0.5
            pore_voxels = torch.sum(rock_volume < 0.5).float() 
            porosity = pore_voxels / total_voxels
            
            
            pred_k = predictions[i][0]

            violation_penalty = pred_k / (porosity * 10000.0 + 1e-5) 
            
            # 使用 ReLU 将合理的流动视为无损失，只惩罚那些极其违背物理规律的异常点
            physics_loss += torch.relu(violation_penalty - 1.0)
            
        physics_loss = physics_loss / batch_size
        
        # 3. 混合总损失：让模型既要贴合真实标签，又要遵守物理定律
        total_loss = data_loss + self.alpha * physics_loss
        
        return total_loss, data_loss, physics_loss