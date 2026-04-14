import torch
import torch.nn as nn

class NSPhysicsLoss(nn.Module):
    def __init__(self, alpha=0.1):
        super(NSPhysicsLoss, self).__init__()
        self.alpha = alpha  # 物理惩罚权重
        self.mse_loss = nn.MSELoss()

    def forward(self, predictions, targets, inputs, porosity):
        # 1. 计算传统的 MSE 数据损失
        data_loss = self.mse_loss(predictions, targets)
        
        # 2. 计算物理约束惩罚 (PINN)
        phys_penalty = 0.0
        batch_size = predictions.size(0)
        
        for i in range(batch_size):

            pred_k = predictions[i][0]
            local_porosity = torch.mean(inputs[i]) 
            expected_trend = (porosity**3) / ((1 - porosity)**2) * 10000 
            if pred_k < 0:
                phys_penalty += torch.abs(pred_k) * 10
            
            diff = torch.abs(pred_k - expected_trend * (local_porosity / porosity))
            phys_penalty += diff * 0.0001
            
        phys_loss = (phys_penalty / batch_size) * self.alpha
        total_loss = data_loss + phys_loss
        return total_loss, data_loss, phys_loss