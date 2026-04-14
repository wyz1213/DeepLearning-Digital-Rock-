import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from dataset import CoreDataset
from model import RockCore3DCNN
from physics_pinn import NSPhysicsLoss

# 1. S1-S9 渗透率与孔隙度对照表 (物理约束的关键)
sandstone_info = {
    "S1": {"k": 1678.0, "phi": 0.141},
    "S2": {"k": 5236.0, "phi": 0.366},
    "S3": {"k": 3105.0, "phi": 0.233},
    "S4": {"k": 317.0,  "phi": 0.162},
    "S5": {"k": 288.0,  "phi": 0.203},
    "S6": {"k": 184.0,  "phi": 0.175},
    "S7": {"k": 247.0,  "phi": 0.174},
    "S8": {"k": 156.0,  "phi": 0.156},
    "S9": {"k": 111.0,  "phi": 0.131}
}

def get_random_crops(big_tensor, target_value, batch_size, crop_size=64):
    _, d, h, w = big_tensor.shape
    crops, labels = [], []
    for _ in range(batch_size):
        z, y, x = np.random.randint(0, d-crop_size), np.random.randint(0, h-crop_size), np.random.randint(0, w-crop_size)
        crops.append(big_tensor[:, z:z+crop_size, y:y+crop_size, x:x+crop_size])
        labels.append(target_value)
    return torch.stack(crops), torch.tensor(labels, dtype=torch.float32).view(-1, 1)

def train_pinn_batch():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = r'C:\Users\wuyinzheng\Desktop\Core\s1-s9'
    

    for s_name, info in sandstone_info.items():
        raw_path = os.path.join(data_dir, f"{s_name}.raw")
        if not os.path.exists(raw_path): continue
        
        target_k = info["k"]
        porosity = info["phi"]
        
        print(f"\n PINN 训练: {s_name} | 目标: {target_k} | 物理孔隙度: {porosity*100:.1f}%")
        
        dataset = CoreDataset(raw_path)
        big_rock_tensor = dataset[0]
        model = RockCore3DCNN().to(device)
        criterion = NSPhysicsLoss(alpha=0.5) 
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        loss_history = []
        for epoch in range(40):
            model.train()
            inputs, targets = get_random_crops(big_rock_tensor, target_k, 8, 64)
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            # 传入当前样本特定的孔隙度值
            total_loss, data_loss, phys_loss = criterion(outputs, targets, inputs, porosity)
            total_loss.backward()
            optimizer.step()
            
            loss_history.append(total_loss.item())
            if (epoch+1) % 10 == 0:
                print(f"Epoch [{epoch+1}/40] | 总Loss: {total_loss.item():.2f} (物理惩罚: {phys_loss.item():.2f})")
        
        np.save(f"loss_history_pinn_{s_name}.npy", np.array(loss_history))
        torch.save(model.state_dict(), f"best_pinn_model_{s_name}.pth")
        print(f" {s_name} PINN 训练完成！")

if __name__ == "__main__":
    train_pinn_batch()