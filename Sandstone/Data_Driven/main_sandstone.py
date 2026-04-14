import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from dataset import CoreDataset
from model import RockCore3DCNN

# 1. 定义 S1-S9 的真实绝对渗透率标签字典 
sandstone_labels = {
    "S1": 1678.0, "S2": 5236.0, "S3": 3105.0,
    "S4": 317.0,  "S5": 288.0,  "S6": 184.0,
    "S7": 247.0,  "S8": 156.0,  "S9": 111.0
}

# 2. 三维随机裁剪函数
def get_random_crops(big_tensor, target_value, batch_size, crop_size=64):
    _, d, h, w = big_tensor.shape
    crops = []
    labels = []
    for _ in range(batch_size):
        z = np.random.randint(0, d - crop_size)
        y = np.random.randint(0, h - crop_size)
        x = np.random.randint(0, w - crop_size)
        crops.append(big_tensor[:, z:z+crop_size, y:y+crop_size, x:x+crop_size])
        labels.append(target_value)
    
    return torch.stack(crops), torch.tensor(labels, dtype=torch.float32).view(-1, 1)

# 3. 全自动批处理训练逻辑
def train_all_sandstones():
    print("启动 S1-S9 全自动批处理训练引擎...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    

    data_dir = r'C:\Users\wuyinzheng\Desktop\Core\s1-s9'
    
    EPOCHS = 40        # 每个样本跑 40 轮
    BATCH_SIZE = 8     # 批大小
    CROP_SIZE = 64     # 裁剪尺寸
    
    for s_name, target_k in sandstone_labels.items():
        raw_path = os.path.join(data_dir, f"{s_name}.raw")
        

        if not os.path.exists(raw_path):
            print(f"找不到 {raw_path}，自动跳过。")
            continue
            
        print(f"\n==================================================")
        print(f"正在训练样本: {s_name} | 目标渗透率: {target_k} mD")

        

        dataset = CoreDataset(raw_path, labels=target_k)
        big_rock_tensor = dataset[0][0] # 取出图像 Tensor

        model = RockCore3DCNN().to(device)
        criterion = nn.MSELoss() 
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        loss_history = []
        
        for epoch in range(EPOCHS):
            model.train()
            inputs, targets = get_random_crops(big_rock_tensor, target_k, BATCH_SIZE, CROP_SIZE)
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            loss_val = loss.item()
            loss_history.append(loss_val)
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                sample_pred = outputs[0].item()
                print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {loss_val:.2f} | {s_name} 预测值: {sample_pred:.2f} (真实: {target_k})")
                
        # 训练完当前样本后，自动保存专属的模型和 Loss 数据        torch.save(model.state_dict(), f"best_model_{s_name}.pth")
        np.save(f"loss_history_{s_name}.npy", np.array(loss_history))
        print(f"{s_name} 训练完成！已生成日志和模型文件。")

    print("\n所有样本处理完毕")

if __name__ == "__main__":
    train_all_sandstones()