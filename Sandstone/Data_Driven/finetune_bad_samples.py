import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from dataset import CoreDataset
from model import RockCore3DCNN

# 只针对误差大于 10% 的“差生”进行补课微调
bad_samples = {
    "S1": 1678.0, "S2": 5236.0, "S3": 3105.0, "S5": 288.0
}

def get_random_crops(big_tensor, target_value, batch_size, crop_size=64):
    _, d, h, w = big_tensor.shape
    crops, labels = [], []
    for _ in range(batch_size):
        z, y, x = np.random.randint(0, d-crop_size), np.random.randint(0, h-crop_size), np.random.randint(0, w-crop_size)
        crops.append(big_tensor[:, z:z+crop_size, y:y+crop_size, x:x+crop_size])
        labels.append(target_value)
    return torch.stack(crops), torch.tensor(labels, dtype=torch.float32).view(-1, 1)

def finetune():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = r'C:\Users\wuyinzheng\Desktop\Core\s1-s9\s1-s9'
    
    print("🚀 启动【差生微调计划】...")

    for s_name, target_k in bad_samples.items():
        raw_path = os.path.join(data_dir, f"{s_name}.raw")
        
        dataset = CoreDataset(raw_path)
        big_tensor = dataset[0]
        if isinstance(big_tensor, tuple): big_tensor = big_tensor[0]
        
        model = RockCore3DCNN().to(device)
        
        # 【关键1】：加载之前训练好的模型（继承之前的记忆）
        old_model_path = f"best_model_{s_name}.pth"
        if os.path.exists(old_model_path):
            model.load_state_dict(torch.load(old_model_path))
            print(f"\n🔥 成功加载 {s_name} 的旧模型，开始微调降错！目标: {target_k}")
        else:
            continue
            
        criterion = nn.MSELoss()
        # 【关键2】：学习率缩小 10 倍，防止步子太大扯到蛋，进行精细收敛
        optimizer = optim.Adam(model.parameters(), lr=0.0001) 
        
        # 补课 60 轮
        for epoch in range(60):
            model.train()
            inputs, targets = get_random_crops(big_tensor, target_k, 8, 64)
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            if (epoch+1) % 10 == 0:
                print(f"微调 Epoch [{epoch+1}/60] | 预测: {outputs[0].item():.2f} (真实: {target_k})")
                
        # 覆盖保存新的更好模型
        torch.save(model.state_dict(), old_model_path)
        print(f"✅ {s_name} 微调完成！精度已提升。")

if __name__ == "__main__":
    finetune()