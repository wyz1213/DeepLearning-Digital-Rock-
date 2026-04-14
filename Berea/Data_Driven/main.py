import torch
import torch.optim as optim
import numpy as np
import os

# 导入我们自己写的模块
from dataset import CoreDataset
from model import RockCore3DCNN
from loss import get_data_driven_loss

def get_random_crops(big_tensor, target_value, batch_size, crop_size=64):
    """
    三维随机裁剪函数：从完整大岩心上切下小块作为训练样本
    big_tensor: 完整的 3D 张量 (1, 400, 400, 400)
    target_value: 目标渗透率 (1286)
    """
    _, d, h, w = big_tensor.shape
    crops = []
    labels = []
    
    for _ in range(batch_size):
        # 随机生成裁剪的起点坐标
        z = np.random.randint(0, d - crop_size)
        y = np.random.randint(0, h - crop_size)
        x = np.random.randint(0, w - crop_size)
        
        # 切下小方块
        crop = big_tensor[:, z:z+crop_size, y:y+crop_size, x:x+crop_size]
        crops.append(crop)
        labels.append(target_value)
        
  
    return torch.stack(crops), torch.tensor(labels, dtype=torch.float32).view(-1, 3)

def train():
    
    # 1. 基础设置
    # 如果有 NVIDIA 显卡就用 GPU 跑，否则用 CPU 跑
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用的计算设备: {device}")
    
    # 超参数设置
    EPOCHS = 50           
    BATCH_SIZE = 8        
    CROP_SIZE = 64        
    LEARNING_RATE = 0.001 
    # 变成一个包含 3 个目标的列表：[绝对渗透率, 油相相对渗透率, 水相相对渗透率]
    TARGET_PERM = [1286.0, 0.85, 0.15]
    
    # 2. 加载数据与模型
    # 注意：确保 Berea.raw 文件路径正确，这里假设它和 main.py 在同级目录的 data 文件夹下
    # 如果就在同级目录，请改为 "Berea.raw"
    raw_path = r'C:\Users\wuyinzheng\Desktop\Core\Berea\Berea.raw'
    
    if not os.path.exists(raw_path):
        print(f" 找不到文件: {raw_path}，请检查路径")
        return

    dataset = CoreDataset(raw_file_path=raw_path)
    big_rock_tensor = dataset[0] # 获取完整的 (1, 400, 400, 400) 岩石
    
    model = RockCore3DCNN().to(device)
    criterion = get_data_driven_loss() # MSE 损失函数
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 用于记录每轮的损失，方便画图
    loss_history = []
    
    print("\n开始训练！")

    for epoch in range(EPOCHS):
        model.train()
        
        inputs, targets = get_random_crops(big_rock_tensor, TARGET_PERM, BATCH_SIZE, CROP_SIZE)
        inputs, targets = inputs.to(device), targets.to(device)
        
        # 梯度清零
        optimizer.zero_grad()
        
        # 前向传播 
        outputs = model(inputs)
        
        # 计算误差
        loss = criterion(outputs, targets)
        
        # 反向传播与参数更新
        loss.backward()
        optimizer.step()
        
        # 记录并打印日志
        loss_val = loss.item()
        loss_history.append(loss_val)
        
        sample_pred = [round(val, 2) for val in outputs[0].tolist()]
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {loss_val:.2f} | 某样本预测值: {sample_pred} (真实: {TARGET_PERM})")
        
    print("\n训练完成")
    
    # 4. 保存模型权重和训练日志
    torch.save(model.state_dict(), "best_model.pth")
    np.save("loss_history.npy", np.array(loss_history))
    print("已保存模型权重至 'best_model.pth'，损失数据至 'loss_history.npy'")

if __name__ == "__main__":
    train()