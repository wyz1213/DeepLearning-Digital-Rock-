import torch
import torch.optim as optim
import numpy as np
import os

# 导入复用的模块和全新的物理约束损失
from dataset import CoreDataset
from model import RockCore3DCNN
from physics_pinn import NSPhysicsLoss

def get_random_crops(big_tensor, target_value, batch_size, crop_size=64):
    """三维随机裁剪函数 (与数据驱动相同)"""
    _, d, h, w = big_tensor.shape
    crops = []
    labels = []
    
    for _ in range(batch_size):
        z = np.random.randint(0, d - crop_size)
        y = np.random.randint(0, h - crop_size)
        x = np.random.randint(0, w - crop_size)
        crop = big_tensor[:, z:z+crop_size, y:y+crop_size, x:x+crop_size]
        crops.append(crop)
        labels.append(target_value)
        
    return torch.stack(crops), torch.tensor(labels, dtype=torch.float32).view(-1, 3)
def train_pinn():
    print("🚀 初始化 PINN 物理约束训练环境...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    EPOCHS = 50
    BATCH_SIZE = 8
    CROP_SIZE = 64
    LEARNING_RATE = 0.001
    TARGET_PERM = [1286.0, 0.85, 0.15]
    

    raw_path = r'C:\Users\wuyinzheng\Desktop\Core\Berea\Berea.raw'
    
    if not os.path.exists(raw_path):
        print(f"找不到文件: {raw_path}")
        return

    dataset = CoreDataset(raw_file_path=raw_path)
    big_rock_tensor = dataset[0]
    
    model = RockCore3DCNN().to(device)
    criterion = NSPhysicsLoss(alpha=0.5) 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    loss_history = []
    
    for epoch in range(EPOCHS):
        model.train()
        inputs, targets = get_random_crops(big_rock_tensor, TARGET_PERM, BATCH_SIZE, CROP_SIZE)
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)

        total_loss, data_loss, phys_loss = criterion(outputs, targets, inputs)
        
        total_loss.backward()
        optimizer.step()
        
        loss_val = total_loss.item()
        loss_history.append(loss_val)
        
        sample_pred = [round(val, 2) for val in outputs[0].tolist()]
        # 打印日志
        print(f"Epoch [{epoch+1}/{EPOCHS}] | 总Loss: {loss_val:.2f} (物理惩罚: {phys_loss.item():.2f}) | 预测值: {sample_pred}")
        
    print("\nPINN 训练完成")
    torch.save(model.state_dict(), "best_pinn_model.pth")
    np.save("loss_history_pinn.npy", np.array(loss_history))

if __name__ == "__main__":
    train_pinn()