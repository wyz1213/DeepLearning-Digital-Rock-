import torch
import torch.nn as nn

class RockCore3DCNN(nn.Module):
    def __init__(self):
        super(RockCore3DCNN, self).__init__()
        
        # 输入形状: (Batch_Size, Channel=1, Depth=400, Height=400, Width=400)
        # 注意：400^3 的张量非常大，我们需要用较大的 stride 或者 pooling 快速降维，否则显存会爆掉。
        
        # 第一层卷积
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2)
        ) # 输出尺寸约: (16, 100, 100, 100)
        
        # 第二层卷积
        self.conv2 = nn.Sequential(
            nn.Conv3d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2)
        ) # 输出尺寸约: (32, 25, 25, 25)
        
        # 第三层卷积
        self.conv3 = nn.Sequential(
            nn.Conv3d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((4, 4, 4)) # 强制将任意大小的特征图池化到 4x4x4
        ) # 输出尺寸固定为: (64, 4, 4, 4)
        
        # 全连接层 (用于回归预测)
        self.fc = nn.Sequential(
            nn.Linear(64 * 4 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Linear(64, 3) # 最终输出一个数值：绝对渗透率
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        # 展平特征图，准备进入全连接层
        x = x.view(x.size(0), -1)
        
        output = self.fc(x)
        return output

# ==========================================
# 本地测试代码 (仅在直接运行此文件时执行)
# ==========================================
if __name__ == "__main__":
    # 实例化模型
    model = RockCore3DCNN()
    print("模型结构:\n", model)
    
    # 模拟一个小的输入 Batch 进行测试 (避免直接用 400^3 导致测试过慢)
    # 假设 Batch Size 为 2
    dummy_input = torch.randn(2, 1, 400, 400, 400)
    
    print("\n正在进行前向传播测试 (可能需要几秒钟)...")
    try:
        output = model(dummy_input)

        print(f"模型输出形状: {output.shape} (应为 [2, 1]，即两个样本的渗透率预测值)")
    except Exception as e:
        print(f"内存不足或计算错误: {e}")
