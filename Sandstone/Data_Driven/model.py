import torch
import torch.nn as nn

class RockCore3DCNN(nn.Module):
    def __init__(self):
        super(RockCore3DCNN, self).__init__()
        
        # 第一层卷积
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2)
        ) 
        
        # 第二层卷积
        self.conv2 = nn.Sequential(
            nn.Conv3d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2)
        ) 
        
        # 第三层卷积
        self.conv3 = nn.Sequential(
            nn.Conv3d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((4, 4, 4)) 
        ) 
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(64 * 4 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Linear(64, 1) # 仅输出 1 个绝对渗透率数值
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        output = self.fc(x)
        return output