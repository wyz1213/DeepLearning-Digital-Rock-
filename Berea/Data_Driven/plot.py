import numpy as np
import matplotlib.pyplot as plt
import os

def plot_oscillation_curve(loss_file='loss_history.npy', save_name='loss_oscillation_curve.png'):
    """
    绘制并保存训练过程中的损失/准确率震荡曲线
    """
    if not os.path.exists(loss_file):
        print(f"找不到文件: {loss_file}，请确认你已经运行过 main.py")
        return

    print(f"读取 {loss_file} 数据...")
    # 加载我们刚才训练保存的 Numpy 数组
    losses = np.load(loss_file)
    epochs = range(1, len(losses) + 1)

    # 开始绘图
    plt.figure(figsize=(10, 6))
    
    # 绘制带圆点的折线图，颜色选经典的深蓝色
    plt.plot(epochs, losses, color='#1f77b4', marker='o', markersize=4, linewidth=2, label='Training MSE Loss')
    
    # 设置图表的标题和坐标轴标签 (使用英文避免不同电脑系统的中文字体乱码问题)
    plt.title('Training Loss Oscillation Curve (Data-Driven)', fontsize=15, fontweight='bold')
    plt.xlabel('Training Epochs', fontsize=12)
    plt.ylabel('Mean Squared Error (Loss)', fontsize=12)
    
    # 添加网格线，让图表看起来更学术、更专业
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    
    # 保存图片到本地 (300 dpi 高清格式，方便插入作业报告)
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    print(f"图表保存为: {save_name}")
    
    # 在屏幕上显示出来看看
    plt.show()

if __name__ == "__main__":
    plot_oscillation_curve()