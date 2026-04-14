import numpy as np
import matplotlib.pyplot as plt
import os

def plot_comparison_curve():
    """
    绘制 纯数据驱动 vs 物理约束 的对比震荡曲线
    """
    # 物理约束的 Loss 数据 (就在当前目录下)
    pinn_loss_file = 'loss_history_pinn.npy'
    
    data_driven_loss_file = '../Data_Driven/loss_history.npy'
    
    if not os.path.exists(pinn_loss_file):
        print(f"找不到文件: {pinn_loss_file}")
        return
        
    if not os.path.exists(data_driven_loss_file):
        print(f"找不到数据驱动的历史文件: {data_driven_loss_file}")
        return

    # 加载两个 Numpy 数组
    losses_pinn = np.load(pinn_loss_file)
    losses_data = np.load(data_driven_loss_file)
    
    epochs = range(1, len(losses_pinn) + 1)

    # 开始绘图
    plt.figure(figsize=(10, 6))
    
    # 绘制纯数据驱动曲线 (蓝色，稍细，带圆点)
    plt.plot(epochs, losses_data, color='#1f77b4', marker='o', markersize=4, linewidth=1.5, alpha=0.7, label='Data-Driven Loss')
    
    # 绘制物理约束 PINN 曲线 (橙色，较粗，带方块，突出显示)
    plt.plot(epochs, losses_pinn, color='#ff7f0e', marker='s', markersize=5, linewidth=2.5, label='Physics-Informed Loss (PINN)')
    
    # 设置标题和标签
    plt.title('Comparison of Training Oscillation Curves\n(Data-Driven vs PINN)', fontsize=16, fontweight='bold')
    plt.xlabel('Training Epochs', fontsize=12)
    plt.ylabel('Mean Squared Error (Total Loss)', fontsize=12)
    
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    
    save_name = 'comparison_curve.png'
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    print(f"对比图已成功生成为: {save_name}")
    
    plt.show()

if __name__ == "__main__":
    plot_comparison_curve()