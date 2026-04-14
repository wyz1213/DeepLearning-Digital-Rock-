import numpy as np
import matplotlib.pyplot as plt
import os

def find_file(filename, possible_dirs):
    """智能路径查找器：在可能出现的目录里寻找文件"""
    for d in possible_dirs:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None

def plot_final_comparison():
    plt.rcParams['font.sans-serif'] = ['SimHei'] # 解决中文显示问题
    plt.rcParams['axes.unicode_minus'] = False

    samples = [f"S{i}" for i in range(1, 10)]
    
    # 把我们跑过代码的 C 盘和 D 盘路径都加进来，让程序自己去找
    dd_dirs = [
        r"C:\Users\wuyinzheng\Desktop\Core\s1-s9\Data_Driven",
        r"C:\Users\wuyinzheng\Desktop\Core\s1-s9",
        r"D:\DeepLearning_Core_Project\Sandstone\Data_Driven"
    ]
    pinn_dirs = [
        r"D:\DeepLearning_Core_Project\Sandstone\Physics_Informed",
        r"C:\Users\wuyinzheng\Desktop\Core\s1-s9\Physics_Informed",
        r"C:\Users\wuyinzheng\Desktop\Core\s1-s9"
    ]
    
    plt.figure(figsize=(18, 12))
    plt.suptitle("Sandstone S1-S9 渗透率预测收敛对比 (数据驱动 vs. PINN)", fontsize=22)

    for i, s_name in enumerate(samples):
        plt.subplot(3, 3, i+1)
        
        # 1. 自动寻找数据驱动日志
        dd_file = find_file(f"loss_history_{s_name}.npy", dd_dirs)
        if dd_file:
            dd_loss = np.load(dd_file)
            plt.plot(dd_loss, label='纯数据驱动', color='#1f77b4', linestyle='--', alpha=0.8)
        else:
            print(f"没找到数据驱动日志: loss_history_{s_name}.npy")
            
        # 2. 自动寻找物理约束日志
        pinn_file = find_file(f"loss_history_pinn_{s_name}.npy", pinn_dirs)
        if pinn_file:
            pinn_loss = np.load(pinn_file)
            plt.plot(pinn_loss, label='PINN 物理约束', color='#ff7f0e', linewidth=2)
        else:
            print(f"没找到PINN日志: loss_history_pinn_{s_name}.npy")
            
        plt.title(f"样本 {s_name}", fontweight='bold', fontsize=14)
        plt.yscale('log')
        plt.xlabel("训练轮数 (Epoch)")
        plt.ylabel("损失函数 (Loss)")
        plt.legend()
        plt.grid(True, which="both", ls="-", alpha=0.2)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path = "sandstone_final_comparison.png"
    plt.savefig(save_path, dpi=300)
    print(f"终极对比大图已生成：{os.path.abspath(save_path)}")
    plt.show()

if __name__ == "__main__":
    plot_final_comparison()