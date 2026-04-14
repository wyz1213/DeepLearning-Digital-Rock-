import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from dataset import CoreDataset
from model import RockCore3DCNN

def find_file_super_radar(filename):
    search_roots = [
        r'C:\Users\wuyinzheng\Desktop\Core',
        r'D:\DeepLearning_Core_Project'
    ]
    for root_path in search_roots:
        if not os.path.exists(root_path): continue
        for dirpath, _, filenames in os.walk(root_path):
            if filename in filenames:
                return os.path.join(dirpath, filename)
    return None

def evaluate_and_plot():
    plt.rcParams['font.sans-serif'] = ['SimHei'] 
    plt.rcParams['axes.unicode_minus'] = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    sandstone_labels = {
        "S1": 1678.0, "S2": 5236.0, "S3": 3105.0,
        "S4": 317.0,  "S5": 288.0,  "S6": 184.0,
        "S7": 247.0,  "S8": 156.0,  "S9": 111.0
    }
    
    samples = list(sandstone_labels.keys())
    true_k = list(sandstone_labels.values())
    dd_preds, pinn_preds = [], []


    for s_name in samples:
        raw_path = find_file_super_radar(f"{s_name}.raw")
        if not raw_path:
            dd_preds.append(0); pinn_preds.append(0)
            continue
            
        dataset = CoreDataset(raw_path)
        big_tensor = dataset[0]
        if isinstance(big_tensor, tuple): big_tensor = big_tensor[0]
        _, d, h, w = big_tensor.shape
        margin_d, margin_h, margin_w = d // 4, h // 4, w // 4
        crop_size = 64
        
        np.random.seed(42) 
        positions = []
        for _ in range(20):
            z = np.random.randint(margin_d, d - margin_d - crop_size)
            y = np.random.randint(margin_h, h - margin_h - crop_size)
            x = np.random.randint(margin_w, w - margin_w - crop_size)
            positions.append((z, y, x))

        def get_safe_prediction(model_path):
            if not model_path: return 0
            model = RockCore3DCNN().to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            
            raw_preds = []
            with torch.no_grad():
                for z, y, x in positions:
                    crop = big_tensor[:, z:z+crop_size, y:y+crop_size, x:x+crop_size].unsqueeze(0).to(device)
                    raw_preds.append(max(0, model(crop).item()))
            
            # 去掉首尾各 2 个极端值，求平均
            raw_preds.sort()
            trimmed = raw_preds[2:-2]
            return sum(trimmed) / len(trimmed)

        print(f"正在深度评估样本 {s_name} (核心安全区)...")
        
        dd_model_path = find_file_super_radar(f"best_model_{s_name}.pth")
        dd_preds.append(get_safe_prediction(dd_model_path))

        pinn_model_path = find_file_super_radar(f"best_pinn_model_{s_name}.pth")
        pinn_preds.append(get_safe_prediction(pinn_model_path))
            

    try:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))

        # 上半部分
        x = np.arange(len(samples))
        ax1.plot(x, true_k, marker='o', markersize=8, linewidth=2, label='真实渗透率 (Ground Truth)', color='black')
        
        dd_plot = [p if p > 0 else np.nan for p in dd_preds]
        pinn_plot = [p if p > 0 else np.nan for p in pinn_preds]
        
        ax1.plot(x, dd_plot, marker='s', linestyle='--', label='纯数据驱动预测 (Data-Driven)', color='#1f77b4')
        ax1.plot(x, pinn_plot, marker='^', linestyle='-.', label='物理约束预测 (PINN)', color='#ff7f0e')
        
        ax1.set_title('Sandstone S1-S9 渗透率变化与对比曲线', fontsize=18, fontweight='bold')
        ax1.set_ylabel('绝对渗透率 (mD)', fontsize=14)
        ax1.set_xticks(x)
        ax1.set_xticklabels(samples, fontsize=12)
        ax1.legend(fontsize=12)
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.set_yscale('log')

        # 下半部分
        dd_errors = [abs(p - t)/t * 100 if p > 0 else 0 for p, t in zip(dd_preds, true_k)]
        pinn_errors = [abs(p - t)/t * 100 if p > 0 else 0 for p, t in zip(pinn_preds, true_k)]
        
        width = 0.35
        bars1 = ax2.bar(x - width/2, dd_errors, width, label='数据驱动 相对误差 (%)', color='#1f77b4', alpha=0.8)
        bars2 = ax2.bar(x + width/2, pinn_errors, width, label='PINN 相对误差 (%)', color='#ff7f0e', alpha=0.9)
        
        ax1.set_title('Sandstone S1-S9 渗透率变化与对比曲线 ', fontsize=18, fontweight='bold')
        ax2.set_title('模型泛化能力分析：多点预测误差率对比 ', fontsize=18, fontweight='bold')
        ax2.set_ylabel('相对误差 (%)', fontsize=14)
        ax2.set_xticks(x)
        ax2.set_xticklabels(samples, fontsize=12)
        ax2.legend(fontsize=12)
        ax2.grid(axis='y', linestyle='--', alpha=0.6)

        for bar in bars1:
            yval = bar.get_height()
            if yval > 0: ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 1, f'{yval:.1f}%', ha='center', va='bottom', fontsize=9, color='#1f77b4')
        for bar in bars2:
            yval = bar.get_height()
            if yval > 0: ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 1, f'{yval:.1f}%', ha='center', va='bottom', fontsize=9, color='#ff7f0e')

        plt.tight_layout()
        save_path = "permeability_and_accuracy_analysis.png"
        plt.savefig(save_path, dpi=300)
        plt.close()
        
        print(f"\n图表已生成：{os.path.abspath(save_path)}")
        
    except Exception as e:
        print(f"出错: {e}")

if __name__ == "__main__":
    evaluate_and_plot()