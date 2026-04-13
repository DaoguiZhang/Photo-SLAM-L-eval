import cv2
import torch
import pyiqa
import numpy as np

def calculate_sharpness(img_path):
    """计算拉普拉斯方差 (Variance of Laplacian)，越高代表图像越锐利、越清晰"""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return 0.0
    return cv2.Laplacian(img, cv2.CV_64F).var()

def main():
    # 初始化无参考指标模型
    print("正在加载 NIQE 和 BRISQUE 模型...")
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu") # 这些传统指标用 CPU 跑也很快
    
    niqe_metric = pyiqa.create_metric('niqe').to(device)
    brisque_metric = pyiqa.create_metric('brisque').to(device)

    # 图片路径
    line_path = 'line/frame000088.jpg'
    noline_path = 'no_line/frame000088.jpg'

    print("="*65)
    print(" 🙈 无监督/无参考图像质量评估 (No-Reference IQA) 🙈")
    print("="*65)
    print("说明: 这些指标完全不需要 Ground Truth，纯粹评估画面本身的清晰度和自然度。\n")

    # 1. 计算锐度 (越高越好)
    sharpness_line = calculate_sharpness(line_path)
    sharpness_noline = calculate_sharpness(noline_path)

    # 2. 计算 NIQE & BRISQUE (越小越好)
    with torch.no_grad():
        niqe_line = niqe_metric(line_path).item()
        niqe_noline = niqe_metric(noline_path).item()
        
        brisque_line = brisque_metric(line_path).item()
        brisque_noline = brisque_metric(noline_path).item()

    # 打印结果对比
    print(f"{'Metrics':<20} | {'No_Line (Baseline)':<20} | {'Line (Ours)':<20}")
    print("-" * 65)
    print(f"{'Sharpness (↑)':<20} | {sharpness_noline:<20.2f} | {sharpness_line:<20.2f}")
    print(f"{'NIQE (↓)':<20} | {niqe_noline:<20.4f} | {niqe_line:<20.4f}")
    print(f"{'BRISQUE (↓)':<20} | {brisque_noline:<20.4f} | {brisque_line:<20.4f}")
    print("=" * 65)

if __name__ == '__main__':
    main()
