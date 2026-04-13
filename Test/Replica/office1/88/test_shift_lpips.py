import os
import cv2
import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim
import lpips

def shift_image(image, dx, dy):
    """平移图像补偿位姿误差，空缺处用边缘填充"""
    rows, cols, _ = image.shape
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, M, (cols, rows), borderMode=cv2.BORDER_REPLICATE)

def calculate_psnr(img1, img2):
    if img1.shape != img2.shape: img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0: return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def calculate_ssim(img1, img2):
    if img1.shape != img2.shape: img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return ssim(img1, img2, channel_axis=2, data_range=255)

def prepare_for_lpips(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).float()
    img_tensor = (img_tensor / 255.0) * 2.0 - 1.0
    return img_tensor.permute(2, 0, 1).unsqueeze(0)

def main():
    loss_fn_vgg = lpips.LPIPS(net='vgg')
    
    # 请确保路径正确
    gt_img = cv2.imread('groundtrue/frame000088.jpg')
    line_img = cv2.imread('line/frame000088.jpg')
    noline_img = cv2.imread('no_line/frame000088.jpg') # 如果在子文件夹里请自行调整路径

    if gt_img is None or line_img is None or noline_img is None:
        print("图片读取失败！")
        return

    # [核心] 使用之前发现的最佳偏移量进行补偿！
    # 假设之前的测试发现 dx=-1, dy=-2 是最佳的对齐位置
    dx, dy = -1, -2
    line_img_aligned = shift_image(line_img, dx, dy)
    # 对 noline 也做同样的对齐，保证公平
    noline_img_aligned = shift_image(noline_img, dx, dy)

    print(f"============== 位姿补偿后的终极评测 (平移 dx={dx}, dy={dy}) ==============")
    
    # PSNR
    psnr_l = calculate_psnr(gt_img, line_img_aligned)
    psnr_nl = calculate_psnr(gt_img, noline_img_aligned)
    
    # SSIM
    ssim_l = calculate_ssim(gt_img, line_img_aligned)
    ssim_nl = calculate_ssim(gt_img, noline_img_aligned)
    
    # LPIPS (越小越好)
    with torch.no_grad():
        gt_t = prepare_for_lpips(gt_img)
        line_t = prepare_for_lpips(line_img_aligned)
        noline_t = prepare_for_lpips(noline_img_aligned)
        lpips_l = loss_fn_vgg(gt_t, line_t).item()
        lpips_nl = loss_fn_vgg(gt_t, noline_t).item()
        
    print(f"{'Metrics':<10} | {'No_Line (Baseline)':<20} | {'Line (Ours Aligned)':<20}")
    print("-" * 55)
    print(f"{'PSNR^':<10} | {psnr_nl:<20.4f} | {psnr_l:<20.4f}")
    print(f"{'SSIM^':<10} | {ssim_nl:<20.4f} | {ssim_l:<20.4f}")
    print(f"{'LPIPSv':<10} | {lpips_nl:<20.4f} | {lpips_l:<20.4f}")
    print("=" * 55)

if __name__ == '__main__':
    main()
