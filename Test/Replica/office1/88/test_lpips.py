import os
import cv2
import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim
import lpips

def calculate_psnr(img1, img2):
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0: return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def calculate_ssim(img1, img2):
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return ssim(img1, img2, channel_axis=2, data_range=255)

def prepare_for_lpips(img):
    # LPIPS 需要 RGB, 归一化到 [-1, 1], 形状为 [1, 3, H, W] 的 Tensor
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).float()
    img_tensor = (img_tensor / 255.0) * 2.0 - 1.0
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)
    return img_tensor

def main():
    # 初始化 LPIPS 模型 (VGG)
    print("正在加载 LPIPS 模型...")
    loss_fn_vgg = lpips.LPIPS(net='vgg')
    
    gt_dir = 'groundtrue'
    line_dir = 'line'
    noline_dir = 'no_line'
    
    img_names = ['frame000088.jpg', 'frame000089.jpg', 'frame000090.jpg']
    
    print(f"{'Image':<18} | {'Metrics':<5} | {'No_Line (Baseline)':<20} | {'Line (Ours)':<20}")
    print("-" * 75)
    
    for img_name in img_names:
        gt_img = cv2.imread(os.path.join(gt_dir, img_name))
        line_img = cv2.imread(os.path.join(line_dir, img_name))
        noline_img = cv2.imread(os.path.join(noline_dir, noline_dir, img_name))
        
        # 兼容一下文件路径（有时在 no_line 根目录）
        if noline_img is None:
            noline_img = cv2.imread(os.path.join(noline_dir, img_name))
            
        if gt_img is None or line_img is None or noline_img is None:
            print(f"读取 {img_name} 失败！")
            continue
            
        # PSNR
        psnr_l = calculate_psnr(gt_img, line_img)
        psnr_nl = calculate_psnr(gt_img, noline_img)
        
        # SSIM
        ssim_l = calculate_ssim(gt_img, line_img)
        ssim_nl = calculate_ssim(gt_img, noline_img)
        
        # LPIPS (越小越好)
        with torch.no_grad():
            gt_t = prepare_for_lpips(gt_img)
            line_t = prepare_for_lpips(line_img)
            noline_t = prepare_for_lpips(noline_img)
            
            lpips_l = loss_fn_vgg(gt_t, line_t).item()
            lpips_nl = loss_fn_vgg(gt_t, noline_t).item()
            
        print(f"{img_name:<18} | {'PSNR^':<5} | {psnr_nl:<20.4f} | {psnr_l:<20.4f}")
        print(f"{' ':<18} | {'SSIM^':<5} | {ssim_nl:<20.4f} | {ssim_l:<20.4f}")
        print(f"{' ':<18} | {'LPIPSv':<5} | {lpips_nl:<20.4f} | {lpips_l:<20.4f}")
        print("-" * 75)

if __name__ == '__main__':
    main()
