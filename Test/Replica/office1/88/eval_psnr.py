import os
import cv2
import numpy as np

def calculate_psnr(img1, img2):
    """计算两张图像的 PSNR"""
    if img1 is None or img2 is None:
        return 0.0
    # 确保尺寸一致，防止渲染输出有微小裁剪
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def main():
    # 文件夹路径 (如果名字有变，请在这里修改)
    gt_dir = 'groundtrue'
    line_dir = 'line'
    no_line_dir = 'no_line'
    output_txt = 'psnr_detailed_results.txt'
    
    # 验证文件夹是否存在
    for d in [gt_dir, line_dir, no_line_dir]:
        if not os.path.exists(d):
            print(f"❌ 找不到文件夹: {d}")
            return

    gt_images = sorted([f for f in os.listdir(gt_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    
    if not gt_images:
        print("❌ groundtrue 文件夹中没有找到图片！")
        return
        
    print(f"✅ 找到 {len(gt_images)} 张 Ground Truth 图片。开始评测并写入文件...\n")

    psnr_line_list = []
    psnr_no_line_list = []
    missing_files = 0

    # 打开 TXT 文件准备写入
    with open(output_txt, 'w', encoding='utf-8') as f:
        # 写入表头，使用 Tab (\t) 分隔，方便您以后直接复制粘贴到 Excel 里
        f.write("Image_Name\tPSNR_No_Line\tPSNR_Line\tDifference(Line - NoLine)\n")
        
        for img_name in gt_images:
            gt_path = os.path.join(gt_dir, img_name)
            line_path = os.path.join(line_dir, img_name)
            no_line_path = os.path.join(no_line_dir, img_name)
            
            # 确保另外两个文件夹也有同名图片
            if not os.path.exists(line_path) or not os.path.exists(no_line_path):
                missing_files += 1
                continue
                
            # 读取图片
            gt_img = cv2.imread(gt_path)
            line_img = cv2.imread(line_path)
            no_line_img = cv2.imread(no_line_path)
            
            # 计算 PSNR
            psnr_line = calculate_psnr(gt_img, line_img)
            psnr_noline = calculate_psnr(gt_img, no_line_img)
            diff = psnr_line - psnr_noline
            
            psnr_line_list.append(psnr_line)
            psnr_no_line_list.append(psnr_noline)
            
            # 将当前帧的结果写入 TXT 文件
            f.write(f"{img_name}\t{psnr_noline:.4f}\t{psnr_line:.4f}\t{diff:.4f}\n")

        if missing_files > 0:
            print(f"⚠️ 警告: 有 {missing_files} 张图片缺失，已跳过。\n")

        # 计算平均值
        avg_psnr_line = np.mean(psnr_line_list) if psnr_line_list else 0
        avg_psnr_noline = np.mean(psnr_no_line_list) if psnr_no_line_list else 0
        avg_diff = avg_psnr_line - avg_psnr_noline

        # 在 TXT 文件末尾写入汇总信息
        f.write("-" * 50 + "\n")
        f.write(f"AVERAGE\t{avg_psnr_noline:.4f}\t{avg_psnr_line:.4f}\t{avg_diff:.4f}\n")

    # 控制台打印最终结果
    print("="*40)
    print(" 🏆 定量评测完成 🏆")
    print("="*40)
    print(f"📄 详细逐帧数据已保存至: {output_txt}")
    print(f"🔴 基线方法 (no_line) 平均 PSNR : {avg_psnr_noline:.4f} dB")
    print(f"🟢 您的算法 (line)    平均 PSNR : {avg_psnr_line:.4f} dB")
    print("="*40)
    
    if avg_diff > 0:
        print(f"🎉 恭喜！加入线特征后，平均 PSNR 提升了 \033[92m+{avg_diff:.4f} dB\033[0m！")
    else:
        print(f"🤔 加入线特征后，平均 PSNR 降低了 {avg_diff:.4f} dB。")

if __name__ == '__main__':
    main()
