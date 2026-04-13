import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

def add_slide(prs, layout_idx, title_text, bullet_points):
    """辅助函数：添加幻灯片并填入标题和正文"""
    slide_layout = prs.slide_layouts[layout_idx]
    slide = prs.slides.add_slide(slide_layout)
    
    # 设置标题
    title = slide.shapes.title
    title.text = title_text
    
    # 设置正文要点
    if bullet_points and len(slide.placeholders) > 1:
        body_shape = slide.placeholders[1]
        tf = body_shape.text_frame
        tf.text = bullet_points[0]
        for point in bullet_points[1:]:
            p = tf.add_paragraph()
            p.text = point
            p.level = 0
            
    return slide

def main():
    # 创建演示文稿对象
    prs = Presentation()

    # ==========================================
    # Slide 1: 封面 (Title Slide)
    # ==========================================
    slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]

    title.text = "Unveiling the Misalignment Penalty in 3DGS SLAM"
    subtitle.text = "The Perception-Distortion Trade-off in Photo-SLAM-L\n\nSpeaker: [Your Name]"

    # ==========================================
    # Slide 2: 观测与悖论
    # ==========================================
    bullets = [
        "Qualitative Leap: L_str drastically improves the sharpness and continuity of physical boundaries (e.g., straight lines, edges).",
        "Quantitative Paradox: Despite better visual fidelity, PSNR drops abnormally by ~7 dB.",
        "The Question: Is our rendering quality actually worse, or is PSNR misleading under certain conditions?"
    ]
    add_slide(prs, 1, "The Observation: A Quantitative Paradox", bullets)

    # ==========================================
    # Slide 3: 核心原理：高频偏移惩罚
    # ==========================================
    bullets = [
        "Premise: SLAM estimated poses inherently contain minor errors (e.g., 1-2 pixels) compared to Ground Truth.",
        "Baseline Behavior (Isotropic Bloating): Unconstrained 3DGS creates blurry, gradient transitions at edges to artificially minimize MSE under pose uncertainty.",
        "Our Approach (High-Frequency Shift Penalty): We enforce razor-sharp physical boundaries. When shifted by just 1 pixel, pure colors clash (e.g., Black vs. White), triggering an exponential MSE penalty."
    ]
    add_slide(prs, 1, "The Root Cause: High-Frequency Shift Penalty", bullets)

    # ==========================================
    # Slide 4: 极简思维实验
    # ==========================================
    bullets = [
        "A 1D Toy Example (GT Edge = [0, 0, 255, 255]):",
        "If rendering pose shifts by 1 pixel to the left:",
        "Ours (Sharp Edge) renders as: [0, 0, 0, 255]",
        "  -> Penalty at pixel 3: (0 - 255)^2 = 65025  (Massive Error!)",
        "Baseline (Blurry Edge) renders as: [0, 80, 160, 255]",
        "  -> Penalty at pixel 3: (160 - 255)^2 = 9025 (Small Error)",
        "Conclusion: PSNR heavily favors blurry images and severely penalizes sharp ones under minor pose misalignment."
    ]
    add_slide(prs, 1, "A 1D Toy Example: How PSNR Favors Blur", bullets)

    # ==========================================
    # Slide 5: 铁证一：误差热力图
    # ==========================================
    bullets = [
        "Visualizing the absolute error |GT - Render|:",
        "Baseline Error: Diffused, wide, and low-intensity (Blue/Haze).",
        "Ours (Line) Error: Extremely concentrated, high-intensity thin lines (Red/Cyan) exactly at the physical edges.",
        "This proves our error is purely from 'sharp edges being slightly misaligned', not overall image degradation."
    ]
    slide5 = add_slide(prs, 1, "Visual Proof: Error Heatmaps", bullets)
    
    # 尝试自动插入热力图图片
    try:
        if os.path.exists('error_heatmap_line.jpg'):
            slide5.shapes.add_picture('error_heatmap_line.jpg', Inches(1), Inches(4), width=Inches(3.5))
        if os.path.exists('error_heatmap_noline.jpg'):
            slide5.shapes.add_picture('error_heatmap_noline.jpg', Inches(5), Inches(4), width=Inches(3.5))
    except Exception as e:
        print(f"提示: 未能插入图片 ({e})，请稍后在 PPT 中手动插入。")

    # ==========================================
    # Slide 6: 铁证二：平移与降频实验
    # ==========================================
    bullets = [
        "1. Pixel-Shift Compensation Test:",
        "  -> Shifting our rendered image by just (-1, -2) pixels instantly recovers >3.14 dB in PSNR!",
        "  -> Proof that the rendering is highly accurate; the penalty is purely pose-induced.",
        "2. Gaussian Blur Test:",
        "  -> Applying a blur filter to remove high-frequency edges disproportionately improves our PSNR, closing the gap with the baseline."
    ]
    add_slide(prs, 1, "Empirical Proofs: Shift & Blur Tests", bullets)

    # ==========================================
    # Slide 7: 寻找真正的裁判
    # ==========================================
    bullets = [
        "Since pixel-aligned metrics (PSNR) are flawed under SLAM pose uncertainty, we must rely on perceptual metrics:",
        "SSIM (Structural Similarity): Validates our superior structural coherence and continuity.",
        "LPIPS (Learned Perceptual Image Patch Similarity): Utilizes VGG features, offering spatial tolerance to 1-2 pixel shifts.",
        "Our Photo-SLAM-L consistently achieves better LPIPS scores, aligning with human visual perception."
    ]
    add_slide(prs, 1, "The Right Metrics: SSIM & LPIPS", bullets)

    # ==========================================
    # Slide 8: 总结
    # ==========================================
    bullets = [
        "The Perception-Distortion Trade-off is inevitable in 3D scene reconstruction.",
        "Photo-SLAM-L refuses to generate fake 'blurry zones' merely to appease mathematical metrics like PSNR.",
        "By enforcing L_str, we preserve the true geometric structures of the physical world.",
        "Ultimately, we achieve a massive leap in true perceptual quality (LPIPS) and structural fidelity."
    ]
    add_slide(prs, 1, "Conclusion", bullets)

    # ==========================================
    # 保存 PPT
    # ==========================================
    output_filename = "Photo_SLAM_L_Defense.pptx"
    prs.save(output_filename)
    print(f"🎉 恭喜！PPT 已成功生成并保存为: {output_filename}")

if __name__ == '__main__':
    main()
