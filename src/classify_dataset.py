#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Dataset Classifier
==================
根据 AI 自动标注结果与原始标注的差异，将数据集分类为 Same 和 Diff 两组。
- Same: AI 标注与 GT 匹配，可直接用于训练
- Diff: AI 标注与 GT 不匹配，需要人工复核
"""

import os
import re
import shutil
import argparse
from pathlib import Path
from tqdm import tqdm

def calculate_iou(box1, box2):
    """
    计算两个矩形框的 IoU
    Box格式: [xc, yc, w, h]
    """
    def box_area(b):
        return b[2] * b[3]

    def box_to_xyxy(b):
        w_half, h_half = b[2] / 2, b[3] / 2
        return [b[0] - w_half, b[1] - h_half, b[0] + w_half, b[1] + h_half]

    b1_xyxy = box_to_xyxy(box1)
    b2_xyxy = box_to_xyxy(box2)

    inter_x1 = max(b1_xyxy[0], b2_xyxy[0])
    inter_y1 = max(b1_xyxy[1], b2_xyxy[1])
    inter_x2 = min(b1_xyxy[2], b2_xyxy[2])
    inter_y2 = min(b1_xyxy[3], b2_xyxy[3])

    if inter_x2 < inter_x1 or inter_y2 < inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    union_area = box_area(box1) + box_area(box2) - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def parse_label_file(file_path):
    """
    解析 YOLO 格式的标签文件
    支持:
    1. 标准 YOLO 检测: class_id xc yc w h ...
    2. 多边形分割 (Roboflow): class_id x1 y1 x2 y2 ... xn yn
    """
    if not os.path.exists(file_path):
        return []

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        try:
            with open(file_path, 'r', encoding='utf-8-sig') as f:
                lines = f.readlines()
        except:
            with open(file_path, 'r', encoding='latin-1') as f:
                lines = f.readlines()
    
    raw_targets = []
    for line in lines:
        parts = list(map(float, line.strip().split()))
        if len(parts) < 5: continue
        
        cls_id = int(parts[0])
        coords = parts[1:]
        
        is_box_format = False
        bbox = []
        conf = 1.0 # Default confidence

        # 1. 如果长度是 4，肯定是 Box
        if len(coords) == 4:
            is_box_format = True
            bbox = coords[:4]
            
        # 2. 如果长度是 13，格式为: xc yc w h kp1x kp1y kp2x kp2y kp3x kp3y kp4x kp4y conf
        #    最后一个值 coords[12] 是置信度
        elif len(coords) == 13:
             if float(coords[2]) < 0.5 and float(coords[3]) < 0.5:
                 is_box_format = True
                 bbox = coords[:4]
                 conf = float(coords[12])  # 提取真实置信度
             else:
                 is_box_format = False

        # 3. 如果长度是 14
        # GT格式: class xc yc x1 y1 x2 y2 x3 y3 x4 y4 w h xc yc (Roboflow OBB格式)
        #   => bbox = coords[0,1,10,11] = [xc, yc, w, h]
        # AI预测格式: class xc yc w h [kps×8] conf
        #   => bbox = coords[0,1,2,3] = [xc, yc, w, h]
        elif len(coords) == 14:
            # 判断是否是 GT 格式：最后两个值（coords[12], coords[13]）等于前两个（xc, yc）
            if abs(float(coords[12]) - float(coords[0])) < 0.001 and abs(float(coords[13]) - float(coords[1])) < 0.001:
                # GT Roboflow OBB 格式: xc yc [4角点] w h xc yc
                xc_val = float(coords[0])
                yc_val = float(coords[1])
                w_val  = float(coords[10])
                h_val  = float(coords[11])
                if w_val > 0 and h_val > 0:
                    is_box_format = True
                    bbox = [xc_val, yc_val, w_val, h_val]
            else:
                # AI预测格式: xc yc w h [kps×8] conf
                if float(coords[2]) < 0.5 and float(coords[3]) < 0.5:
                    is_box_format = True
                    bbox = coords[:4]
                    conf = float(coords[13])  # 最后一个是置信度

        # 4. 其他情况 (长度 8, 10, 12 等) 统统视为多边形
        else:
            is_box_format = False

        if is_box_format:
            # 标准 YOLO 或 AI 预测 (xc, yc, w, h)
            # 简单校验
            if bbox[2] <= 0 or bbox[3] <= 0: continue
            raw_targets.append({'class_id': cls_id, 'bbox': bbox, 'conf': conf})
        else:
            # 多边形格式处理...
            num_points = len(coords) // 2
            valid_coords = coords[:num_points*2]
            
            xs = valid_coords[0::2] # 偶数索引是 x
            ys = valid_coords[1::2] # 奇数索引是 y
            
            if len(xs) > 0:
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                
                w = x_max - x_min
                h = y_max - y_min
                xc = x_min + w / 2
                yc = y_min + h / 2
                
                if w <= 0.001 or h <= 0.001: continue
                
                bbox = [xc, yc, w, h]
                raw_targets.append({'class_id': cls_id, 'bbox': bbox, 'conf': 1.0})
            else:
                continue

    # 去重逻辑
    unique_targets = []
    for t in raw_targets:
        is_duplicate = False
        for ut in unique_targets:
            if t['class_id'] == ut['class_id']:
                if calculate_iou(t['bbox'], ut['bbox']) > 0.8:
                    is_duplicate = True
                    break
        if not is_duplicate:
            unique_targets.append(t)
            
    return unique_targets


def compare_targets(gt_targets, pred_targets, filename, verbose=False, iou_thresh=0.10):
    """
    对比 GT 与 Pred 标注，返回 (is_same: bool, reason: str)。

    匹配规则：
    - 单向匹配：每个 Pred 必须在 GT 中找到类别+IoU 均满足的对应项
    - GT 可以多于 Pred（允许 GT 标注了 AI 看不到的遮挡/背面装甲板）
    - 允许最多 2 个 Pred 未匹配（AI 可能检测到 GT 未标注的可见面）
    - Pred 比 GT 多超过 2 个时直接判 Diff
    """
    # GT 类别 ID（Roboflow 数据集定义，共 14 类）：
    # 蓝方: 0=B1, 1=B2, 2=B3, 3=B4, 4=B5, 5=BO(哨站), 6=BS(哨兵)
    # 红方: 7=R1, 8=R2, 9=R3, 10=R4, 11=R5, 12=RO(哨站), 13=RS(哨兵)
    #
    # AI 输出类别 ID（ai_detector_model.py 中 color_id*9 + class_id）：
    # 红方 color_id=0: 0=RO, 1=R1, 2=R2, 3=R3, 4=R4, 5=R5, 6=RS
    # 蓝方 color_id=1: 9=BO, 10=B1, 11=B2, 12=B3, 13=B4, 14=B5, 15=BS

    MAPPING_GT_TO_AI = {
        # Blue Group (GT 0-6) -> AI Blue (1) -> IDs 9-15
        0: 10,   # B1 ->  1*9 + 1 = 10
        1: 11,   # B2 ->  1*9 + 2 = 11
        2: 12,   # B3 ->  1*9 + 3 = 12
        3: 13,   # B4 ->  1*9 + 4 = 13
        4: 14,   # B5 ->  1*9 + 5 = 14
        5: 9,    # BO ->  1*9 + 0 = 9
        6: 15,   # BS ->  1*9 + 6 = 15
        
        # Red Group (GT 7-13) -> AI Red (0) -> IDs 0-6
        7: 1,    # R1 ->  0*9 + 1 = 1
        8: 2,    # R2 ->  0*9 + 2 = 2
        9: 3,    # R3 ->  0*9 + 3 = 3
        10: 4,   # R4 ->  0*9 + 4 = 4
        11: 5,   # R5 ->  0*9 + 5 = 5
        12: 0,   # RO ->  0*9 + 0 = 0
        13: 6    # RS ->  0*9 + 6 = 6
    }

    if verbose:
        print(f"\n--- Debugging: {filename} ---")
        print(f"GT Raw: {[t['class_id'] for t in gt_targets]}")
        print(f"Pred Raw: {[t['class_id'] for t in pred_targets]}")

    # 1. 检测坐标归一化问题
    gt_max_val = -1
    if gt_targets:
        gt_max_val = max([max(t['bbox']) for t in gt_targets])
    
    pred_max_val = -1
    if pred_targets:
        pred_max_val = max([max(t['bbox']) for t in pred_targets])

    if verbose:
        if gt_max_val > 1.5 and pred_max_val <= 1.0:
            print(f"[WARNING] GT coordinates seem ABSOLUTE (max={gt_max_val}), but Pred seems NORMALIZED (max={pred_max_val}). IoU will fail!")

    if len(gt_targets) == 0 and len(pred_targets) == 0:
        return True, "Both empty"

    # 如果 AI 检测到了东西，但 GT 完全没有标注 → 误检
    if len(gt_targets) == 0 and len(pred_targets) > 0:
        if verbose:
            print(f"FAIL: GT is empty but Pred has {len(pred_targets)} detections.")
        return False, "GT empty but Pred non-empty"

    # 如果 GT 有标注，但 AI 完全没检测到 → 漏检
    if len(pred_targets) == 0 and len(gt_targets) > 0:
        if verbose:
            print(f"FAIL: Pred is empty but GT has {len(gt_targets)} annotations.")
        return False, "Pred empty"

    # 如果 Pred 比 GT 多超过 2 个 → AI 严重过检，直接判 diff
    if len(pred_targets) > len(gt_targets) + 2:
        if verbose:
            print(f"FAIL: Pred ({len(pred_targets)}) > GT ({len(gt_targets)}) + 2, AI severely over-detected.")
        return False, "Pred > GT count"

    # 核心逻辑：单向匹配 —— 每个 Pred 尝试在 GT 中找到匹配
    # GT 可以多于 Pred（GT 标注了背面/遮挡的装甲板）
    # 允许最多 2 个 Pred 未匹配（AI 可能检测到 GT 未标注的可见面）
    if verbose:
        print(f"GT count={len(gt_targets)}, Pred count={len(pred_targets)} (up to 2 unmatched Pred allowed)")

    # 提前构建反向映射，避免在每次循环内重复构建
    MAPPING_AI_TO_GT = {v: k for k, v in MAPPING_GT_TO_AI.items()}
    matched_gts = [False] * len(gt_targets)
    unmatched_pred_count = 0

    for pred in pred_targets:
        expected_gt_id = MAPPING_AI_TO_GT.get(pred['class_id'])

        if expected_gt_id is None:
            if verbose: print(f"FAIL: Pred class {pred['class_id']} has no reverse mapping.")
            return False, f"Pred class {pred['class_id']} unmapped"

        found_match = False
        best_iou = -1.0

        for i, gt in enumerate(gt_targets):
            if matched_gts[i]: continue

            # ID check
            if gt['class_id'] != expected_gt_id:
                continue

            # IoU check
            iou = calculate_iou(gt['bbox'], pred['bbox'])
            if iou > best_iou: best_iou = iou

            if iou < iou_thresh:
                continue

            matched_gts[i] = True
            found_match = True
            break

        if not found_match:
            unmatched_pred_count += 1
            if verbose:
                print(f"UNMATCHED ({unmatched_pred_count}): Pred class {pred['class_id']} (Expect GT {expected_gt_id})")
                print(f"      Pred Box: {pred['bbox']}")
                print(f"      Best IoU with same class: {best_iou:.4f} (Thresh: {iou_thresh})")
                print(f"      GT Classes present: {[g['class_id'] for g in gt_targets]}")
                for i, g in enumerate(gt_targets):
                    iou_val = calculate_iou(pred['bbox'], g['bbox'])
                    print(f"        GT[{i}] class={g['class_id']}, box={g['bbox']}, IoU={iou_val:.4f}")
            if unmatched_pred_count > 2:
                if verbose:
                    print(f"FAIL: Too many unmatched Pred ({unmatched_pred_count} > 2).")
                return False, f"Too many unmatched Pred ({unmatched_pred_count})"

    return True, "Match"

def classify_dataset(gt_dir, pred_dir, image_dir, output_root, conf_thresh=0.6, iou_thresh=0.10):
    same_dir = os.path.join(output_root, "same_data")
    diff_dir = os.path.join(output_root, "diff_data")
    
    for d in [same_dir, diff_dir]:
        os.makedirs(os.path.join(d, "images"), exist_ok=True)
        os.makedirs(os.path.join(d, "labels"), exist_ok=True)

    gt_files = list(Path(gt_dir).glob("*.txt"))
    # 按文件名自然排序 (1, 2, ..., 10, ...)
    def natural_key(path):
        # 提取文件名开头的数字
        match = re.match(r"(\d+)", path.name)
        if match:
            return (0, int(match.group(1)))  # 使用元组确保类型一致
        return (1, path.name)  # 未匹配的排在后面

    gt_files.sort(key=natural_key)
    print(f"[Info] Found {len(gt_files)} ground truth labels.")
    print(f"[Debug] First 10 files: {[f.name for f in gt_files[:10]]}")
    
    counts = {"same": 0, "diff": 0}

    pbar = tqdm(gt_files, desc="Classifying")
    for gt_path in pbar:
        file_name = gt_path.name
        stem = gt_path.stem
        pred_path = os.path.join(pred_dir, file_name)
        
        image_path = None
        for ext in [".jpg", ".png", ".jpeg"]:
            temp_path = os.path.join(image_dir, stem + ext)
            if os.path.exists(temp_path):
                image_path = temp_path
                break
        
        if image_path is None:
            continue

        targets_gt_raw = parse_label_file(str(gt_path))
        targets_pred = parse_label_file(pred_path)

        # 过滤 GT 中的整机轮廓框和细长侧面框，仅保留装甲板级别标注
        # - 宽且薄 (w>0.3 且 h<0.15)：整机轮廓框，AI 不检测此类
        # - 极细长 (w/h>10)：侧面 OBB 框，不对应装甲板
        # - 近景大装甲板 (w>0.3 但 h 也大) 不受影响，正常保留
        def is_armor_plate(bbox):
            w, h = bbox[2], bbox[3]
            if w > 0.3 and h < 0.15:   # 宽且薄 → 整机轮廓，过滤
                return False
            if h > 0 and w / h > 10:   # 极细长 → 侧面OBB，过滤
                return False
            return True
        targets_gt = [t for t in targets_gt_raw if is_armor_plate(t['bbox'])]

        # GT 文件有内容但过滤后全部为大框/细长框（无装甲板级别标注）
        # 无法与 AI 结果比较，跳过该文件，不计入 same/diff
        if len(targets_gt) == 0 and len(targets_gt_raw) > 0:
            continue

        # 过滤低置信度的 AI 预测结果
        if conf_thresh > 0:
            targets_pred = [t for t in targets_pred if t.get('conf', 1.0) >= conf_thresh]

        is_same_pre_check, _ = compare_targets(targets_gt, targets_pred, file_name, verbose=False, iou_thresh=iou_thresh)
        
        # 如果判定为不同，打印完整的 GT 和 Pred 信息
        if not is_same_pre_check:
            tqdm.write(f"\n[DIFF] {file_name}")
            tqdm.write(f"  GT  ({len(targets_gt)} items):")
            for t in targets_gt:
                tqdm.write(f"    class={t['class_id']:2d}  box=[{t['bbox'][0]:.4f}, {t['bbox'][1]:.4f}, {t['bbox'][2]:.4f}, {t['bbox'][3]:.4f}]")
            tqdm.write(f"  Pred ({len(targets_pred)} items):")
            if len(targets_pred) == 0:
                tqdm.write(f"    (empty)")
            for t in targets_pred:
                tqdm.write(f"    class={t['class_id']:2d}  box=[{t['bbox'][0]:.4f}, {t['bbox'][1]:.4f}, {t['bbox'][2]:.4f}, {t['bbox'][3]:.4f}]  conf={t.get('conf', 1.0):.3f}")
            _, reason = compare_targets(targets_gt, targets_pred, file_name, verbose=True, iou_thresh=iou_thresh)
            tqdm.write(f"  => Reason: {reason}")

        is_same = is_same_pre_check
        
        dest_root = same_dir if is_same else diff_dir
        type_key = "same" if is_same else "diff"
        counts[type_key] += 1
        
        # 实时更新进度条后缀
        pbar.set_postfix(same=counts["same"], diff=counts["diff"])
        
        shutil.copy2(image_path, os.path.join(dest_root, "images", os.path.basename(image_path)))
        
        target_label_path = os.path.join(dest_root, "labels", file_name)
        if os.path.exists(pred_path):
            shutil.copy2(pred_path, target_label_path)
        else:
            with open(target_label_path, 'w') as f: pass

    # 生成说明文件
    for type_key, dir_path in [("same", same_dir), ("diff", diff_dir)]:
        readme_path = os.path.join(dir_path, "README.txt")
        count = counts[type_key]
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(f"Category: {type_key.upper()} Data\nTotal: {count}\n")
            if type_key == "diff":
                f.write("Action: Review labels/ to fix AI errors.\n")

    print(f"\n[Summary] Classification Complete.")
    print(f"  Same: {counts['same']}")
    print(f"  Diff: {counts['diff']}")
    print(f"  Output saved to: {output_root}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=str, required=True, help="Original manual labels directory")
    parser.add_argument("--pred", type=str, required=True, help="AI generated labels directory")
    parser.add_argument("--images", type=str, required=True, help="Original images directory")
    parser.add_argument("--output", type=str, default="docs/classified_output_dataset")
    parser.add_argument("--conf-thresh", type=float, default=0.6, help="Filter AI predictions below this confidence (default: 0.6)")
    parser.add_argument("--iou-thresh", type=float, default=0.10, help="IoU threshold for GT/Pred box matching (default: 0.10)")
    
    args = parser.parse_args()
    
    classify_dataset(args.gt, args.pred, args.images, args.output, args.conf_thresh, args.iou_thresh)
