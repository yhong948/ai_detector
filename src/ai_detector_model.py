#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Auto Labeling Tool for Armor Detector
======================================
此脚本提取了 ai_detector.cpp 中的核心推理逻辑，用于自动标注数据集。
它可以加载 OpenVINO/ONNX 模型，批量推理图片，并生成包含装甲板关键点信息的标签文件。
"""

import os
import cv2
import numpy as np
import openvino.runtime as ov
from pathlib import Path
import argparse
from tqdm import tqdm  # 引入进度条库

# ================= 核心模型类 (提取自 C++ AiDetector) =================
class ArmorDetectorAutoLabeler:
    def __init__(self, model_path, device_name="CPU", conf_thresh=0.5, nms_thresh=0.45):
        self.core = ov.Core()
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        
        print(f"[Info] Loading model from: {model_path}")
        self.model = self.core.read_model(model_path)
        
        # 编译模型
        self.compiled_model = self.core.compile_model(self.model, device_name)
        self.infer_request = self.compiled_model.create_infer_request()
        self.input_layer = self.compiled_model.input(0)
        self.output_layer = self.compiled_model.output(0)
        
        # 自动推断模型输入尺寸 (默认 416x416 如果是动态Shape)
        _, _, self.model_h, self.model_w = self.input_layer.shape
        if self.model_h == -1 or self.model_h == 0: self.model_h = 416
        if self.model_w == -1 or self.model_w == 0: self.model_w = 416
            
        print(f"[Info] Model input shape assumed: {self.model_w}x{self.model_h}")

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def preprocess(self, img):
        # 1. Resize -> 2. BGR2RGB -> 3. Normalize (0-1) -> 4. HWC-NCHW
        resized_img = cv2.resize(img, (self.model_w, self.model_h))
        rgb_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)
        input_data = rgb_img.astype(np.float32) / 255.0
        input_data = input_data.transpose(2, 0, 1)
        return np.expand_dims(input_data, 0)

    def infer_and_process(self, img):
        """执行推理并返回结果列表 (复刻 NMS 和 过滤逻辑)"""
        original_h, original_w = img.shape[:2]
        input_tensor = self.preprocess(img)
        
        # 推理
        results = self.infer_request.infer({self.input_layer: input_tensor})
        output = results[self.output_layer][0] # [25200, 22]
        
        detections = []
        confidences = []
        boxes = []
        
        scale_x = original_w / self.model_w
        scale_y = original_h / self.model_h
        
        for i in range(output.shape[0]):
            row = output[i]
            conf = self.sigmoid(row[8])
            if conf < self.conf_thresh: continue
                
            color_scores = row[9:13]  # Red, Blue, None, Purple
            class_scores = row[13:22] # Outpost, 1-5, Guard, Base
            
            color_id = np.argmax(color_scores)
            class_id = np.argmax(class_scores)
            
            if color_id == 2 or color_id == 3: continue # 过滤灰色/紫色

            # 强制映射: 0=红 (Red), 1=蓝 (Blue)
            # 原模型 (OpenVINO/C++) 输出习惯通常是: 0=蓝, 1=红
            # 所以我们需要交换一下，以符合用户要求的 "0是红且1是蓝"
            if color_id == 0:   # Model Blue
                color_id = 1    # User Blue
            elif color_id == 1: # Model Red
                color_id = 0    # User Red
            
            # 解析关键点 Landmarks (x1,y1...x4,y4)
            landmarks = []
            for j in range(0, 8, 2):
                x = row[j] * scale_x
                y = row[j+1] * scale_y
                landmarks.append((x, y))
            
            # 转换为 NMS 需要的 bbox
            pts = np.array(landmarks, dtype=np.float32)
            x_min, y_min = np.min(pts, axis=0)
            w = np.max(pts[:,0]) - x_min
            h = np.max(pts[:,1]) - y_min
            
            boxes.append([int(x_min), int(y_min), int(w), int(h)])
            confidences.append(float(class_scores[class_id]))
            
            detections.append({
                "landmarks": landmarks,
                "bbox": [x_min + w/2, y_min + h/2, w, h], # x_center, y_center, w, h
                "color_id": color_id,
                "class_id": class_id,
                "conf": conf
            })
            
        # NMS 非极大值抑制
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_thresh, self.nms_thresh)
        return [detections[i] for i in indices.flatten()] if len(indices) > 0 else []

def generate_labels(detector, images_dir, output_dir=None):
    img_path_list = list(Path(images_dir).glob("*.jpg")) + list(Path(images_dir).glob("*.png"))
    if not img_path_list: print("[Error] No images found."); return

    if output_dir is None: output_dir = os.path.join(images_dir, "labels_auto")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"[Info] Processing {len(img_path_list)} images to {output_dir}")
    
    # 使用 tqdm 包装循环，显示进度条
    for img_path in tqdm(img_path_list, unit="img", desc="Inferencing"):
        img = cv2.imread(str(img_path))
        if img is None: continue
        h_img, w_img = img.shape[:2]
        
        results = detector.infer_and_process(img)
        label_lines = []
        for res in results:
            # ID = 颜色(0/1) * 9 + 数字(0-8)
            unique_class_id = res['color_id'] * 9 + res['class_id']
            
            # 归一化 Box
            n_xc, n_yc, n_w, n_h = [x / side for x, side in zip(res['bbox'], [w_img, h_img, w_img, h_img])]
            
            # 归一化 Keypoints
            # 关键点展平: x1 y1 x2 y2 x3 y3 x4 y4
            kps_flat = []
            for kp in res['landmarks']:
                kps_flat.append(kp[0]/w_img)
                kps_flat.append(kp[1]/h_img)
            
            # 如果关键点不足4个点(8个值)，补0；虽然前面的逻辑保证了4个点，但为了安全
            while len(kps_flat) < 8:
                kps_flat.append(0.0)
            
            kps_str = " ".join([f"{v:.6f}" for v in kps_flat])
            
            # YOLO 格式: id xc yc w h pt1x pt1y ... pt4y conf
            # 注意: 中间加一个空格
            label_lines.append(f"{unique_class_id} {n_xc:.6f} {n_yc:.6f} {n_w:.6f} {n_h:.6f} {kps_str} {res['conf']:.4f}")
            
        with open(os.path.join(output_dir, img_path.stem + ".txt"), "w") as f:
            f.write("\n".join(label_lines))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="ONNX model path")
    parser.add_argument("--images", type=str, required=True, help="Images directory")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    
    detector = ArmorDetectorAutoLabeler(args.model)
    generate_labels(detector, args.images, args.output)