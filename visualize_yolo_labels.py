#!/usr/bin/env python3
"""
YOLO formatındaki etiketleri görsellerin üzerine kutu olarak çizer ve kaydeder.
"""

import cv2
import os
from pathlib import Path

# Klasörler
images_dir = "honeycomb_dataset/images/train"
labels_dir = "honeycomb_dataset/labels/train"
output_dir = "honeycomb_dataset/visualized_labels"
classes_path = "honeycomb_dataset/labels/train/classes.txt"

os.makedirs(output_dir, exist_ok=True)

# Sınıf isimlerini oku
if os.path.exists(classes_path):
    with open(classes_path, "r") as f:
        class_names = [line.strip() for line in f.readlines()]
else:
    class_names = ["honeycomb_cell"]

def draw_yolo_boxes(image_path, label_path, class_names):
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    if not os.path.exists(label_path):
        return img  # Etiket yoksa orijinal görseli döndür
    with open(label_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, x, y, bw, bh = parts
            cls = int(float(cls))
            x, y, bw, bh = map(float, (x, y, bw, bh))
            # YOLO formatından piksel koordinatlarına çevir
            x1 = int((x - bw / 2) * w)
            y1 = int((y - bh / 2) * h)
            x2 = int((x + bw / 2) * w)
            y2 = int((y + bh / 2) * h)
            color = (0, 255, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = class_names[cls] if cls < len(class_names) else str(cls)
            cv2.putText(img, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return img

def main():
    image_files = list(Path(images_dir).glob("*.jpg"))
    print(f"Toplam {len(image_files)} görsel işlenecek...")
    for img_path in image_files:
        label_path = Path(labels_dir) / (img_path.stem + ".txt")
        vis_img = draw_yolo_boxes(img_path, label_path, class_names)
        out_path = Path(output_dir) / img_path.name
        cv2.imwrite(str(out_path), vis_img)
        print(f"Kaydedildi: {out_path}")
    print(f"Tüm görseller {output_dir} klasörüne kaydedildi.")

if __name__ == "__main__":
    main() 