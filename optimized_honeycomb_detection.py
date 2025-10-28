#!/usr/bin/env python3
"""
Optimize Edilmiş Bal Gözü Tespiti
================================

Bu script, optimize edilmiş parametrelerle bal gözü tespiti yapar.
"""

from ultralytics import YOLO
import cv2
import numpy as np

def detect_honeycomb_optimized(image_path, model_path="runs/detect/train2/weights/best.pt"):
    """
    Optimize edilmiş parametrelerle bal gözü tespiti
    
    Args:
        image_path: Görüntü dosya yolu
        model_path: Model dosya yolu
    
    Returns:
        results: YOLO detection sonuçları
    """
    
    # Model yükle
    model = YOLO(model_path)
    
    # Görüntüyü yükle
    img = cv2.imread(image_path)
    
    # Optimize edilmiş parametreler
    OPTIMIZED_CONF = 0.35  # En iyi confidence threshold
    OPTIMIZED_IOU = 0.6    # En iyi IoU threshold
    
    # Tahmin yap
    results = model(img, conf=OPTIMIZED_CONF, iou=OPTIMIZED_IOU)
    
    return results

def process_batch_optimized(image_folder, output_folder="optimized_results"):
    """
    Klasördeki tüm görüntüleri optimize edilmiş parametrelerle işle
    
    Args:
        image_folder: Görüntü klasörü
        output_folder: Çıktı klasörü
    """
    
    import os
    from pathlib import Path
    
    # Çıktı klasörünü oluştur
    Path(output_folder).mkdir(exist_ok=True)
    
    # Model yükle
    model = YOLO("runs/detect/train2/weights/best.pt")
    
    # Optimize edilmiş parametreler
    OPTIMIZED_CONF = 0.35
    OPTIMIZED_IOU = 0.6
    
    # Görüntüleri işle
    image_files = list(Path(image_folder).glob("*.jpg"))
    
    for img_path in image_files:
        print(f"İşleniyor: {img_path.name}")
        
        # Görüntüyü yükle
        img = cv2.imread(str(img_path))
        
        # Tahmin yap
        results = model(img, conf=OPTIMIZED_CONF, iou=OPTIMIZED_IOU)
        
        # Sonuçları çiz
        annotated_img = results[0].plot()
        
        # Kaydet
        output_path = Path(output_folder) / f"optimized_{img_path.name}"
        cv2.imwrite(str(output_path), annotated_img)
    
    print(f"✅ {len(image_files)} görüntü işlendi ve {output_folder} klasörüne kaydedildi.")

if __name__ == "__main__":
    # Tek görüntü test
    # results = detect_honeycomb_optimized("test_image.jpg")
    # print(f"Tespit edilen bal gözü sayısı: {len(results[0].boxes)}")
    
    # Batch işleme
    # process_batch_optimized("test_images/")
    
    print("Optimize edilmiş bal gözü tespiti hazır!")
