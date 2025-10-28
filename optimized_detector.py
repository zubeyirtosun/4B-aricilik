#!/usr/bin/env python3
"""
Optimize Edilmiş Bal Gözü Tespiti - Hemen Kullanıma Hazır
=======================================================

Bu script, optimize edilmiş parametreler ve görüntü ön işleme ile
bal gözü tespiti yapar.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import argparse

class OptimizedHoneycombDetector:
    def __init__(self, model_path="runs/detect/train2/weights/best.pt"):
        self.model = YOLO(model_path)
        
        # Optimize edilmiş parametreler
        self.OPTIMIZED_CONF = 0.2
        self.OPTIMIZED_IOU = 0.5
        self.MAX_SIZE = 1000  # Maksimum görüntü boyutu
        
    def preprocess_image(self, image):
        """Görüntü ön işleme"""
        
        # Boyut optimizasyonu
        h, w = image.shape[:2]
        if h > self.MAX_SIZE or w > self.MAX_SIZE:
            scale = min(self.MAX_SIZE/h, self.MAX_SIZE/w)
            new_h, new_w = int(h * scale), int(w * scale)
            image = cv2.resize(image, (new_w, new_h))
        
        # Kontrast artırma
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def detect(self, image_path, save_result=True):
        """Bal gözü tespiti yap"""
        
        # Görüntüyü yükle
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Görüntü yüklenemedi: {image_path}")
            return None
        
        # Ön işleme
        processed_image = self.preprocess_image(image)
        
        # Tespit yap
        results = self.model(processed_image, conf=self.OPTIMIZED_CONF, iou=self.OPTIMIZED_IOU)
        
        # Sonuçları analiz et
        detections = len(results[0].boxes) if results[0].boxes is not None else 0
        
        print(f"🎯 {Path(image_path).name}: {detections} bal gözü tespit edildi")
        
        # Sonuçları kaydet
        if save_result:
            annotated_image = results[0].plot()
            output_path = f"optimized_detection_{Path(image_path).name}"
            cv2.imwrite(output_path, annotated_image)
            print(f"   📁 Sonuç kaydedildi: {output_path}")
        
        return results
    
    def batch_detect(self, image_folder, output_folder="optimized_results"):
        """Klasördeki tüm görüntüleri işle"""
        
        # Çıktı klasörünü oluştur
        Path(output_folder).mkdir(exist_ok=True)
        
        # Görüntüleri bul
        image_files = list(Path(image_folder).glob("*.jpg"))
        
        print(f"🔄 {len(image_files)} görüntü işleniyor...")
        
        total_detections = 0
        
        for img_path in image_files:
            # Tespit yap
            results = self.detect(str(img_path), save_result=False)
            
            if results and results[0].boxes is not None:
                detections = len(results[0].boxes)
                total_detections += detections
                
                # Sonuçları kaydet
                annotated_image = results[0].plot()
                output_path = Path(output_folder) / f"optimized_{img_path.name}"
                cv2.imwrite(str(output_path), annotated_image)
        
        print(f"✅ İşlem tamamlandı!")
        print(f"   📊 Toplam tespit: {total_detections}")
        print(f"   📁 Sonuçlar: {output_folder}")

def main():
    parser = argparse.ArgumentParser(description="Optimize edilmiş bal gözü tespiti")
    parser.add_argument("--image", help="Tek görüntü dosya yolu")
    parser.add_argument("--folder", help="Görüntü klasörü")
    parser.add_argument("--model", default="runs/detect/train2/weights/best.pt", help="Model dosya yolu")
    
    args = parser.parse_args()
    
    # Detector oluştur
    detector = OptimizedHoneycombDetector(args.model)
    
    if args.image:
        # Tek görüntü
        detector.detect(args.image)
    elif args.folder:
        # Klasör
        detector.batch_detect(args.folder)
    else:
        print("📋 Kullanım:")
        print("   Tek görüntü: python optimized_detector.py --image image.jpg")
        print("   Klasör: python optimized_detector.py --folder images/")
        print("   Model: python optimized_detector.py --model path/to/model.pt")

if __name__ == "__main__":
    main()
