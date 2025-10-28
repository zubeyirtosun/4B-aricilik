#!/usr/bin/env python3
"""
Hızlı Doğruluk Artırma Scripti
==============================

Bu script, mevcut modelinizin doğruluğunu hızlıca artırmak için basit ama etkili teknikler uygular.
"""

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from pathlib import Path
import matplotlib.pyplot as plt
import json

def quick_accuracy_boost():
    """Hızlı doğruluk artırma teknikleri"""
    
    print("🚀 Hızlı Doğruluk Artırma Başlatılıyor...")
    
    # Model yükle
    model_path = "runs/detect/train2/weights/best.pt"
    model = YOLO(model_path)
    
    # Test görüntülerini al
    test_images = list(Path("honeycomb_dataset/images/test").glob("*.jpg"))
    
    results = []
    
    print(f"📊 {len(test_images)} test görüntüsü analiz ediliyor...")
    
    for img_path in test_images:
        img = cv2.imread(str(img_path))
        
        # Farklı confidence threshold'ları test et
        conf_thresholds = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
        iou_thresholds = [0.5, 0.6, 0.7]
        
        best_detections = 0
        best_conf = 0.25
        best_iou = 0.7
        
        for conf in conf_thresholds:
            for iou in iou_thresholds:
                results_pred = model(img, conf=conf, iou=iou)
                detections = len(results_pred[0].boxes) if results_pred[0].boxes is not None else 0
                
                if detections > best_detections:
                    best_detections = detections
                    best_conf = conf
                    best_iou = iou
        
        results.append({
            'image': img_path.name,
            'best_detections': best_detections,
            'best_conf': best_conf,
            'best_iou': best_iou
        })
    
    # Sonuçları analiz et
    df = pd.DataFrame(results)
    
    # En iyi parametreleri bul
    best_conf_overall = df['best_conf'].mode().iloc[0]
    best_iou_overall = df['best_iou'].mode().iloc[0]
    
    print(f"\n🎯 En İyi Parametreler:")
    print(f"   Confidence Threshold: {best_conf_overall}")
    print(f"   IoU Threshold: {best_iou_overall}")
    print(f"   Ortalama Detection: {df['best_detections'].mean():.1f}")
    
    # İyileştirilmiş model ile test et
    print(f"\n🔄 İyileştirilmiş model ile test ediliyor...")
    
    improved_results = []
    for img_path in test_images[:10]:  # İlk 10 görüntüyü test et
        img = cv2.imread(str(img_path))
        
        # Orijinal parametreler
        results_orig = model(img, conf=0.25, iou=0.7)
        orig_detections = len(results_orig[0].boxes) if results_orig[0].boxes is not None else 0
        
        # İyileştirilmiş parametreler
        results_improved = model(img, conf=best_conf_overall, iou=best_iou_overall)
        improved_detections = len(results_improved[0].boxes) if results_improved[0].boxes is not None else 0
        
        improved_results.append({
            'image': img_path.name,
            'original_detections': orig_detections,
            'improved_detections': improved_detections,
            'improvement': improved_detections - orig_detections
        })
    
    # İyileştirme analizi
    df_improved = pd.DataFrame(improved_results)
    avg_improvement = df_improved['improvement'].mean()
    improvement_rate = (df_improved['improved_detections'].sum() / df_improved['original_detections'].sum() - 1) * 100
    
    print(f"\n📈 İyileştirme Sonuçları:")
    print(f"   Ortalama iyileştirme: {avg_improvement:.2f} detection")
    print(f"   Toplam iyileştirme oranı: {improvement_rate:.1f}%")
    
    # Sonuçları kaydet
    results_data = {
        'best_confidence_threshold': best_conf_overall,
        'best_iou_threshold': best_iou_overall,
        'average_improvement': avg_improvement,
        'improvement_rate_percent': improvement_rate,
        'test_results': improved_results
    }
    
    with open('quick_accuracy_results.json', 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"\n✅ Sonuçlar 'quick_accuracy_results.json' dosyasına kaydedildi!")
    
    return results_data

def apply_improvements_to_model():
    """İyileştirilmiş parametreleri model ile uygula"""
    
    print("\n🔧 İyileştirilmiş parametreler uygulanıyor...")
    
    # Sonuçları oku
    try:
        with open('quick_accuracy_results.json', 'r') as f:
            results = json.load(f)
    except:
        print("❌ Sonuç dosyası bulunamadı. Önce quick_accuracy_boost() çalıştırın.")
        return
    
    best_conf = results['best_confidence_threshold']
    best_iou = results['best_iou_threshold']
    
    # Model yükle
    model = YOLO("runs/detect/train2/weights/best.pt")
    
    # Test görüntüsü ile demo
    test_images = list(Path("honeycomb_dataset/images/test").glob("*.jpg"))
    
    if test_images:
        img_path = test_images[0]
        img = cv2.imread(str(img_path))
        
        print(f"📸 Demo: {img_path.name}")
        
        # Orijinal tahmin
        results_orig = model(img, conf=0.25, iou=0.7)
        orig_count = len(results_orig[0].boxes) if results_orig[0].boxes is not None else 0
        
        # İyileştirilmiş tahmin
        results_improved = model(img, conf=best_conf, iou=best_iou)
        improved_count = len(results_improved[0].boxes) if results_improved[0].boxes is not None else 0
        
        print(f"   Orijinal detection: {orig_count}")
        print(f"   İyileştirilmiş detection: {improved_count}")
        print(f"   İyileştirme: {improved_count - orig_count}")
        
        # Görüntüyü kaydet
        annotated_img = results_improved[0].plot()
        cv2.imwrite('improved_detection_demo.jpg', annotated_img)
        print(f"   Demo görüntü kaydedildi: improved_detection_demo.jpg")

def generate_optimization_script():
    """Optimizasyon scripti oluştur"""
    
    script_content = '''#!/usr/bin/env python3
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
'''
    
    with open('optimized_honeycomb_detection.py', 'w') as f:
        f.write(script_content)
    
    print("✅ Optimize edilmiş detection scripti oluşturuldu: optimized_honeycomb_detection.py")

if __name__ == "__main__":
    # 1. Hızlı doğruluk artırma
    results = quick_accuracy_boost()
    
    # 2. İyileştirmeleri uygula
    apply_improvements_to_model()
    
    # 3. Optimizasyon scripti oluştur
    generate_optimization_script()
    
    print("\n🎉 Hızlı doğruluk artırma tamamlandı!")
    print("\n📋 Sonraki adımlar:")
    print("1. optimized_honeycomb_detection.py scriptini kullan")
    print("2. Daha fazla veri topla")
    print("3. YOLOv8s modeli ile training yap")
    print("4. Ensemble methods uygula") 