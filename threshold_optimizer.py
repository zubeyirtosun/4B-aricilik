#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CONFIDENCE THRESHOLD OPTİMİZASYONU
En hızlı doğruluk artırma yöntemi - hiç eğitim gerektirmez!
"""

import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
import json
from pathlib import Path
import pandas as pd

class ThresholdOptimizer:
    def __init__(self, model_path, test_images_dir):
        """
        Threshold optimizasyon sınıfı
        
        Args:
            model_path: Model dosya yolu
            test_images_dir: Test görüntüleri klasörü
        """
        self.model = YOLO(model_path)
        self.test_images_dir = Path(test_images_dir)
        self.results = []
    
    def test_threshold(self, threshold, max_images=50):
        """
        Belirli threshold ile test yap
        
        Args:
            threshold: Test edilecek confidence threshold
            max_images: Test edilecek maksimum görüntü sayısı
        """
        image_files = list(self.test_images_dir.glob("*.jpg"))[:max_images]
        
        detections = 0
        total_confidence = 0
        detection_count = 0
        images_with_detection = 0
        
        for image_path in image_files:
            results = self.model(str(image_path), conf=threshold, verbose=False)
            
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                img_detections = len(boxes)
                
                if img_detections > 0:
                    images_with_detection += 1
                    detections += img_detections
                    
                    # Confidence score'ları topla
                    for box in boxes:
                        total_confidence += float(box.conf[0])
                        detection_count += 1
        
        # İstatistikleri hesapla
        detection_rate = (images_with_detection / len(image_files)) * 100
        avg_confidence = (total_confidence / detection_count) * 100 if detection_count > 0 else 0
        avg_detections_per_image = detections / len(image_files)
        
        return {
            'threshold': threshold,
            'detection_rate': detection_rate,
            'avg_confidence': avg_confidence,
            'total_detections': detections,
            'images_with_detection': images_with_detection,
            'total_images': len(image_files),
            'avg_detections_per_image': avg_detections_per_image
        }
    
    def optimize_threshold(self, threshold_range=(0.1, 0.8), step=0.05, max_images=50):
        """
        Optimal threshold bul
        
        Args:
            threshold_range: Test edilecek threshold aralığı
            step: Adım büyüklüğü
            max_images: Test edilecek maksimum görüntü sayısı
        """
        print("🔍 Threshold optimizasyonu başlıyor...")
        print(f"📸 Test edilecek görüntü sayısı: {max_images}")
        print(f"⚙️ Threshold aralığı: {threshold_range[0]} - {threshold_range[1]}")
        print("="*60)
        
        # Threshold'ları test et
        thresholds = np.arange(threshold_range[0], threshold_range[1], step)
        
        for i, threshold in enumerate(thresholds):
            print(f"⏳ {i+1:2d}/{len(thresholds)}: Threshold {threshold:.2f} test ediliyor...", end=" ")
            
            result = self.test_threshold(threshold, max_images)
            self.results.append(result)
            
            print(f"| {result['detection_rate']:5.1f}% tespit | {result['avg_confidence']:5.1f}% güven")
        
        print("="*60)
        
        # En iyi threshold'u bul
        best_result = max(self.results, key=lambda x: x['detection_rate'] * x['avg_confidence'])
        
        print("🏆 OPTİMAL THRESHOLD BULUNDU!")
        print(f"✅ En iyi threshold: {best_result['threshold']:.2f}")
        print(f"📊 Tespit oranı: {best_result['detection_rate']:.1f}%")
        print(f"🎯 Ortalama güven: {best_result['avg_confidence']:.1f}%")
        print(f"🍯 Toplam tespit: {best_result['total_detections']}")
        
        return best_result
    
    def create_comparison_plot(self):
        """
        Threshold karşılaştırma grafiği oluştur
        """
        if not self.results:
            print("❌ Henüz test sonucu yok!")
            return
        
        df = pd.DataFrame(self.results)
        
        # Grafik oluştur
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('🔍 Confidence Threshold Optimizasyon Sonuçları', fontsize=16, fontweight='bold')
        
        # Tespit oranı
        ax1.plot(df['threshold'], df['detection_rate'], 'b-o', linewidth=2, markersize=6)
        ax1.set_xlabel('Confidence Threshold')
        ax1.set_ylabel('Tespit Oranı (%)')
        ax1.set_title('🎯 Tespit Oranı vs Threshold')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 100)
        
        # Ortalama güven
        ax2.plot(df['threshold'], df['avg_confidence'], 'g-o', linewidth=2, markersize=6)
        ax2.set_xlabel('Confidence Threshold')
        ax2.set_ylabel('Ortalama Güven (%)')
        ax2.set_title('💪 Ortalama Güven vs Threshold')
        ax2.grid(True, alpha=0.3)
        
        # Toplam tespit sayısı
        ax3.plot(df['threshold'], df['total_detections'], 'r-o', linewidth=2, markersize=6)
        ax3.set_xlabel('Confidence Threshold')
        ax3.set_ylabel('Toplam Tespit Sayısı')
        ax3.set_title('🍯 Toplam Tespit vs Threshold')
        ax3.grid(True, alpha=0.3)
        
        # Kombine skor (tespit_oranı * güven)
        combo_score = df['detection_rate'] * df['avg_confidence'] / 100
        ax4.plot(df['threshold'], combo_score, 'purple', linewidth=2, marker='o', markersize=6)
        ax4.set_xlabel('Confidence Threshold')
        ax4.set_ylabel('Kombine Skor')
        ax4.set_title('🏆 Kombine Skor (Tespit × Güven)')
        ax4.grid(True, alpha=0.3)
        
        # En iyi noktayı işaretle
        best_idx = combo_score.argmax()
        best_threshold = df.iloc[best_idx]['threshold']
        ax4.axvline(x=best_threshold, color='red', linestyle='--', linewidth=2)
        ax4.text(best_threshold, combo_score.iloc[best_idx], 
                f'  En İyi: {best_threshold:.2f}', 
                verticalalignment='bottom', fontweight='bold', color='red')
        
        plt.tight_layout()
        plt.savefig('threshold_optimization_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self, filename="threshold_optimization_results.json"):
        """
        Sonuçları JSON dosyasına kaydet
        """
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        
        # CSV de kaydet
        df = pd.DataFrame(self.results)
        df.to_csv(filename.replace('.json', '.csv'), index=False)
        
        print(f"📁 Sonuçlar kaydedildi: {filename}")

def test_current_vs_optimized():
    """
    Mevcut threshold vs optimize edilmiş threshold karşılaştırması
    """
    print("🔄 MEVCUT vs OPTİMİZE EDİLMİŞ KARŞILAŞTIRMA")
    print("="*60)
    
    # 2023 görüntüleri ile test
    optimizer = ThresholdOptimizer(
        model_path="runs/detect/train2/weights/best.pt",
        test_images_dir="2023"
    )
    
    # Optimal threshold bul
    best_result = optimizer.optimize_threshold(
        threshold_range=(0.1, 0.7),
        step=0.05,
        max_images=30  # Hızlı test için
    )
    
    # Mevcut threshold (0.5) ile karşılaştır
    current_result = optimizer.test_threshold(0.5, max_images=30)
    
    print("\n" + "="*60)
    print("📊 KARŞILAŞTIRMA SONUÇLARI:")
    print("="*60)
    
    print(f"📍 MEVCUT (0.5):          {current_result['detection_rate']:5.1f}% tespit | {current_result['avg_confidence']:5.1f}% güven")
    print(f"🚀 OPTİMİZE ({best_result['threshold']:.2f}):     {best_result['detection_rate']:5.1f}% tespit | {best_result['avg_confidence']:5.1f}% güven")
    
    improvement = best_result['detection_rate'] - current_result['detection_rate']
    print(f"📈 İYİLEŞTİRME:           +{improvement:5.1f}% tespit oranı artışı")
    
    if improvement > 5:
        print("🎉 MÜKEMMEL! Önemli bir iyileştirme elde edildi!")
    elif improvement > 2:
        print("✅ İYİ! Makul bir iyileştirme var.")
    else:
        print("⚠️ DÜŞÜK: Az iyileştirme, başka yöntemleri dene.")
    
    # Grafik oluştur
    optimizer.create_comparison_plot()
    optimizer.save_results()
    
    return best_result

def main():
    """Ana fonksiyon"""
    print("🎯 CONFIDENCE THRESHOLD OPTİMİZASYONU")
    print("Hiç eğitim gerektirmeden doğruluğu artırmanın en hızlı yolu!")
    print("="*70)
    
    # Test yap
    best_result = test_current_vs_optimized()
    
    print("\n🎯 ÖNERİLER:")
    print(f"1. ✅ Modelini {best_result['threshold']:.2f} threshold ile kullan")
    print("2. 🔄 2023 görüntülerinden 10-20 tanesi etiketle ve fine-tuning yap")  
    print("3. 📊 YOLOv8s modelini dene (daha büyük, daha doğru)")
    print("4. 🎪 Daha fazla çeşitli görüntü toplayıp dataset'i genişlet")

if __name__ == "__main__":
    main() 