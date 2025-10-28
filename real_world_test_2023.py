#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2023 YILI GÖRÜNTÜLER İLE REAL-WORLD TEST
Eğitim setinde olmayan gerçek bal peteği görüntülerini test eder
"""

import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO
import json
from datetime import datetime
import pandas as pd

class RealWorldTester2023:
    def __init__(self, model_path, output_dir="real_world_test_2023_results"):
        """
        2023 yılı görüntüleri için real-world test sınıfı
        
        Args:
            model_path: Eğitilmiş model dosyası
            output_dir: Çıktı klasörü
        """
        self.model = YOLO(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Alt klasörler oluştur
        (self.output_dir / "detections").mkdir(exist_ok=True)
        (self.output_dir / "high_confidence").mkdir(exist_ok=True)
        (self.output_dir / "low_confidence").mkdir(exist_ok=True)
        (self.output_dir / "no_detections").mkdir(exist_ok=True)
        (self.output_dir / "multiple_detections").mkdir(exist_ok=True)
        
        # Sonuçları sakla
        self.results = []
        
        # Renk paleti
        self.colors = {
            'high_conf': (0, 255, 0),      # Yeşil - Yüksek confidence
            'medium_conf': (0, 255, 255),  # Cyan - Orta confidence  
            'low_conf': (0, 165, 255),     # Turuncu - Düşük confidence
            'background': (255, 255, 255)  # Beyaz - Arka plan
        }
    
    def get_confidence_color(self, confidence):
        """Confidence değerine göre renk seç"""
        if confidence >= 0.8:
            return self.colors['high_conf']
        elif confidence >= 0.5:
            return self.colors['medium_conf']
        else:
            return self.colors['low_conf']
    
    def get_confidence_category(self, confidence):
        """Confidence kategorisi belirle"""
        if confidence >= 0.8:
            return "YÜKSEK"
        elif confidence >= 0.5:
            return "ORTA"
        else:
            return "DÜŞÜK"
    
    def draw_bbox_with_label(self, img, bbox, label, color, thickness=3):
        """
        Bounding box ve label çiz
        """
        x1, y1, x2, y2 = bbox
        
        # Bounding box çiz
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        
        # Label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(img, (x1, y1 - label_size[1] - 15), 
                     (x1 + label_size[0] + 10, y1), color, -1)
        
        # Label text
        cv2.putText(img, label, (x1 + 5, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return img
    
    def add_title_and_stats(self, img, filename, detection_count, avg_confidence, max_confidence):
        """
        Görüntüye başlık ve istatistikler ekle
        """
        # Başlık için alan oluştur
        title_height = 120
        title_img = np.ones((title_height, img.shape[1], 3), dtype=np.uint8) * 240
        
        # Ana başlık
        main_title = f"🍯 2023 YILI REAL-WORLD TEST - {filename}"
        cv2.putText(title_img, main_title, (20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        
        # İstatistikler
        stats_line1 = f"Tespit Edilen: {detection_count} adet bal gozu"
        stats_line2 = f"Ortalama Guven: {avg_confidence:.1f}% | En Yuksek: {max_confidence:.1f}%"
        
        cv2.putText(title_img, stats_line1, (20, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 0), 2)
        cv2.putText(title_img, stats_line2, (20, 85), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 0, 100), 2)
        
        # Birleştir
        return np.vstack([title_img, img])
    
    def test_single_image(self, image_path, save_results=True):
        """
        Tek görüntü için test yap
        
        Args:
            image_path: Görüntü dosya yolu
            save_results: Sonuçları kaydet
        Returns:
            Test sonuçları
        """
        # Görüntüyü yükle
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"❌ Görüntü yüklenemedi: {image_path}")
            return None
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Model tahmini
        results = self.model(image_path, verbose=False)
        
        detections = []
        annotated_img = img_rgb.copy()
        
        if len(results) > 0 and results[0].boxes is not None:
            for i, box in enumerate(results[0].boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0].cpu().numpy())
                
                # Confidence > 0.3 olan tespitleri kaydet
                if conf > 0.3:
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': conf,
                        'area': (x2-x1) * (y2-y1)
                    })
                    
                    # Görsel üzerinde işaretle
                    color = self.get_confidence_color(conf)
                    conf_category = self.get_confidence_category(conf)
                    label = f"Bal Gozu #{i+1} - {conf_category} ({conf:.2f})"
                    
                    annotated_img = self.draw_bbox_with_label(
                        annotated_img, [x1, y1, x2, y2], label, color
                    )
        
        # İstatistikleri hesapla
        detection_count = len(detections)
        avg_confidence = np.mean([d['confidence'] for d in detections]) * 100 if detections else 0
        max_confidence = max([d['confidence'] for d in detections]) * 100 if detections else 0
        total_area = sum([d['area'] for d in detections]) if detections else 0
        
        # Başlık ve istatistikler ekle
        filename = Path(image_path).name
        final_img = self.add_title_and_stats(
            annotated_img, filename, detection_count, avg_confidence, max_confidence
        )
        
        # Sonuçları kategorize et ve kaydet
        if save_results:
            self.save_categorized_result(final_img, filename, detection_count, avg_confidence)
        
        # Sonuç verilerini döndür
        result = {
            'filename': filename,
            'detection_count': detection_count,
            'avg_confidence': avg_confidence,
            'max_confidence': max_confidence,
            'total_area': total_area,
            'detections': detections,
            'image_size': f"{img.shape[1]}x{img.shape[0]}"
        }
        
        return result
    
    def save_categorized_result(self, img, filename, detection_count, avg_confidence):
        """
        Sonuçları kategoriye göre kaydet
        """
        filename_base = Path(filename).stem
        
        # Ana detections klasörüne kaydet
        main_path = self.output_dir / "detections" / f"{filename_base}_detected.jpg"
        cv2.imwrite(str(main_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        # Kategoriye göre ayrı klasörlere de kaydet
        if detection_count == 0:
            # Hiç tespit yok
            cat_path = self.output_dir / "no_detections" / f"{filename_base}_no_detection.jpg"
        elif detection_count >= 5:
            # Çoklu tespit
            cat_path = self.output_dir / "multiple_detections" / f"{filename_base}_multiple.jpg"
        elif avg_confidence >= 80:
            # Yüksek güven
            cat_path = self.output_dir / "high_confidence" / f"{filename_base}_high_conf.jpg"
        else:
            # Düşük/orta güven  
            cat_path = self.output_dir / "low_confidence" / f"{filename_base}_low_conf.jpg"
        
        cv2.imwrite(str(cat_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    def test_all_images(self, images_dir):
        """
        Tüm görüntüleri test et
        
        Args:
            images_dir: Görüntülerin bulunduğu klasör
        """
        images_dir = Path(images_dir)
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.JPG"))
        
        print(f"🔍 2023 yılı görüntüleri test ediliyor...")
        print(f"📸 Toplam görüntü: {len(image_files)}")
        print("="*60)
        
        for i, image_path in enumerate(image_files):
            print(f"⏳ {i+1:3d}/{len(image_files)}: {image_path.name[:30]:<30}", end=" ")
            
            result = self.test_single_image(image_path)
            if result:
                self.results.append(result)
                detection_count = result['detection_count']
                avg_conf = result['avg_confidence']
                print(f"| {detection_count:2d} tespit | {avg_conf:5.1f}% güven")
            else:
                print("| HATA")
        
        print("="*60)
        print(f"✅ Test tamamlandı! {len(self.results)} görüntü işlendi.")
    
    def generate_comprehensive_report(self):
        """
        Kapsamlı analiz raporu oluştur
        """
        if not self.results:
            print("❌ Analiz edilecek sonuç bulunamadı!")
            return
        
        df = pd.DataFrame(self.results)
        
        # Genel istatistikler
        total_images = len(df)
        total_detections = df['detection_count'].sum()
        avg_detections_per_image = df['detection_count'].mean()
        
        # Kategorik analizler
        no_detection = len(df[df['detection_count'] == 0])
        single_detection = len(df[df['detection_count'] == 1])
        multiple_detection = len(df[df['detection_count'] > 1])
        high_confidence_images = len(df[df['avg_confidence'] >= 80])
        
        # En iyi sonuçlar
        best_image = df.loc[df['detection_count'].idxmax()] if total_detections > 0 else None
        highest_confidence = df.loc[df['max_confidence'].idxmax()] if total_detections > 0 else None
        
        # JSON rapor
        report_data = {
            'test_date': datetime.now().isoformat(),
            'dataset': '2023_yili_gorselleri',
            'model': 'YOLOv8n_honeycomb_v1.0',
            'statistics': {
                'total_images': int(total_images),
                'total_detections': int(total_detections),
                'avg_detections_per_image': float(round(avg_detections_per_image, 2)),
                'images_with_no_detection': int(no_detection),
                'images_with_single_detection': int(single_detection),
                'images_with_multiple_detection': int(multiple_detection),
                'high_confidence_images': int(high_confidence_images),
                'detection_rate': float(round((total_images - no_detection) / total_images * 100, 1)),
                'avg_confidence_all': float(round(df['avg_confidence'].mean(), 1))
            },
            'best_results': {
                'most_detections': {
                    'filename': str(best_image['filename']) if best_image is not None else None,
                    'count': int(best_image['detection_count']) if best_image is not None else 0
                },
                'highest_confidence': {
                    'filename': str(highest_confidence['filename']) if highest_confidence is not None else None,
                    'confidence': float(round(highest_confidence['max_confidence'], 1)) if highest_confidence is not None else 0.0
                }
            }
        }
        
        # JSON dosyasını kaydet
        with open(self.output_dir / "comprehensive_report.json", 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)
        
        # CSV detaylı sonuçlar
        df.to_csv(self.output_dir / "detailed_results.csv", index=False)
        
        # Markdown rapor
        self.create_markdown_report(report_data, df)
        
        # Konsol raporu
        self.print_console_report(report_data)
        
        return report_data
    
    def create_markdown_report(self, report_data, df):
        """
        Markdown formatında rapor oluştur
        """
        stats = report_data['statistics']
        best = report_data['best_results']
        
        markdown_content = f"""# 🍯 2023 YILI REAL-WORLD TEST RAPORU

**📅 Test Tarihi:** {datetime.now().strftime('%d %B %Y %H:%M')}  
**🤖 Model:** YOLOv8n Honeycomb Detection v1.0  
**📸 Dataset:** 2023 yılı bal peteği görüntüleri  

---

## 📊 GENEL İSTATİSTİKLER

### 🎯 Ana Sonuçlar
```
📸 Toplam Görüntü: {stats['total_images']}
🍯 Toplam Tespit: {stats['total_detections']} bal gözü
📊 Ortalama: {stats['avg_detections_per_image']} tespit/görüntü
🎯 Tespit Oranı: {stats['detection_rate']}% (görüntülerin ne kadarında tespit var)
🎪 Ortalama Güven: {stats['avg_confidence_all']}%
```

### 📈 Tespit Dağılımı
| Kategori | Sayı | Yüzde |
|----------|------|-------|
| 🚫 **Tespit Yok** | {stats['images_with_no_detection']} | {stats['images_with_no_detection']/stats['total_images']*100:.1f}% |
| 🎯 **Tek Tespit** | {stats['images_with_single_detection']} | {stats['images_with_single_detection']/stats['total_images']*100:.1f}% |
| 🎪 **Çoklu Tespit** | {stats['images_with_multiple_detection']} | {stats['images_with_multiple_detection']/stats['total_images']*100:.1f}% |
| 🔥 **Yüksek Güven** | {stats['high_confidence_images']} | {stats['high_confidence_images']/stats['total_images']*100:.1f}% |

### 🏆 En İyi Sonuçlar
- **🥇 En Çok Tespit:** {best['most_detections']['filename']} ({best['most_detections']['count']} adet)
- **🎯 En Yüksek Güven:** {best['highest_confidence']['filename']} ({best['highest_confidence']['confidence']}%)

---

## 📁 ÇIKTI KLASÖRLERİ

### 🔍 **`detections/`** - Tüm işaretlenmiş görüntüler
Tüm {stats['total_images']} görüntü bal gözü tespitleri işaretlenmiş olarak

### 🏆 **`high_confidence/`** - Yüksek güven tespitleri  
{stats['high_confidence_images']} görüntü - Model çok emin olduğu tespitler (≥80%)

### ⚠️ **`low_confidence/`** - Düşük güven tespitleri
Model emin olmadığı tespitler (<80%)

### 🎪 **`multiple_detections/`** - Çoklu tespitler
{stats['images_with_multiple_detection']} görüntü - 5+ bal gözü tespit edilen görüntüler  

### 🚫 **`no_detections/`** - Tespit bulunamayan
{stats['images_with_no_detection']} görüntü - Model bal gözü bulamadığı görüntüler

---

## 🎯 DEĞERLENDİRME

### ✅ **Güçlü Yanlar:**
- **{stats['detection_rate']}% tespit oranı** - Çoğu görüntüde bal gözü buluyor
- **{stats['avg_confidence_all']}% ortalama güven** - Tespitlerde makul güven seviyesi
- **{stats['images_with_multiple_detection']} çoklu tespit** - Karmaşık görüntüleri de çözebiliyor

### ⚠️ **Gelişim Alanları:**
- **{stats['images_with_no_detection']} görüntüde tespit yok** - Bu durumları analiz etmeli
- **Güven seviyesi artırılabilir** - Daha kesin tespitler için eğitim geliştirilebilir

### 🏆 **Sonuç:**
Model 2023 yılı görüntülerinde **{stats['detection_rate']}% başarı oranı** ile çalışıyor. 
Bu, eğitim setinde olmayan gerçek dünya görüntülerinde oldukça başarılı bir performans.

---

## 📋 DETAYLI SONUÇLAR

Tüm görüntüler için detaylı sonuçlar `detailed_results.csv` dosyasında mevcuttur.

---
*🔍 Real-world test sonuçları - Model genelleme kabiliyeti analizi*
"""
        
        with open(self.output_dir / "REAL_WORLD_TEST_REPORT.md", 'w', encoding='utf-8') as f:
            f.write(markdown_content)
    
    def print_console_report(self, report_data):
        """
        Konsola özet rapor yazdır
        """
        stats = report_data['statistics'] 
        best = report_data['best_results']
        
        print("\n" + "="*80)
        print("🍯 2023 YILI REAL-WORLD TEST SONUÇLARI")
        print("="*80)
        print(f"📸 Test Edilen Görüntü: {stats['total_images']}")
        print(f"🍯 Toplam Tespit: {stats['total_detections']} bal gözü")
        print(f"📊 Ortalama: {stats['avg_detections_per_image']} tespit/görüntü")
        print(f"🎯 Başarı Oranı: {stats['detection_rate']}%")
        print(f"🎪 Ortalama Güven: {stats['avg_confidence_all']}%")
        print()
        print("📈 Dağılım:")
        print(f"   🚫 Tespit Yok: {stats['images_with_no_detection']} ({stats['images_with_no_detection']/stats['total_images']*100:.1f}%)")
        print(f"   🎯 Tek Tespit: {stats['images_with_single_detection']} ({stats['images_with_single_detection']/stats['total_images']*100:.1f}%)")
        print(f"   🎪 Çoklu Tespit: {stats['images_with_multiple_detection']} ({stats['images_with_multiple_detection']/stats['total_images']*100:.1f}%)")
        print(f"   🔥 Yüksek Güven: {stats['high_confidence_images']} ({stats['high_confidence_images']/stats['total_images']*100:.1f}%)")
        print()
        print("🏆 En İyi Sonuçlar:")
        print(f"   🥇 En Çok: {best['most_detections']['filename']} ({best['most_detections']['count']} adet)")
        print(f"   🎯 En Güvenli: {best['highest_confidence']['filename']} ({best['highest_confidence']['confidence']}%)")
        print("="*80)
        print(f"📁 Sonuçlar: {self.output_dir}")

def main():
    """2023 yılı görüntüleri için ana test fonksiyonu"""
    
    # Parametreler
    model_path = "runs/detect/train2/weights/best.pt"
    images_dir = "2023"  # 2023 yılı görüntüleri
    
    print("🍯 2023 YILI REAL-WORLD TEST BAŞLIYOR")
    print("="*60)
    print("📸 Test edilecek: 2023 yılı bal peteği görüntüleri")
    print("🤖 Model: YOLOv8n Honeycomb Detection")
    print("🎯 Amaç: Eğitim setinde olmayan gerçek görüntülerle test")
    print("="*60)
    
    # Test objesi oluştur
    tester = RealWorldTester2023(model_path, "real_world_test_2023_results")
    
    # Tüm görüntüleri test et
    tester.test_all_images(images_dir)
    
    # Kapsamlı rapor oluştur
    report = tester.generate_comprehensive_report()
    
    print("\n🎉 Real-world test tamamlandı!")
    print("📁 Sonuçlar real_world_test_2023_results/ klasöründe")
    print("📋 Raporlar:")
    print("   📊 comprehensive_report.json - JSON veri")
    print("   📈 detailed_results.csv - Detaylı CSV")
    print("   📚 REAL_WORLD_TEST_REPORT.md - Markdown rapor")

if __name__ == "__main__":
    main() 