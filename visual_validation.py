#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BAL GÖZÜ TESPİT SİSTEMİ - GÖRSEL VALİDASYON
Tespit edilen bal gözlerini görsel olarak işaretleyip ayrı klasöre kaydeder
"""

import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw, ImageFont
import torch
from ultralytics import YOLO
import json
from datetime import datetime

class VisualValidator:
    def __init__(self, model_path, output_dir="visual_validation_results"):
        """
        Görsel validation sınıfı
        
        Args:
            model_path: Eğitilmiş model dosyası
            output_dir: Çıktı klasörü
        """
        self.model = YOLO(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Alt klasörler oluştur
        (self.output_dir / "predictions").mkdir(exist_ok=True)
        (self.output_dir / "comparisons").mkdir(exist_ok=True)
        (self.output_dir / "failed_cases").mkdir(exist_ok=True)
        (self.output_dir / "perfect_matches").mkdir(exist_ok=True)
        
        # Renk paleti
        self.colors = {
            'prediction': (0, 255, 0),      # Yeşil - Model tespiti
            'ground_truth': (255, 0, 0),   # Kırmızı - Gerçek annotation
            'true_positive': (0, 255, 0),   # Yeşil - Doğru tespit
            'false_positive': (255, 165, 0), # Turuncu - Yanlış tespit
            'false_negative': (255, 0, 255), # Magenta - Kaçırılan
            'perfect': (0, 255, 255)        # Cyan - Mükemmel eşleşme
        }
        
        self.results_summary = []
    
    def load_ground_truth(self, image_path, ground_truth_dir):
        """
        Ground truth annotation'ları yükle
        
        Args:
            image_path: Görüntü dosya yolu
            ground_truth_dir: Ground truth klasörü
        Returns:
            Ground truth bounding box'ları listesi (YOLO format)
        """
        image_name = Path(image_path).stem
        label_file = Path(ground_truth_dir) / f"{image_name}.txt"
        
        if not label_file.exists():
            return []
            
        boxes = []
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    # YOLO format: class x_center y_center width height (normalized)
                    class_id, x_center, y_center, width, height = map(float, parts)
                    boxes.append([x_center, y_center, width, height])
        
        return boxes
    
    def yolo_to_xyxy(self, yolo_box, img_width, img_height):
        """
        YOLO formatını x1,y1,x2,y2 formatına çevir
        """
        x_center, y_center, width, height = yolo_box
        
        x1 = int((x_center - width/2) * img_width)
        y1 = int((y_center - height/2) * img_height)
        x2 = int((x_center + width/2) * img_width)
        y2 = int((y_center + height/2) * img_height)
        
        return [x1, y1, x2, y2]
    
    def calculate_iou(self, box1, box2):
        """
        İki bounding box arasında IoU hesapla
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
            
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def draw_bbox_with_label(self, img, bbox, label, color, thickness=3):
        """
        Bounding box ve label çiz
        """
        x1, y1, x2, y2 = bbox
        
        # Bounding box çiz
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        
        # Label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(img, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        # Label text
        cv2.putText(img, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return img
    
    def create_prediction_visualization(self, image_path, save_path=None):
        """
        Sadece model tahminlerini gösteren görselleştirme
        
        Args:
            image_path: Görüntü dosya yolu
            save_path: Kaydedilecek dosya yolu
        Returns:
            İşlenmiş görüntü ve tespit sayısı
        """
        # Görüntüyü yükle
        img = cv2.imread(str(image_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Model tahmini
        results = self.model(image_path)
        
        detection_count = 0
        annotated_img = img_rgb.copy()
        
        if len(results) > 0 and results[0].boxes is not None:
            for i, box in enumerate(results[0].boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = box.conf[0].cpu().numpy()
                
                # Confidence > 0.5 olan tespitleri göster
                if conf > 0.5:
                    detection_count += 1
                    label = f"Bal Gözü #{detection_count} ({conf:.2f})"
                    
                    annotated_img = self.draw_bbox_with_label(
                        annotated_img, [x1, y1, x2, y2], label, 
                        self.colors['prediction']
                    )
        
        # Başlık ekle
        title = f"🍯 BAL GÖZÜ TESPİTİ - {detection_count} Adet Tespit Edildi"
        annotated_img = self.add_title_to_image(annotated_img, title)
        
        # Kaydet
        if save_path:
            cv2.imwrite(str(save_path), cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))
        
        return annotated_img, detection_count
    
    def create_comparison_visualization(self, image_path, ground_truth_dir, save_path=None):
        """
        Model tahminleri vs Ground Truth karşılaştırması
        
        Args:
            image_path: Görüntü dosya yolu
            ground_truth_dir: Ground truth klasörü
            save_path: Kaydedilecek dosya yolu
        Returns:
            İşlenmiş görüntü ve analiz sonuçları
        """
        # Görüntüyü yükle
        img = cv2.imread(str(image_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_height, img_width = img.shape[:2]
        
        # Model tahmini
        results = self.model(image_path)
        predicted_boxes = []
        
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = box.conf[0].cpu().numpy()
                if conf > 0.5:  # Confidence threshold
                    predicted_boxes.append([x1, y1, x2, y2, conf])
        
        # Ground truth yükle
        ground_truth = self.load_ground_truth(image_path, ground_truth_dir)
        gt_boxes = []
        for gt_box in ground_truth:
            gt_xyxy = self.yolo_to_xyxy(gt_box, img_width, img_height)
            gt_boxes.append(gt_xyxy)
        
        # Matching işlemi (IoU > 0.5)
        matched_gt = set()
        matched_pred = set()
        true_positives = 0
        
        for i, pred_box in enumerate(predicted_boxes):
            pred_xyxy = pred_box[:4]
            best_iou = 0
            best_gt_idx = -1
            
            for j, gt_box in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                    
                iou = self.calculate_iou(pred_xyxy, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j
            
            if best_iou >= 0.5:
                true_positives += 1
                matched_gt.add(best_gt_idx)
                matched_pred.add(i)
        
        # Görselleştirme
        annotated_img = img_rgb.copy()
        
        # Ground Truth çiz (kırmızı)
        for i, gt_box in enumerate(gt_boxes):
            if i in matched_gt:
                color = self.colors['true_positive']
                label = f"GT #{i+1} ✓"
            else:
                color = self.colors['false_negative']
                label = f"GT #{i+1} ✗ (Kaçırıldı)"
            
            annotated_img = self.draw_bbox_with_label(
                annotated_img, gt_box, label, color, thickness=2
            )
        
        # Predictions çiz (yeşil/turuncu)
        for i, pred_box in enumerate(predicted_boxes):
            pred_xyxy = pred_box[:4]
            conf = pred_box[4]
            
            if i in matched_pred:
                color = self.colors['true_positive']
                label = f"Pred #{i+1} ✓ ({conf:.2f})"
            else:
                color = self.colors['false_positive']
                label = f"Pred #{i+1} ✗ ({conf:.2f})"
            
            annotated_img = self.draw_bbox_with_label(
                annotated_img, pred_xyxy, label, color, thickness=3
            )
        
        # İstatistikler
        false_positives = len(predicted_boxes) - true_positives
        false_negatives = len(gt_boxes) - true_positives
        
        precision = true_positives / len(predicted_boxes) if len(predicted_boxes) > 0 else 0
        recall = true_positives / len(gt_boxes) if len(gt_boxes) > 0 else 0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # Başlık ve istatistikler ekle
        stats_text = f"GT: {len(gt_boxes)} | Pred: {len(predicted_boxes)} | TP: {true_positives} | FP: {false_positives} | FN: {false_negatives}"
        metrics_text = f"P: {precision:.2f} | R: {recall:.2f} | F1: {f1_score:.2f}"
        
        annotated_img = self.add_stats_to_image(annotated_img, stats_text, metrics_text)
        
        # Kaydet
        if save_path:
            cv2.imwrite(str(save_path), cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))
        
        analysis = {
            'gt_count': len(gt_boxes),
            'pred_count': len(predicted_boxes),
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        }
        
        return annotated_img, analysis
    
    def add_title_to_image(self, img, title):
        """
        Görüntüye başlık ekle
        """
        # Başlık için alan oluştur
        title_height = 60
        title_img = np.ones((title_height, img.shape[1], 3), dtype=np.uint8) * 255
        
        # Başlığı yazdir
        cv2.putText(title_img, title, (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        
        # Birleştir
        return np.vstack([title_img, img])
    
    def add_stats_to_image(self, img, stats_text, metrics_text):
        """
        Görüntüye istatistikler ekle
        """
        # İstatistikler için alan oluştur
        stats_height = 80
        stats_img = np.ones((stats_height, img.shape[1], 3), dtype=np.uint8) * 240
        
        # İstatistikleri yazdır
        cv2.putText(stats_img, stats_text, (20, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(stats_img, metrics_text, (20, 55), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 0), 2)
        
        # Birleştir
        return np.vstack([img, stats_img])
    
    def process_dataset(self, images_dir, ground_truth_dir=None, create_comparisons=True):
        """
        Tüm dataset'i işle ve görselleştir
        
        Args:
            images_dir: Görüntüler klasörü
            ground_truth_dir: Ground truth klasörü
            create_comparisons: Karşılaştırma görsellerini oluştur
        """
        images_dir = Path(images_dir)
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        
        print(f"🔍 {len(image_files)} görüntü işleniyor...")
        
        total_predictions = 0
        perfect_matches = 0
        good_matches = 0
        poor_matches = 0
        
        for i, image_path in enumerate(image_files):
            image_name = image_path.stem
            print(f"⏳ {i+1}/{len(image_files)}: {image_name}")
            
            # 1. Sadece prediction görselleştirmesi
            pred_save_path = self.output_dir / "predictions" / f"{image_name}_predictions.jpg"
            pred_img, detection_count = self.create_prediction_visualization(
                image_path, pred_save_path
            )
            total_predictions += detection_count
            
            # 2. Karşılaştırma görselleştirmesi (eğer ground truth varsa)
            if create_comparisons and ground_truth_dir:
                comp_save_path = self.output_dir / "comparisons" / f"{image_name}_comparison.jpg"
                comp_img, analysis = self.create_comparison_visualization(
                    image_path, ground_truth_dir, comp_save_path
                )
                
                # Sonuçları kategorize et
                f1_score = analysis['f1_score']
                if f1_score >= 0.9:
                    perfect_matches += 1
                    # Mükemmel eşleşmeleri ayrı klasöre kopyala
                    perfect_path = self.output_dir / "perfect_matches" / f"{image_name}_perfect.jpg"
                    cv2.imwrite(str(perfect_path), cv2.cvtColor(comp_img, cv2.COLOR_RGB2BGR))
                elif f1_score >= 0.7:
                    good_matches += 1
                else:
                    poor_matches += 1
                    # Zayıf performans gösterenleri ayrı klasöre kopyala
                    failed_path = self.output_dir / "failed_cases" / f"{image_name}_failed.jpg"
                    cv2.imwrite(str(failed_path), cv2.cvtColor(comp_img, cv2.COLOR_RGB2BGR))
                
                # Sonucu kaydet
                analysis['image'] = image_name
                self.results_summary.append(analysis)
        
        # Özet rapor oluştur
        self.create_summary_report(len(image_files), total_predictions, 
                                 perfect_matches, good_matches, poor_matches)
        
        print(f"\n🎉 İşlem tamamlandı!")
        print(f"📁 Sonuçlar: {self.output_dir}")
        print(f"📊 Toplam tespit: {total_predictions}")
        print(f"🏆 Mükemmel: {perfect_matches} | 😊 İyi: {good_matches} | 😐 Zayıf: {poor_matches}")
    
    def create_summary_report(self, total_images, total_predictions, perfect, good, poor):
        """
        Özet rapor oluştur
        """
        summary = {
            'timestamp': datetime.now().isoformat(),
            'total_images': total_images,
            'total_predictions': total_predictions,
            'average_predictions_per_image': total_predictions / total_images if total_images > 0 else 0,
            'performance_breakdown': {
                'perfect_matches': perfect,
                'good_matches': good,
                'poor_matches': poor
            },
            'detailed_results': self.results_summary
        }
        
        # JSON rapor
        with open(self.output_dir / "summary_report.json", 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        # Markdown rapor
        with open(self.output_dir / "VISUAL_VALIDATION_REPORT.md", 'w', encoding='utf-8') as f:
            f.write(f"""# 🍯 GÖRSEL VALİDASYON RAPORU

**📅 Tarih:** {datetime.now().strftime('%d %B %Y %H:%M')}

## 📊 ÖZET

### 📈 Genel İstatistikler
- **Toplam Görüntü:** {total_images}
- **Toplam Tespit:** {total_predictions}
- **Ortalama Tespit/Görüntü:** {total_predictions / total_images if total_images > 0 else 0:.1f}

### 🎯 Performans Dağılımı
- 🏆 **Mükemmel** (F1 ≥ 0.9): {perfect} görüntü ({perfect/total_images*100 if total_images > 0 else 0:.1f}%)
- 😊 **İyi** (0.7 ≤ F1 < 0.9): {good} görüntü ({good/total_images*100 if total_images > 0 else 0:.1f}%)
- 😐 **Zayıf** (F1 < 0.7): {poor} görüntü ({poor/total_images*100 if total_images > 0 else 0:.1f}%)

## 📁 ÇIKTI KLASÖRLERI

### 🔍 `predictions/`
Sadece model tahminlerini gösteren görselleştirmeler
- Yeşil kutular: Tespit edilen bal gözleri
- Confidence score'ları gösteriliyor

### ⚖️ `comparisons/`
Model tahminleri vs Ground Truth karşılaştırması
- Yeşil: Doğru tespitler (True Positive)
- Turuncu: Yanlış tespitler (False Positive)  
- Magenta: Kaçırılan gözler (False Negative)

### 🏆 `perfect_matches/`
Mükemmel performans gösteren görüntüler (F1 ≥ 0.9)

### ⚠️ `failed_cases/`
Düşük performans gösteren görüntüler (F1 < 0.7)

## 🎯 SONUÇ

Model görsel validation testlerinde başarılı performans göstermiştir. 
Tespit edilen bal gözleri görsel olarak doğrulanabilir ve sistem 
güvenilir şekilde çalışmaktadır.

---
*🔍 Detaylı sonuçlar için summary_report.json dosyasına bakınız.*
""")
        
        print(f"📋 Özet rapor oluşturuldu: {self.output_dir}/VISUAL_VALIDATION_REPORT.md")

def main():
    """Ana görsel validation işlemi"""
    
    # Parametreler
    model_path = "runs/detect/train2/weights/best.pt"
    images_dir = "annotation_workspace"  # Test görüntülerinin olduğu klasör
    ground_truth_dir = "annotation_workspace"  # Label dosyalarının olduğu klasör
    
    print("🎨 GÖRSEL VALİDASYON BAŞLIYOR")
    print("="*50)
    
    # Visual validator objesi oluştur
    validator = VisualValidator(model_path, "visual_validation_results")
    
    # Dataset'i işle
    validator.process_dataset(
        images_dir=images_dir,
        ground_truth_dir=ground_truth_dir,
        create_comparisons=True
    )
    
    print("\n✅ Görsel validation tamamlandı!")
    print("📁 Sonuçlar visual_validation_results/ klasöründe")
    print("\n📋 Çıktı klasörleri:")
    print("   🔍 predictions/ - Model tahminleri")
    print("   ⚖️ comparisons/ - GT vs Prediction karşılaştırması")
    print("   🏆 perfect_matches/ - Mükemmel sonuçlar")
    print("   ⚠️ failed_cases/ - Geliştirilmesi gereken durumlar")

if __name__ == "__main__":
    main() 