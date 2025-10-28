#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BAL GÖZÜ TESPİT MODEL DOĞRULUK DEĞERLENDİRMESİ
"""

import cv2
import numpy as np
import json
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch
from ultralytics import YOLO

class HoneycombValidation:
    def __init__(self, model_path, ground_truth_dir):
        """
        Model doğruluk değerlendirme sınıfı
        
        Args:
            model_path: Eğitilmiş model dosyası
            ground_truth_dir: Manuel annotation dosyaları
        """
        self.model = YOLO(model_path)
        self.ground_truth_dir = Path(ground_truth_dir)
        self.results = []
        
    def calculate_iou(self, box1, box2):
        """
        İki bounding box arasında IoU hesapla
        
        Args:
            box1, box2: [x1, y1, x2, y2] format
        Returns:
            IoU değeri (0-1 arası)
        """
        # Kesişim alanı
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
            
        intersection = (x2 - x1) * (y2 - y1)
        
        # Birleşim alanı
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def load_ground_truth(self, image_name):
        """
        Bir görüntü için ground truth annotation'ları yükle
        
        Args:
            image_name: Görüntü dosya adı
        Returns:
            Ground truth bounding box'ları listesi
        """
        label_file = self.ground_truth_dir / f"{Path(image_name).stem}.txt"
        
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
        
        Args:
            yolo_box: [x_center, y_center, width, height] (normalized)
            img_width, img_height: Görüntü boyutları
        Returns:
            [x1, y1, x2, y2] format
        """
        x_center, y_center, width, height = yolo_box
        
        x1 = (x_center - width/2) * img_width
        y1 = (y_center - height/2) * img_height
        x2 = (x_center + width/2) * img_width
        y2 = (y_center + height/2) * img_height
        
        return [x1, y1, x2, y2]
    
    def validate_single_image(self, image_path, iou_threshold=0.5):
        """
        Tek görüntü için doğruluk değerlendirmesi
        
        Args:
            image_path: Görüntü dosya yolu
            iou_threshold: IoU eşik değeri
        Returns:
            Validation sonuçları
        """
        # Model tahmini
        results = self.model(image_path)
        predicted_boxes = []
        
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                predicted_boxes.append([x1, y1, x2, y2, conf])
        
        # Ground truth yükle
        image_name = Path(image_path).name
        ground_truth = self.load_ground_truth(image_name)
        
        # Görüntü boyutları
        img = cv2.imread(str(image_path))
        img_height, img_width = img.shape[:2]
        
        # Ground truth'i xyxy formatına çevir
        gt_boxes = []
        for gt_box in ground_truth:
            gt_xyxy = self.yolo_to_xyxy(gt_box, img_width, img_height)
            gt_boxes.append(gt_xyxy)
        
        # Matching işlemi
        true_positives = 0
        false_positives = 0
        false_negatives = len(gt_boxes)
        
        matched_gt = set()
        
        for pred_box in predicted_boxes:
            pred_xyxy = pred_box[:4]
            best_iou = 0
            best_gt_idx = -1
            
            for i, gt_box in enumerate(gt_boxes):
                if i in matched_gt:
                    continue
                    
                iou = self.calculate_iou(pred_xyxy, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = i
            
            if best_iou >= iou_threshold:
                true_positives += 1
                matched_gt.add(best_gt_idx)
                false_negatives -= 1
            else:
                false_positives += 1
        
        # Metrikleri hesapla
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        result = {
            'image': image_name,
            'gt_count': len(gt_boxes),
            'pred_count': len(predicted_boxes),
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        }
        
        return result
    
    def validate_dataset(self, image_dir, iou_threshold=0.5):
        """
        Tüm dataset üzerinde validation
        
        Args:
            image_dir: Görüntülerin bulunduğu klasör
            iou_threshold: IoU eşik değeri
        """
        image_dir = Path(image_dir)
        image_files = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
        
        print(f"🔍 {len(image_files)} görüntü validation yapılıyor...")
        
        for image_path in image_files:
            result = self.validate_single_image(image_path, iou_threshold)
            self.results.append(result)
            
            print(f"✅ {result['image']}: GT={result['gt_count']}, "
                  f"Pred={result['pred_count']}, P={result['precision']:.2f}, "
                  f"R={result['recall']:.2f}, F1={result['f1_score']:.2f}")
    
    def generate_report(self, output_dir="validation_results"):
        """
        Validation raporu oluştur
        
        Args:
            output_dir: Çıktı klasörü
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        if not self.results:
            print("❌ Validation sonucu bulunamadı!")
            return
        
        df = pd.DataFrame(self.results)
        
        # Genel istatistikler
        total_gt = df['gt_count'].sum()
        total_pred = df['pred_count'].sum()
        total_tp = df['true_positives'].sum()
        total_fp = df['false_positives'].sum()
        total_fn = df['false_negatives'].sum()
        
        overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0
        
        # Rapor yazdır
        print("\n" + "="*60)
        print("📊 VALIDATION RAPORU")
        print("="*60)
        print(f"📸 Toplam Görüntü: {len(df)}")
        print(f"🎯 Toplam Ground Truth: {total_gt}")
        print(f"🤖 Toplam Prediction: {total_pred}")
        print(f"✅ True Positives: {total_tp}")
        print(f"❌ False Positives: {total_fp}")
        print(f"⚠️  False Negatives: {total_fn}")
        print(f"\n📈 GENEL METRİKLER:")
        print(f"   Precision: {overall_precision:.4f}")
        print(f"   Recall: {overall_recall:.4f}")
        print(f"   F1-Score: {overall_f1:.4f}")
        
        # CSV kaydet
        csv_path = output_dir / "validation_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n💾 CSV kaydedildi: {csv_path}")
        
        # Görselleştirme
        self.create_visualizations(df, output_dir)
        
        return {
            'overall_precision': overall_precision,
            'overall_recall': overall_recall,
            'overall_f1': overall_f1,
            'total_images': len(df),
            'total_gt': total_gt,
            'total_predictions': total_pred
        }
    
    def create_visualizations(self, df, output_dir):
        """
        Validation sonuçları için görselleştirmeler oluştur
        
        Args:
            df: Sonuçlar dataframe
            output_dir: Çıktı klasörü
        """
        plt.style.use('default')
        
        # 1. Precision-Recall dağılımı
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Precision histogram
        axes[0,0].hist(df['precision'], bins=20, alpha=0.7, color='blue', edgecolor='black')
        axes[0,0].set_title('Precision Dağılımı')
        axes[0,0].set_xlabel('Precision')
        axes[0,0].set_ylabel('Frekans')
        axes[0,0].axvline(df['precision'].mean(), color='red', linestyle='--', 
                          label=f'Ortalama: {df["precision"].mean():.3f}')
        axes[0,0].legend()
        
        # Recall histogram
        axes[0,1].hist(df['recall'], bins=20, alpha=0.7, color='green', edgecolor='black')
        axes[0,1].set_title('Recall Dağılımı')
        axes[0,1].set_xlabel('Recall')
        axes[0,1].set_ylabel('Frekans')
        axes[0,1].axvline(df['recall'].mean(), color='red', linestyle='--',
                          label=f'Ortalama: {df["recall"].mean():.3f}')
        axes[0,1].legend()
        
        # Ground Truth vs Prediction scatter
        axes[1,0].scatter(df['gt_count'], df['pred_count'], alpha=0.6)
        axes[1,0].plot([0, df['gt_count'].max()], [0, df['gt_count'].max()], 'r--', label='Perfect Match')
        axes[1,0].set_title('Ground Truth vs Prediction')
        axes[1,0].set_xlabel('Ground Truth Count')
        axes[1,0].set_ylabel('Prediction Count')
        axes[1,0].legend()
        
        # F1-Score histogram
        axes[1,1].hist(df['f1_score'], bins=20, alpha=0.7, color='orange', edgecolor='black')
        axes[1,1].set_title('F1-Score Dağılımı')
        axes[1,1].set_xlabel('F1-Score')
        axes[1,1].set_ylabel('Frekans')
        axes[1,1].axvline(df['f1_score'].mean(), color='red', linestyle='--',
                          label=f'Ortalama: {df["f1_score"].mean():.3f}')
        axes[1,1].legend()
        
        plt.tight_layout()
        plt.savefig(output_dir / "validation_plots.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📈 Görselleştirmeler kaydedildi: {output_dir}/validation_plots.png")

def main():
    """Ana validation işlemi"""
    
    # Parametreler
    model_path = "runs/detect/train2/weights/best.pt"
    ground_truth_dir = "annotation_workspace"  # Label dosyalarının olduğu klasör
    test_images_dir = "annotation_workspace"   # Test görüntülerinin olduğu klasör
    
    print("🔍 MODEL DOĞRULUK DEĞERLENDİRMESİ BAŞLIYOR")
    print("="*50)
    
    # Validation objesi oluştur
    validator = HoneycombValidation(model_path, ground_truth_dir)
    
    # Validation yap
    validator.validate_dataset(test_images_dir, iou_threshold=0.5)
    
    # Rapor oluştur
    results = validator.generate_report()
    
    print("\n🎉 Validation tamamlandı!")
    print("📁 Sonuçlar validation_results/ klasöründe")

if __name__ == "__main__":
    main() 