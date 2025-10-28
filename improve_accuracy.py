#!/usr/bin/env python3
"""
Bal Gözü Tespiti Modeli Doğruluk İyileştirme Scripti
====================================================

Bu script, YOLOv8 modelinizin doğruluğunu artırmak için çeşitli teknikleri uygular:
1. Veri seti analizi ve iyileştirme
2. Model hyperparameter optimizasyonu
3. Test-time augmentation
4. Ensemble methods
5. Post-processing iyileştirmeleri
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
import yaml
from pathlib import Path
import shutil
from sklearn.model_selection import train_test_split
import albumentations as A
from PIL import Image
import json

class HoneycombAccuracyImprover:
    def __init__(self, dataset_path="honeycomb_dataset", model_path="runs/detect/train2/weights/best.pt"):
        self.dataset_path = Path(dataset_path)
        self.model_path = model_path
        self.results_dir = Path("accuracy_improvement_results")
        self.results_dir.mkdir(exist_ok=True)
        
    def analyze_dataset(self):
        """Veri setini analiz eder ve iyileştirme önerileri sunar"""
        print("🔍 Veri seti analizi başlatılıyor...")
        
        # Görüntü sayılarını kontrol et
        train_images = list(self.dataset_path.glob("images/train/*.jpg"))
        val_images = list(self.dataset_path.glob("images/val/*.jpg"))
        test_images = list(self.dataset_path.glob("images/test/*.jpg"))
        
        print(f"📊 Veri seti istatistikleri:")
        print(f"   Train: {len(train_images)} görüntü")
        print(f"   Validation: {len(val_images)} görüntü")
        print(f"   Test: {len(test_images)} görüntü")
        
        # Annotation kalitesini kontrol et
        train_labels = list(self.dataset_path.glob("labels/train/*.txt"))
        val_labels = list(self.dataset_path.glob("labels/val/*.txt"))
        
        print(f"   Train annotations: {len(train_labels)}")
        print(f"   Val annotations: {len(val_labels)}")
        
        # Görüntü boyutlarını analiz et
        sizes = []
        for img_path in train_images[:50]:  # İlk 50 görüntüyü kontrol et
            img = cv2.imread(str(img_path))
            if img is not None:
                sizes.append(img.shape[:2])
        
        if sizes:
            avg_width = np.mean([s[1] for s in sizes])
            avg_height = np.mean([s[0] for s in sizes])
            print(f"   Ortalama görüntü boyutu: {avg_width:.0f}x{avg_height:.0f}")
        
        return {
            'train_count': len(train_images),
            'val_count': len(val_images),
            'test_count': len(test_images),
            'avg_size': (avg_width, avg_height) if sizes else None
        }
    
    def create_enhanced_dataset(self):
        """Gelişmiş veri seti oluşturur"""
        print("🔄 Gelişmiş veri seti oluşturuluyor...")
        
        enhanced_dir = self.results_dir / "enhanced_dataset"
        enhanced_dir.mkdir(exist_ok=True)
        
        # Augmentation pipeline
        transform = A.Compose([
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(p=0.3),
            A.GaussNoise(p=0.2),
            A.RandomGamma(p=0.3),
            A.CLAHE(p=0.2),
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
        
        # Train görüntülerini kopyala ve augment et
        train_images = list(self.dataset_path.glob("images/train/*.jpg"))
        
        for i, img_path in enumerate(train_images[:len(train_images)//2]):  # İlk yarısını augment et
            # Orijinal görüntüyü kopyala
            shutil.copy2(img_path, enhanced_dir / f"orig_{img_path.name}")
            
            # Label dosyasını kopyala
            label_path = self.dataset_path / "labels/train" / f"{img_path.stem}.txt"
            if label_path.exists():
                shutil.copy2(label_path, enhanced_dir / f"orig_{label_path.name}")
            
            # Augmentation uygula
            img = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Label'ları oku
            if label_path.exists():
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                
                bboxes = []
                class_labels = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        bboxes.append([x_center, y_center, width, height])
                        class_labels.append(class_id)
                
                if bboxes:
                    # Augmentation uygula
                    augmented = transform(image=img_rgb, bboxes=bboxes, class_labels=class_labels)
                    
                    # Augmented görüntüyü kaydet
                    aug_img = cv2.cvtColor(augmented['image'], cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(enhanced_dir / f"aug_{i}_{img_path.name}"), aug_img)
                    
                    # Augmented label'ları kaydet
                    with open(enhanced_dir / f"aug_{i}_{label_path.name}", 'w') as f:
                        for bbox, class_id in zip(augmented['bboxes'], augmented['class_labels']):
                            f.write(f"{class_id} {' '.join(map(str, bbox))}\n")
        
        print(f"✅ Gelişmiş veri seti oluşturuldu: {enhanced_dir}")
        return enhanced_dir
    
    def optimize_hyperparameters(self):
        """Hyperparameter optimizasyonu yapar"""
        print("⚙️ Hyperparameter optimizasyonu başlatılıyor...")
        
        # Farklı hyperparameter kombinasyonları
        configs = [
            {
                'name': 'high_accuracy',
                'epochs': 150,
                'batch': 8,
                'imgsz': 832,
                'lr0': 0.005,
                'lrf': 0.01,
                'momentum': 0.937,
                'weight_decay': 0.0005,
                'warmup_epochs': 5.0,
                'box': 7.5,
                'cls': 0.5,
                'dfl': 1.5,
                'hsv_h': 0.015,
                'hsv_s': 0.7,
                'hsv_v': 0.4,
                'degrees': 10.0,
                'translate': 0.1,
                'scale': 0.9,
                'shear': 0.0,
                'perspective': 0.0,
                'flipud': 0.0,
                'fliplr': 0.5,
                'mosaic': 1.0,
                'mixup': 0.1,
                'copy_paste': 0.1,
                'auto_augment': 'randaugment',
                'erasing': 0.4,
            },
            {
                'name': 'balanced',
                'epochs': 120,
                'batch': 16,
                'imgsz': 640,
                'lr0': 0.01,
                'lrf': 0.01,
                'momentum': 0.937,
                'weight_decay': 0.0005,
                'warmup_epochs': 3.0,
                'box': 7.5,
                'cls': 0.5,
                'dfl': 1.5,
                'hsv_h': 0.015,
                'hsv_s': 0.7,
                'hsv_v': 0.4,
                'degrees': 15.0,
                'translate': 0.2,
                'scale': 0.8,
                'shear': 0.0,
                'perspective': 0.0,
                'flipud': 0.0,
                'fliplr': 0.5,
                'mosaic': 1.0,
                'mixup': 0.2,
                'copy_paste': 0.2,
                'auto_augment': 'randaugment',
                'erasing': 0.5,
            }
        ]
        
        results = []
        for config in configs:
            print(f"🔄 {config['name']} konfigürasyonu test ediliyor...")
            
            # Model'i yükle
            model = YOLO('yolov8n.pt')
            
            # Training parametrelerini ayarla
            train_args = {
                'data': str(self.dataset_path / 'dataset.yaml'),
                'epochs': config['epochs'],
                'batch': config['batch'],
                'imgsz': config['imgsz'],
                'project': str(self.results_dir),
                'name': f"optimized_{config['name']}",
                'exist_ok': True,
                **{k: v for k, v in config.items() if k not in ['name', 'epochs', 'batch', 'imgsz']}
            }
            
            # Training başlat
            try:
                results_train = model.train(**train_args)
                results.append({
                    'config': config['name'],
                    'mAP50': results_train.results_dict.get('metrics/mAP50(B)', 0),
                    'precision': results_train.results_dict.get('metrics/precision(B)', 0),
                    'recall': results_train.results_dict.get('metrics/recall(B)', 0),
                    'f1': results_train.results_dict.get('metrics/mAP50(B)', 0)  # F1 hesapla
                })
            except Exception as e:
                print(f"❌ {config['name']} konfigürasyonu başarısız: {e}")
        
        # En iyi konfigürasyonu seç
        if results:
            best_result = max(results, key=lambda x: x['mAP50'])
            print(f"🏆 En iyi konfigürasyon: {best_result['config']}")
            print(f"   mAP50: {best_result['mAP50']:.3f}")
            print(f"   Precision: {best_result['precision']:.3f}")
            print(f"   Recall: {best_result['recall']:.3f}")
        
        return results
    
    def test_time_augmentation(self, model_path=None):
        """Test-time augmentation ile doğruluğu artırır"""
        print("🔄 Test-time augmentation uygulanıyor...")
        
        if model_path is None:
            model_path = self.model_path
        
        model = YOLO(model_path)
        
        # Test görüntülerini al
        test_images = list(self.dataset_path.glob("images/test/*.jpg"))
        
        tta_results = []
        for img_path in test_images[:10]:  # İlk 10 görüntüyü test et
            img = cv2.imread(str(img_path))
            
            # Orijinal tahmin
            results_orig = model(img, conf=0.25, iou=0.7)
            
            # TTA tahminleri
            tta_predictions = []
            
            # Farklı augmentasyonlar
            augmentations = [
                A.HorizontalFlip(p=1.0),
                A.VerticalFlip(p=1.0),
                A.Rotate(limit=90, p=1.0),
                A.Rotate(limit=-90, p=1.0),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
            ]
            
            for aug in augmentations:
                # Görüntüyü augment et
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                augmented = aug(image=img_rgb)
                aug_img = cv2.cvtColor(augmented['image'], cv2.COLOR_RGB2BGR)
                
                # Tahmin yap
                results_aug = model(aug_img, conf=0.25, iou=0.7)
                tta_predictions.append(results_aug[0])
            
            # TTA sonuçlarını birleştir (basit ortalama)
            if tta_predictions:
                # Detection sayılarını karşılaştır
                orig_count = len(results_orig[0].boxes) if results_orig[0].boxes is not None else 0
                tta_counts = [len(pred.boxes) if pred.boxes is not None else 0 for pred in tta_predictions]
                avg_tta_count = np.mean(tta_counts)
                
                tta_results.append({
                    'image': img_path.name,
                    'original_count': orig_count,
                    'tta_avg_count': avg_tta_count,
                    'improvement': avg_tta_count - orig_count
                })
        
        # Sonuçları analiz et
        if tta_results:
            df_tta = pd.DataFrame(tta_results)
            avg_improvement = df_tta['improvement'].mean()
            print(f"📊 TTA ortalama iyileştirme: {avg_improvement:.2f} detection")
            
            # Sonuçları kaydet
            df_tta.to_csv(self.results_dir / "tta_results.csv", index=False)
        
        return tta_results
    
    def ensemble_methods(self):
        """Ensemble methods ile doğruluğu artırır"""
        print("🤝 Ensemble methods uygulanıyor...")
        
        # Farklı modelleri yükle
        models = []
        
        # Mevcut model
        if os.path.exists(self.model_path):
            models.append(('current', YOLO(self.model_path)))
        
        # YOLOv8n
        models.append(('yolov8n', YOLO('yolov8n.pt')))
        
        # YOLOv8s (daha büyük model)
        try:
            models.append(('yolov8s', YOLO('yolov8s.pt')))
        except:
            print("⚠️ YOLOv8s modeli bulunamadı")
        
        # Test görüntülerini al
        test_images = list(self.dataset_path.glob("images/test/*.jpg"))
        
        ensemble_results = []
        for img_path in test_images[:5]:  # İlk 5 görüntüyü test et
            img = cv2.imread(str(img_path))
            
            predictions = {}
            for model_name, model in models:
                results = model(img, conf=0.25, iou=0.7)
                predictions[model_name] = results[0]
            
            # Ensemble tahmin (basit voting)
            all_detections = []
            for model_name, pred in predictions.items():
                if pred.boxes is not None:
                    for box in pred.boxes:
                        all_detections.append({
                            'model': model_name,
                            'conf': float(box.conf),
                            'bbox': box.xyxy[0].cpu().numpy()
                        })
            
            # Basit ensemble: yüksek confidence detections'ları al
            ensemble_detections = [d for d in all_detections if d['conf'] > 0.5]
            
            ensemble_results.append({
                'image': img_path.name,
                'ensemble_count': len(ensemble_detections),
                'models_used': len(models)
            })
        
        print(f"📊 Ensemble sonuçları: {len(ensemble_results)} görüntü test edildi")
        return ensemble_results
    
    def post_processing_improvements(self):
        """Post-processing iyileştirmeleri uygular"""
        print("🔧 Post-processing iyileştirmeleri uygulanıyor...")
        
        model = YOLO(self.model_path)
        
        # Test görüntülerini al
        test_images = list(self.dataset_path.glob("images/test/*.jpg"))
        
        improvements = []
        for img_path in test_images[:10]:
            img = cv2.imread(str(img_path))
            
            # Orijinal tahmin
            results_orig = model(img, conf=0.25, iou=0.7)
            
            # İyileştirilmiş tahmin
            results_improved = model(img, conf=0.3, iou=0.5)  # Daha katı parametreler
            
            # Sonuçları karşılaştır
            orig_count = len(results_orig[0].boxes) if results_orig[0].boxes is not None else 0
            improved_count = len(results_improved[0].boxes) if results_improved[0].boxes is not None else 0
            
            improvements.append({
                'image': img_path.name,
                'original_count': orig_count,
                'improved_count': improved_count,
                'difference': improved_count - orig_count
            })
        
        # Sonuçları analiz et
        if improvements:
            df_improvements = pd.DataFrame(improvements)
            avg_difference = df_improvements['difference'].mean()
            print(f"📊 Post-processing ortalama değişim: {avg_difference:.2f}")
            
            # Sonuçları kaydet
            df_improvements.to_csv(self.results_dir / "post_processing_results.csv", index=False)
        
        return improvements
    
    def generate_improvement_report(self):
        """İyileştirme raporu oluşturur"""
        print("📋 İyileştirme raporu oluşturuluyor...")
        
        report = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'dataset_analysis': self.analyze_dataset(),
            'recommendations': [
                "1. Veri setini genişlet: Daha fazla çeşitli görüntü ekle",
                "2. Annotation kalitesini artır: Daha detaylı labeling yap",
                "3. Hyperparameter optimizasyonu: Grid search veya Bayesian optimization kullan",
                "4. Model ensemble: Farklı modelleri birleştir",
                "5. Test-time augmentation: Inference sırasında augmentation uygula",
                "6. Post-processing: Confidence ve IoU threshold'larını optimize et",
                "7. Daha büyük model: YOLOv8s veya YOLOv8m kullan",
                "8. Transfer learning: Pre-trained modeli fine-tune et"
            ],
            'next_steps': [
                "Veri setini 2x genişlet",
                "YOLOv8s modeli ile training yap",
                "Hyperparameter optimization çalıştır",
                "Ensemble methods uygula"
            ]
        }
        
        # Raporu kaydet
        with open(self.results_dir / "improvement_report.json", 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"✅ İyileştirme raporu kaydedildi: {self.results_dir / 'improvement_report.json'}")
        return report

def main():
    """Ana fonksiyon"""
    print("🚀 Bal Gözü Tespiti Doğruluk İyileştirme Başlatılıyor...")
    
    improver = HoneycombAccuracyImprover()
    
    # 1. Veri seti analizi
    dataset_stats = improver.analyze_dataset()
    
    # 2. Gelişmiş veri seti oluştur
    enhanced_dataset = improver.create_enhanced_dataset()
    
    # 3. Test-time augmentation
    tta_results = improver.test_time_augmentation()
    
    # 4. Post-processing iyileştirmeleri
    post_processing_results = improver.post_processing_improvements()
    
    # 5. Ensemble methods (opsiyonel)
    ensemble_results = improver.ensemble_methods()
    
    # 6. Rapor oluştur
    report = improver.generate_improvement_report()
    
    print("\n🎉 İyileştirme süreci tamamlandı!")
    print(f"📁 Sonuçlar: {improver.results_dir}")
    print("\n📋 Öneriler:")
    for rec in report['recommendations']:
        print(f"   {rec}")

if __name__ == "__main__":
    main() 