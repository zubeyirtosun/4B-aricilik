#!/usr/bin/env python3
"""
Gelişmiş Bal Gözü Tespiti Training Scripti
==========================================

Bu script, daha büyük YOLO modelleri ve gelişmiş training teknikleri kullanarak
doğruluğu artırır.
"""

from ultralytics import YOLO
import yaml
import os
from pathlib import Path
import shutil
import json

class AdvancedHoneycombTrainer:
    def __init__(self, dataset_path="honeycomb_dataset"):
        self.dataset_path = Path(dataset_path)
        self.results_dir = Path("advanced_training_results")
        self.results_dir.mkdir(exist_ok=True)
        
    def train_yolov8s(self):
        """YOLOv8s modeli ile training"""
        print("🚀 YOLOv8s modeli ile training başlatılıyor...")
        
        # YOLOv8s modelini yükle
        model = YOLO('yolov8s.pt')
        
        # Training parametreleri
        train_args = {
            'data': str(self.dataset_path / 'dataset.yaml'),
            'epochs': 150,
            'batch': 16,
            'imgsz': 640,
            'project': str(self.results_dir),
            'name': 'yolov8s_training',
            'exist_ok': True,
            'patience': 30,
            'save_period': 10,
            'lr0': 0.01,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3.0,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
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
        }
        
        # Training başlat
        results = model.train(**train_args)
        
        print(f"✅ YOLOv8s training tamamlandı!")
        print(f"   mAP50: {results.results_dict.get('metrics/mAP50(B)', 0):.3f}")
        print(f"   Precision: {results.results_dict.get('metrics/precision(B)', 0):.3f}")
        print(f"   Recall: {results.results_dict.get('metrics/recall(B)', 0):.3f}")
        
        return results
    
    def train_yolov8m(self):
        """YOLOv8m modeli ile training (daha büyük model)"""
        print("🚀 YOLOv8m modeli ile training başlatılıyor...")
        
        # YOLOv8m modelini yükle
        model = YOLO('yolov8m.pt')
        
        # Training parametreleri (daha büyük model için optimize edilmiş)
        train_args = {
            'data': str(self.dataset_path / 'dataset.yaml'),
            'epochs': 200,
            'batch': 8,  # Daha küçük batch size
            'imgsz': 832,  # Daha büyük görüntü boyutu
            'project': str(self.results_dir),
            'name': 'yolov8m_training',
            'exist_ok': True,
            'patience': 40,
            'save_period': 10,
            'lr0': 0.005,  # Daha düşük learning rate
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 5.0,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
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
        }
        
        # Training başlat
        results = model.train(**train_args)
        
        print(f"✅ YOLOv8m training tamamlandı!")
        print(f"   mAP50: {results.results_dict.get('metrics/mAP50(B)', 0):.3f}")
        print(f"   Precision: {results.results_dict.get('metrics/precision(B)', 0):.3f}")
        print(f"   Recall: {results.results_dict.get('metrics/recall(B)', 0):.3f}")
        
        return results
    
    def create_enhanced_dataset_config(self):
        """Gelişmiş veri seti konfigürasyonu oluşturur"""
        print("📝 Gelişmiş veri seti konfigürasyonu oluşturuluyor...")
        
        # Mevcut dataset.yaml'ı oku
        dataset_yaml_path = self.dataset_path / 'dataset.yaml'
        
        if dataset_yaml_path.exists():
            with open(dataset_yaml_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Gelişmiş konfigürasyon
            enhanced_config = {
                'path': config.get('path', str(self.dataset_path)),
                'train': config.get('train', 'images/train'),
                'val': config.get('val', 'images/val'),
                'test': config.get('test', 'images/test'),
                'names': config.get('names', {0: 'honeycomb'}),
                'nc': config.get('nc', 1),
                # Gelişmiş parametreler
                'augmentation': {
                    'mosaic': 1.0,
                    'mixup': 0.1,
                    'copy_paste': 0.1,
                    'degrees': 10.0,
                    'translate': 0.1,
                    'scale': 0.9,
                    'shear': 0.0,
                    'perspective': 0.0,
                    'flipud': 0.0,
                    'fliplr': 0.5,
                    'hsv_h': 0.015,
                    'hsv_s': 0.7,
                    'hsv_v': 0.4,
                }
            }
            
            # Gelişmiş konfigürasyonu kaydet
            enhanced_yaml_path = self.results_dir / 'enhanced_dataset.yaml'
            with open(enhanced_yaml_path, 'w') as f:
                yaml.dump(enhanced_config, f, default_flow_style=False)
            
            print(f"✅ Gelişmiş konfigürasyon kaydedildi: {enhanced_yaml_path}")
            return enhanced_yaml_path
        
        return None
    
    def compare_models(self):
        """Farklı modelleri karşılaştırır"""
        print("📊 Model karşılaştırması yapılıyor...")
        
        models_to_compare = [
            ('yolov8n', 'runs/detect/train2/weights/best.pt'),
            ('yolov8s', self.results_dir / 'yolov8s_training/weights/best.pt'),
            ('yolov8m', self.results_dir / 'yolov8m_training/weights/best.pt'),
        ]
        
        comparison_results = []
        
        for model_name, model_path in models_to_compare:
            if os.path.exists(model_path):
                print(f"🔍 {model_name} modeli analiz ediliyor...")
                
                # Model'i yükle
                model = YOLO(model_path)
                
                # Validation yap
                results = model.val(data=str(self.dataset_path / 'dataset.yaml'))
                
                comparison_results.append({
                    'model': model_name,
                    'mAP50': results.results_dict.get('metrics/mAP50(B)', 0),
                    'precision': results.results_dict.get('metrics/precision(B)', 0),
                    'recall': results.results_dict.get('metrics/recall(B)', 0),
                    'f1': results.results_dict.get('metrics/mAP50(B)', 0),  # Basit F1
                    'model_size_mb': os.path.getsize(model_path) / (1024 * 1024)
                })
        
        # Sonuçları analiz et
        if comparison_results:
            print("\n📈 Model Karşılaştırma Sonuçları:")
            print("-" * 60)
            print(f"{'Model':<12} {'mAP50':<8} {'Precision':<10} {'Recall':<8} {'Size(MB)':<8}")
            print("-" * 60)
            
            for result in comparison_results:
                print(f"{result['model']:<12} {result['mAP50']:<8.3f} {result['precision']:<10.3f} {result['recall']:<8.3f} {result['model_size_mb']:<8.1f}")
            
            # En iyi modeli bul
            best_model = max(comparison_results, key=lambda x: x['mAP50'])
            print(f"\n🏆 En İyi Model: {best_model['model']} (mAP50: {best_model['mAP50']:.3f})")
            
            # Sonuçları kaydet
            with open(self.results_dir / 'model_comparison.json', 'w') as f:
                json.dump(comparison_results, f, indent=2)
        
        return comparison_results
    
    def generate_ensemble_model(self):
        """Ensemble model oluşturur"""
        print("🤝 Ensemble model oluşturuluyor...")
        
        # Mevcut modelleri bul
        models = []
        
        # YOLOv8n
        if os.path.exists('runs/detect/train2/weights/best.pt'):
            models.append(('yolov8n', 'runs/detect/train2/weights/best.pt'))
        
        # YOLOv8s
        yolov8s_path = self.results_dir / 'yolov8s_training/weights/best.pt'
        if yolov8s_path.exists():
            models.append(('yolov8s', str(yolov8s_path)))
        
        # YOLOv8m
        yolov8m_path = self.results_dir / 'yolov8m_training/weights/best.pt'
        if yolov8m_path.exists():
            models.append(('yolov8m', str(yolov8m_path)))
        
        if len(models) < 2:
            print("⚠️ Ensemble için en az 2 model gerekli!")
            return None
        
        # Ensemble script oluştur
        ensemble_script = f'''#!/usr/bin/env python3
"""
Ensemble Bal Gözü Tespiti
=========================

Bu script, birden fazla YOLO modelini birleştirerek daha doğru sonuçlar üretir.
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

class EnsembleHoneycombDetector:
    def __init__(self):
        self.models = []
        
        # Modelleri yükle
        model_paths = {paths}
        
        for model_name, model_path in model_paths.items():
            if Path(model_path).exists():
                self.models.append((model_name, YOLO(model_path)))
                print(f"✅ {{model_name}} modeli yüklendi")
        
        print(f"🤝 {{len(self.models)}} model ensemble'e hazır")
    
    def detect_ensemble(self, image_path, conf_threshold=0.25, iou_threshold=0.7):
        """
        Ensemble detection yapar
        
        Args:
            image_path: Görüntü dosya yolu
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold
        
        Returns:
            ensemble_results: Birleştirilmiş sonuçlar
        """
        
        # Görüntüyü yükle
        img = cv2.imread(image_path)
        
        # Her modelden tahmin al
        all_predictions = []
        
        for model_name, model in self.models:
            results = model(img, conf=conf_threshold, iou=iou_threshold)
            all_predictions.append(results[0])
        
        # Ensemble sonuçlarını birleştir
        ensemble_results = self._combine_predictions(all_predictions)
        
        return ensemble_results
    
    def _combine_predictions(self, predictions):
        """
        Tahminleri birleştirir (basit voting)
        
        Args:
            predictions: Model tahminleri listesi
        
        Returns:
            combined: Birleştirilmiş tahminler
        """
        
        # Basit ensemble: yüksek confidence detections'ları al
        all_detections = []
        
        for pred in predictions:
            if pred.boxes is not None:
                for box in pred.boxes:
                    all_detections.append({{
                        'conf': float(box.conf),
                        'bbox': box.xyxy[0].cpu().numpy(),
                        'cls': int(box.cls)
                    }})
        
        # Confidence'e göre sırala ve en yüksek olanları al
        all_detections.sort(key=lambda x: x['conf'], reverse=True)
        
        # NMS uygula (basit)
        final_detections = []
        for detection in all_detections:
            is_duplicate = False
            for final_det in final_detections:
                iou = self._calculate_iou(detection['bbox'], final_det['bbox'])
                if iou > 0.5:  # IoU threshold
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                final_detections.append(detection)
        
        return final_detections
    
    def _calculate_iou(self, bbox1, bbox2):
        """IoU hesaplar"""
        x1, y1, x2, y2 = bbox1
        x3, y3, x4, y4 = bbox2
        
        # Intersection
        x_left = max(x1, x3)
        y_top = max(y1, y3)
        x_right = min(x2, x4)
        y_bottom = min(y2, y4)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        
        # Union
        area1 = (x2 - x1) * (y2 - y1)
        area2 = (x4 - x3) * (y4 - y3)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0

if __name__ == "__main__":
    # Ensemble detector oluştur
    detector = EnsembleHoneycombDetector()
    
    # Test et
    test_image = "honeycomb_dataset/images/test/IMG20250529152620.jpg"
    if Path(test_image).exists():
        results = detector.detect_ensemble(test_image)
        print(f"🎯 Ensemble detection sonucu: {{len(results)}} bal gözü tespit edildi")
    else:
        print("⚠️ Test görüntüsü bulunamadı")
'''
        
        # Model path'lerini script'e ekle
        model_paths_str = "{\n"
        for model_name, model_path in models:
            model_paths_str += f"            '{model_name}': '{model_path}',\n"
        model_paths_str += "        }"
        
        ensemble_script = ensemble_script.replace("{paths}", model_paths_str)
        
        # Script'i kaydet
        ensemble_script_path = self.results_dir / 'ensemble_detector.py'
        with open(ensemble_script_path, 'w') as f:
            f.write(ensemble_script)
        
        print(f"✅ Ensemble script oluşturuldu: {ensemble_script_path}")
        return ensemble_script_path

def main():
    """Ana fonksiyon"""
    print("🚀 Gelişmiş Bal Gözü Tespiti Training Başlatılıyor...")
    
    trainer = AdvancedHoneycombTrainer()
    
    # 1. Gelişmiş veri seti konfigürasyonu
    enhanced_config = trainer.create_enhanced_dataset_config()
    
    # 2. YOLOv8s training (opsiyonel)
    print("\n" + "="*50)
    print("YOLOv8s training başlatılsın mı? (y/n): ", end="")
    choice = input().lower()
    
    if choice == 'y':
        yolov8s_results = trainer.train_yolov8s()
    
    # 3. YOLOv8m training (opsiyonel)
    print("\n" + "="*50)
    print("YOLOv8m training başlatılsın mı? (daha uzun sürer) (y/n): ", end="")
    choice = input().lower()
    
    if choice == 'y':
        yolov8m_results = trainer.train_yolov8m()
    
    # 4. Model karşılaştırması
    comparison_results = trainer.compare_models()
    
    # 5. Ensemble model oluştur
    ensemble_script = trainer.generate_ensemble_model()
    
    print("\n🎉 Gelişmiş training tamamlandı!")
    print(f"📁 Sonuçlar: {trainer.results_dir}")
    
    if ensemble_script:
        print(f"🤝 Ensemble script: {ensemble_script}")

if __name__ == "__main__":
    main() 