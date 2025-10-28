import os
import torch
from ultralytics import YOLO
import yaml
from pathlib import Path
import matplotlib.pyplot as plt
import cv2
import numpy as np
from PIL import Image

class HoneycombYOLOTrainer:
    def __init__(self, model_size='n'):  # n, s, m, l, x
        """
        YOLOv8 trainer for honeycomb detection
        model_size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
        """
        self.model_size = model_size
        self.model = YOLO(f'yolov8{model_size}.pt')  # Pre-trained model indir
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
    def check_dataset(self, dataset_yaml_path):
        """Dataset'in doğru formatda olup olmadığını kontrol et"""
        with open(dataset_yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        print("Dataset Konfigürasyonu:")
        print(f"Path: {config['path']}")
        print(f"Classes: {config['nc']}")
        print(f"Class names: {config['names']}")
        
        # Dataset klasörlerini kontrol et
        dataset_path = Path(config['path'])
        for split in ['train', 'val', 'test']:
            img_dir = dataset_path / 'images' / split
            lbl_dir = dataset_path / 'labels' / split
            
            if img_dir.exists():
                img_count = len(list(img_dir.glob('*.jpg'))) + len(list(img_dir.glob('*.png')))
                lbl_count = len(list(lbl_dir.glob('*.txt'))) if lbl_dir.exists() else 0
                print(f"{split.capitalize()}: {img_count} görüntü, {lbl_count} label")
            else:
                print(f"UYARI: {img_dir} bulunamadı!")
        
        return config
    
    def train_model(self, dataset_yaml_path, epochs=100, batch_size=16, 
                   image_size=640, patience=50, save_period=10):
        """
        Model training
        """
        print(f"YOLOv8{self.model_size} training başlıyor...")
        
        # Training parametreleri
        training_args = {
            'data': dataset_yaml_path,
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': image_size,
            'device': self.device,
            'patience': patience,  # Early stopping patience
            'save_period': save_period,  # Her kaç epoch'ta checkpoint kaydet
            'cache': True,  # Dataset'i RAM'e cache et (hızlanma için)
            'cos_lr': True,  # Cosine learning rate scheduler
            'close_mosaic': 10,  # Son 10 epoch'ta mosaic augmentation'ı kapat
            'mixup': 0.1,  # Mixup augmentation
            'copy_paste': 0.1,  # Copy-paste augmentation
            'degrees': 10.0,  # Random rotation
            'translate': 0.2,  # Random translation
            'scale': 0.9,  # Random scaling
            'fliplr': 0.5,  # Horizontal flip probability
            'mosaic': 1.0,  # Mosaic augmentation probability
            'hsv_h': 0.015,  # HSV Hue augmentation
            'hsv_s': 0.7,  # HSV Saturation augmentation
            'hsv_v': 0.4,  # HSV Value augmentation
        }
        
        # Training başlat
        results = self.model.train(**training_args)
        
        print("Training tamamlandı!")
        return results
    
    def evaluate_model(self, dataset_yaml_path):
        """Model performansını değerlendir"""
        print("Model evaluasyonu başlıyor...")
        
        # Validation set üzerinde evaluate
        results = self.model.val(data=dataset_yaml_path)
        
        # Metrikleri yazdır
        print(f"mAP50: {results.box.map50:.4f}")
        print(f"mAP50-95: {results.box.map:.4f}")
        print(f"Precision: {results.box.mp:.4f}")
        print(f"Recall: {results.box.mr:.4f}")
        
        return results
    
    def test_single_image(self, image_path, conf_threshold=0.5):
        """Tek görüntü üzerinde test"""
        results = self.model(image_path, conf=conf_threshold)
        
        # Sonuçları visualize et
        annotated_image = results[0].plot()
        
        # Deteksiyonları yazdır
        for i, detection in enumerate(results[0].boxes.data):
            x1, y1, x2, y2, conf, cls = detection
            print(f"Detection {i+1}: Confidence={conf:.3f}, "
                  f"BBox=({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f})")
        
        return annotated_image, results
    
    def export_model(self, format='onnx', optimize=True):
        """
        Model'i farklı formatlara export et
        Formats: 'onnx', 'tflite', 'torchscript', 'coreml'
        """
        print(f"Model {format} formatına export ediliyor...")
        
        if format == 'tflite':
            # TensorFlow Lite için INT8 quantization
            self.model.export(format='tflite', int8=True)
        elif format == 'onnx':
            # ONNX format (Raspberry Pi için ideal)
            self.model.export(format='onnx', optimize=optimize)
        else:
            self.model.export(format=format)
        
        print(f"Export tamamlandı: {format}")
    
    def visualize_training_results(self, results_dir="runs/detect/train"):
        """Training sonuçlarını görselleştir"""
        results_path = Path(results_dir)
        
        # Training curves
        if (results_path / "results.png").exists():
            img = Image.open(results_path / "results.png")
            plt.figure(figsize=(15, 10))
            plt.imshow(img)
            plt.axis('off')
            plt.title("Training Results")
            plt.show()
        
        # Confusion matrix
        if (results_path / "confusion_matrix.png").exists():
            img = Image.open(results_path / "confusion_matrix.png")
            plt.figure(figsize=(8, 8))
            plt.imshow(img)
            plt.axis('off')
            plt.title("Confusion Matrix")
            plt.show()
        
        # Validation predictions
        val_batch_path = results_path / "val_batch0_pred.jpg"
        if val_batch_path.exists():
            img = Image.open(val_batch_path)
            plt.figure(figsize=(15, 10))
            plt.imshow(img)
            plt.axis('off')
            plt.title("Validation Predictions")
            plt.show()

def google_colab_setup():
    """Google Colab için setup"""
    print("Google Colab setup başlıyor...")
    
    # GPU kontrol
    if torch.cuda.is_available():
        print(f"GPU mevcut: {torch.cuda.get_device_name()}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("GPU bulunamadı, CPU kullanılacak")
    
    # Mount Google Drive (dataset için)
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("Google Drive mount edildi")
    except:
        print("Google Colab dışında çalışıyorsunuz")
    
    # Gerekli paketleri yükle
    os.system("pip install ultralytics")
    
def main_training_pipeline():
    """Ana training pipeline"""
    
    # Google Colab setup (eğer Colab'daysa)
    google_colab_setup()
    
    # Local dataset path
    dataset_yaml = "honeycomb_dataset/dataset.yaml"
    
    # Trainer oluştur
    trainer = HoneycombYOLOTrainer(model_size='n')  # Nano model (hızlı)
    
    # Dataset kontrol
    config = trainer.check_dataset(dataset_yaml)
    
    # Training
    results = trainer.train_model(
        dataset_yaml_path=dataset_yaml,
        epochs=100,
        batch_size=16,
        image_size=640,
        patience=20
    )
    
    # Evaluation
    eval_results = trainer.evaluate_model(dataset_yaml)
    
    # Model export (Raspberry Pi için)
    trainer.export_model('onnx')  # ONNX format
    trainer.export_model('tflite')  # TensorFlow Lite
    
    # Sonuçları visualize et
    trainer.visualize_training_results()
    
    print("Training pipeline tamamlandı!")

# Raspberry Pi deployment için inference class
class HoneycombInference:
    def __init__(self, model_path, conf_threshold=0.5):
        """
        Raspberry Pi'de inference için optimized class
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
    def detect_realtime(self, camera_id=0):
        """Real-time detection"""
        cap = cv2.VideoCapture(camera_id)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detection
            results = self.model(frame, conf=self.conf_threshold, verbose=False)
            
            # Annotate
            annotated_frame = results[0].plot()
            
            # FPS hesapla ve göster
            cv2.putText(annotated_frame, f"Detections: {len(results[0].boxes)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Honeycomb Detection', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def detect_batch(self, image_dir, output_dir):
        """Batch detection for multiple images"""
        image_paths = list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))
        
        Path(output_dir).mkdir(exist_ok=True)
        
        for img_path in image_paths:
            results = self.model(str(img_path), conf=self.conf_threshold)
            annotated_image = results[0].plot()
            
            output_path = Path(output_dir) / f"detected_{img_path.name}"
            cv2.imwrite(str(output_path), annotated_image)
            
            print(f"Processed: {img_path.name} -> {len(results[0].boxes)} detections")

if __name__ == "__main__":
    # Training için
    main_training_pipeline()
    
    # Raspberry Pi'de inference için:
    # inference = HoneycombInference("best.pt", conf_threshold=0.5)
    # inference.detect_realtime(camera_id=0) 