#!/usr/bin/env python3
"""
YOLOv8m modelini optimize edilmiş parametrelerle eğitme scripti
"""

from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_training_curves(df, model_name):
    """Eğitim eğrilerini çiz"""
    plt.figure(figsize=(15, 10))
    
    # Loss grafikleri
    plt.subplot(2, 3, 1)
    plt.plot(df['epoch'], df['train/box_loss'], label='Train Box Loss', alpha=0.8)
    plt.plot(df['epoch'], df['val/box_loss'], label='Val Box Loss', alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('Box Loss')
    plt.title(f'{model_name} Box Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Classification Loss
    plt.subplot(2, 3, 2)
    plt.plot(df['epoch'], df['train/cls_loss'], label='Train Cls Loss', alpha=0.8)
    plt.plot(df['epoch'], df['val/cls_loss'], label='Val Cls Loss', alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('Classification Loss')
    plt.title(f'{model_name} Classification Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # mAP grafikleri
    plt.subplot(2, 3, 3)
    plt.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5', linewidth=2, color='blue')
    plt.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', linewidth=2, color='red')
    plt.xlabel('Epoch')
    plt.ylabel('mAP')
    plt.title(f'{model_name} mAP')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Precision ve Recall
    plt.subplot(2, 3, 4)
    plt.plot(df['epoch'], df['metrics/precision(B)'], label='Precision', linewidth=2, color='green')
    plt.plot(df['epoch'], df['metrics/recall(B)'], label='Recall', linewidth=2, color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.title(f'{model_name} Precision & Recall')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Learning Rate
    plt.subplot(2, 3, 5)
    plt.plot(df['epoch'], df['lr/pg0'], label='Learning Rate', linewidth=2, color='purple')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title(f'{model_name} Learning Rate')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Training Time
    plt.subplot(2, 3, 6)
    plt.plot(df['epoch'], df['time'], label='Training Time', linewidth=2, color='brown')
    plt.xlabel('Epoch')
    plt.ylabel('Time (seconds)')
    plt.title(f'{model_name} Training Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{model_name}_training_curves.png", dpi=300, bbox_inches='tight')
    plt.show()
    print(f"📊 {model_name} eğitim eğrileri kaydedildi.")

def main():
    print("🚀 YOLOv8m modeli optimize edilmiş parametrelerle eğitiliyor...")
    
    # Model yükle
    model = YOLO("yolov8m.pt")
    
    # Dataset yolu
    dataset_path = "honeycomb_dataset/dataset.yaml"
    
    # İyileştirilmiş training parametreleri
    results = model.train(
        data=dataset_path,
        epochs=200,
        imgsz=640,
        project="yolov8_comparison_optimized_200_epochs",
        name="medium_optimized",
        save=True,
        verbose=True,
        
        # Hyperparameter optimizasyonu
        lr0=0.01,           # Daha yüksek başlangıç learning rate
        lrf=0.001,          # Learning rate scheduler
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=10.0,  # Daha uzun warmup
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # Loss weights - daha agresif
        box=10.0,           # Box loss weight artır
        cls=2.0,            # Classification loss weight
        dfl=2.0,            # DFL loss weight
        
        # Gelişmiş augmentation
        hsv_h=0.02,         # Hue variation
        hsv_s=0.8,          # Saturation variation
        hsv_v=0.5,          # Value variation
        degrees=20.0,       # Daha fazla rotasyon
        translate=0.3,      # Daha fazla çeviri
        scale=0.9,          # Daha fazla ölçekleme
        shear=5.0,          # Shear transformation
        perspective=0.001,  # Perspective transform
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,         # Mosaic augmentation
        mixup=0.3,          # Mixup augmentation
        copy_paste=0.3,     # Copy-paste augmentation
        auto_augment='randaugment',  # Otomatik augmentation
        erasing=0.4,
        
        # Training optimizasyonu
        patience=50,        # Early stopping
        save_period=20,     # Checkpoint kaydetme
        cache=True,         # Dataset cache
        cos_lr=True,        # Cosine learning rate
        close_mosaic=10,    # Son 10 epoch'ta mosaic kapat
        exist_ok=True,
        
        # Optimizer
        optimizer="AdamW",  # AdamW optimizer
        weight_decay=0.001, # Weight decay
        
        # Label smoothing
        label_smoothing=0.1,
    )
    
    print("✅ Eğitim tamamlandı!")
    
    # Logları kaydet ve analiz et
    try:
        log_file = f"yolov8_comparison_optimized_200_epochs/medium_optimized/results.csv"
        if os.path.exists(log_file):
            df = pd.read_csv(log_file)
            csv_path = f"yolov8_comparison_optimized_200_epochs/medium_optimized_logs.csv"
            df.to_csv(csv_path, index=False)
            print(f"✅ Loglar {csv_path} olarak kaydedildi.")
            
            # Eğitim eğrilerini çiz
            plot_training_curves(df, "YOLOv8m_Optimized")
            
            # Final sonuçları yazdır
            final_map50 = df['metrics/mAP50(B)'].iloc[-1]
            final_map95 = df['metrics/mAP50-95(B)'].iloc[-1]
            final_precision = df['metrics/precision(B)'].iloc[-1]
            final_recall = df['metrics/recall(B)'].iloc[-1]
            
            print(f"\n🎉 YOLOv8m Final Sonuçları:")
            print(f"   mAP@0.5: {final_map50:.4f} ({final_map50*100:.2f}%)")
            print(f"   mAP@0.5:0.95: {final_map95:.4f} ({final_map95*100:.2f}%)")
            print(f"   Precision: {final_precision:.4f} ({final_precision*100:.2f}%)")
            print(f"   Recall: {final_recall:.4f} ({final_recall*100:.2f}%)")
            
            # En iyi sonuçları bul
            best_map50 = df['metrics/mAP50(B)'].max()
            best_map95 = df['metrics/mAP50-95(B)'].max()
            best_precision = df['metrics/precision(B)'].max()
            best_recall = df['metrics/recall(B)'].max()
            
            print(f"\n🏆 En İyi Sonuçlar:")
            print(f"   En İyi mAP@0.5: {best_map50:.4f} ({best_map50*100:.2f}%)")
            print(f"   En İyi mAP@0.5:0.95: {best_map95:.4f} ({best_map95*100:.2f}%)")
            print(f"   En İyi Precision: {best_precision:.4f} ({best_precision*100:.2f}%)")
            print(f"   En İyi Recall: {best_recall:.4f} ({best_recall*100:.2f}%)")
            
        else:
            print(f"❌ Log dosyası bulunamadı: {log_file}")
    except Exception as e:
        print(f"❌ Log analizi hatası: {e}")

if __name__ == "__main__":
    main() 