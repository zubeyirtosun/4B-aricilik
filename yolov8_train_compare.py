from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt

# Dataset ve model yolları
dataset_path = "honeycomb_dataset/dataset.yaml"
models = {
    "nano_optimized": "yolov8n.pt",
    "small_optimized": "yolov8s.pt"
}

def plot_and_save_graphs(df, model_name):
    plt.figure(figsize=(15, 10))
    
    # Loss grafikleri
    plt.subplot(2, 3, 1)
    plt.plot(df['epoch'], df['train/box_loss'], label='Train Box Loss')
    plt.plot(df['epoch'], df['val/box_loss'], label='Val Box Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Box Loss')
    plt.title(f'{model_name.capitalize()} Box Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Classification Loss
    plt.subplot(2, 3, 2)
    plt.plot(df['epoch'], df['train/cls_loss'], label='Train Cls Loss')
    plt.plot(df['epoch'], df['val/cls_loss'], label='Val Cls Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Classification Loss')
    plt.title(f'{model_name.capitalize()} Classification Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # mAP grafikleri
    plt.subplot(2, 3, 3)
    plt.plot(df['epoch'], df['metrics/mAP_0.5'], label='mAP@0.5', linewidth=2)
    plt.plot(df['epoch'], df['metrics/mAP_0.5:0.95'], label='mAP@0.5:0.95', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('mAP')
    plt.title(f'{model_name.capitalize()} mAP')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Precision ve Recall
    plt.subplot(2, 3, 4)
    plt.plot(df['epoch'], df['metrics/precision(B)'], label='Precision', linewidth=2)
    plt.plot(df['epoch'], df['metrics/recall(B)'], label='Recall', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.title(f'{model_name.capitalize()} Precision & Recall')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Learning Rate
    plt.subplot(2, 3, 5)
    plt.plot(df['epoch'], df['lr/pg0'], label='Learning Rate', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title(f'{model_name.capitalize()} Learning Rate')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Training Time
    plt.subplot(2, 3, 6)
    plt.plot(df['epoch'], df['time'], label='Training Time', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Time (seconds)')
    plt.title(f'{model_name.capitalize()} Training Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{model_name}_training_graphs.png", dpi=300, bbox_inches='tight')
    plt.show()
    print(f"{model_name} için detaylı grafikler kaydedildi ve gösterildi.")

for model_name, model_weight in models.items():
    print(f"🚀 {model_name} modeli optimize edilmiş parametrelerle eğitiliyor...")
    model = YOLO(model_weight)
    
    # İyileştirilmiş training parametreleri
    results = model.train(
        data=dataset_path,
        epochs=200,  # Daha uzun eğitim
        imgsz=640,
        project="yolov8_comparison_optimized_200_epochs",
        name=model_name,
        save=True,
        verbose=True,
        
        # Hyperparameter optimizasyonu
        lr0=0.005,  # Daha düşük learning rate
        lrf=0.01,   # Learning rate scheduler
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5.0,  # Daha uzun warmup
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # Loss weights
        box=7.5,
        cls=0.5,
        dfl=1.5,
        
        # Gelişmiş augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,      # Daha fazla rotasyon
        translate=0.2,     # Daha fazla çeviri
        scale=0.8,         # Daha fazla ölçekleme
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,        # Mosaic augmentation
        mixup=0.2,         # Mixup augmentation
        copy_paste=0.2,    # Copy-paste augmentation
        auto_augment='randaugment',  # Otomatik augmentation
        erasing=0.4,
        
        # Training optimizasyonu
        patience=50,       # Early stopping
        save_period=20,    # Checkpoint kaydetme
        cache=True,        # Dataset cache
        cos_lr=True,       # Cosine learning rate
        close_mosaic=10,   # Son 10 epoch'ta mosaic kapat
        exist_ok=True,
    )
    
    # Logları kaydet
    try:
        import os
        log_file = f"yolov8_comparison_optimized_200_epochs/{model_name}/results.csv"
        if os.path.exists(log_file):
            df = pd.read_csv(log_file)
            csv_path = f"yolov8_comparison_optimized_200_epochs/{model_name}_logs.csv"
            df.to_csv(csv_path, index=False)
            print(f"✅ {model_name} logları {csv_path} olarak kaydedildi.")
            
            # Detaylı grafik çizdir
            plot_and_save_graphs(df, model_name)
            
            # Sonuçları yazdır
            final_map = df['metrics/mAP50(B)'].iloc[-1]
            final_map_95 = df['metrics/mAP50-95(B)'].iloc[-1]
            final_precision = df['metrics/precision(B)'].iloc[-1]
            final_recall = df['metrics/recall(B)'].iloc[-1]
            
            print(f"🎉 {model_name} Final Sonuçları:")
            print(f"   mAP@0.5: {final_map:.4f}")
            print(f"   mAP@0.5:0.95: {final_map_95:.4f}")
            print(f"   Precision: {final_precision:.4f}")
            print(f"   Recall: {final_recall:.4f}")
            
        else:
            print(f"❌ {model_name} için log dosyası bulunamadı: {log_file}")
    except Exception as e:
        print(f"❌ {model_name} için log kaydetme hatası: {e}")

print("🎉 Tüm optimize edilmiş eğitimler tamamlandı!") 