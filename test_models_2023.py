import os
import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from pathlib import Path

# Model yolları
nano_model_path = "yolov8_comparison_optimized_200_epochs/nano_optimized/weights/best.pt"
small_model_path = "yolov8_comparison_optimized_200_epochs/small_optimized/weights/best.pt"

# Test klasörü
test_folder = "2023"
output_base = "yolov8_comparison_optimized_200_epochs/model_comparison_2023_2"

def load_model(model_path, model_name):
    """Modeli yükle ve kontrol et"""
    if os.path.exists(model_path):
        print(f"{model_name} modeli yüklendi: {model_path}")
        return YOLO(model_path)
    else:
        print(f"HATA: {model_name} modeli bulunamadı: {model_path}")
        return None

def test_image_with_models(image_path, nano_model, small_model, output_dir):
    """Tek bir resmi her iki modelle test et"""
    # Resmi yükle
    image = cv2.imread(image_path)
    if image is None:
        print(f"Resim yüklenemedi: {image_path}")
        return
    
    image_name = os.path.basename(image_path)
    base_name = os.path.splitext(image_name)[0]
    
    # Her iki modelle tahmin yap
    results = {}
    
    if nano_model:
        nano_results = nano_model(image, conf=0.15)  # Güven eşiği
        results['nano'] = nano_results[0]
    
    if small_model:
        small_results = small_model(image, conf=0.15)  # Güven eşiği
        results['small'] = small_results[0]
    
    # Sonuçları görselleştir
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Orijinal resim
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Orijinal Resim')
    axes[0].axis('off')
    
    # Nano model sonuçları
    if 'nano' in results:
        nano_img = results['nano'].plot()
        axes[1].imshow(cv2.cvtColor(nano_img, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f'Nano Model\nTespit: {len(results["nano"].boxes)}')
        axes[1].axis('off')
    
    # Small model sonuçları
    if 'small' in results:
        small_img = results['small'].plot()
        axes[2].imshow(cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB))
        axes[2].set_title(f'Small Model\nTespit: {len(results["small"].boxes)}')
        axes[2].axis('off')
    
    plt.tight_layout()
    
    # Kaydet
    output_path = os.path.join(output_dir, f"{base_name}_comparison.jpg")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Ayrı ayrı da kaydet
    if 'nano' in results:
        nano_output = os.path.join(output_dir, "nano_detections", f"{base_name}_nano.jpg")
        os.makedirs(os.path.dirname(nano_output), exist_ok=True)
        cv2.imwrite(nano_output, results['nano'].plot())
    
    if 'small' in results:
        small_output = os.path.join(output_dir, "small_detections", f"{base_name}_small.jpg")
        os.makedirs(os.path.dirname(small_output), exist_ok=True)
        cv2.imwrite(small_output, results['small'].plot())
    
    return results

def main():
    print("Model karşılaştırma testi başlıyor...")
    
    # Modelleri yükle
    nano_model = load_model(nano_model_path, "Nano")
    small_model = load_model(small_model_path, "Small")
    
    if not nano_model and not small_model:
        print("Hiçbir model yüklenemedi!")
        return
    
    # Çıktı klasörünü oluştur
    os.makedirs(output_base, exist_ok=True)
    os.makedirs(os.path.join(output_base, "nano_detections"), exist_ok=True)
    os.makedirs(os.path.join(output_base, "small_detections"), exist_ok=True)
    
    # Test resimlerini al
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    test_images = []
    
    for file in os.listdir(test_folder):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            test_images.append(os.path.join(test_folder, file))
    
    print(f"Toplam {len(test_images)} test resmi bulundu.")
    
    # Her resmi test et
    results_summary = {
        'nano': {'total_detections': 0, 'processed_images': 0},
        'small': {'total_detections': 0, 'processed_images': 0}
    }
    
    for i, image_path in enumerate(test_images):
        print(f"İşleniyor ({i+1}/{len(test_images)}): {os.path.basename(image_path)}")
        
        results = test_image_with_models(image_path, nano_model, small_model, output_base)
        
        if results:
            if 'nano' in results:
                results_summary['nano']['total_detections'] += len(results['nano'].boxes)
                results_summary['nano']['processed_images'] += 1
            
            if 'small' in results:
                results_summary['small']['total_detections'] += len(results['small'].boxes)
                results_summary['small']['processed_images'] += 1
    
    # Özet raporu oluştur
    summary_file = os.path.join(output_base, "test_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("2023 Klasörü Model Karşılaştırma Testi Özeti\n")
        f.write("=" * 50 + "\n\n")
        
        if nano_model:
            f.write(f"Nano Model:\n")
            f.write(f"  İşlenen resim: {results_summary['nano']['processed_images']}\n")
            f.write(f"  Toplam tespit: {results_summary['nano']['total_detections']}\n")
            if results_summary['nano']['processed_images'] > 0:
                avg_detections = results_summary['nano']['total_detections'] / results_summary['nano']['processed_images']
                f.write(f"  Ortalama tespit/resim: {avg_detections:.2f}\n")
            f.write("\n")
        
        if small_model:
            f.write(f"Small Model:\n")
            f.write(f"  İşlenen resim: {results_summary['small']['processed_images']}\n")
            f.write(f"  Toplam tespit: {results_summary['small']['total_detections']}\n")
            if results_summary['small']['processed_images'] > 0:
                avg_detections = results_summary['small']['total_detections'] / results_summary['small']['processed_images']
                f.write(f"  Ortalama tespit/resim: {avg_detections:.2f}\n")
            f.write("\n")
        
        f.write(f"Sonuçlar şu klasörde kaydedildi: {output_base}\n")
        f.write("- comparison_*.jpg: Her iki modelin karşılaştırmalı sonuçları\n")
        f.write("- nano_detections/: Nano model tespitleri\n")
        f.write("- small_detections/: Small model tespitleri\n")
    
    print(f"\nTest tamamlandı!")
    print(f"Sonuçlar: {output_base}")
    print(f"Özet raporu: {summary_file}")

if __name__ == "__main__":
    main() 