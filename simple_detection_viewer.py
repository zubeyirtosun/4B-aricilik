#!/usr/bin/env python3
"""
Basit Detection Gösterici
OpenCV'nin tespit ettiği bal gözlerini büyük renkli dairelerle göster
"""

import cv2
import numpy as np
from pathlib import Path
from opencv_honeycomb_detector import HoneycombDetector

def show_detections_clearly(image_path):
    """Detection sonuçlarını açık şekilde göster"""
    print(f"\n🎯 DETECTION SONUCU: {image_path.name}")
    print("=" * 50)
    
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        print("❌ Görüntü yüklenemedi!")
        return
    
    # Resize if too large
    h, w = image.shape[:2]
    if w > 1400:
        scale = 1400 / w
        new_w, new_h = int(w * scale), int(h * scale)
        image = cv2.resize(image, (new_w, new_h))
        print(f"📏 Resize edildi: {w}x{h} -> {new_w}x{new_h}")
    
    # Create detector
    detector = HoneycombDetector()
    
    # Run detection
    cell_info, debug_images = detector.detect_honeycomb_cells(image)
    
    # Create result image
    result = image.copy()
    
    print(f"✅ TOPLAM TESPİT: {len(cell_info)} bal gözü")
    print()
    
    if len(cell_info) == 0:
        print("❌ Hiç bal gözü tespit edilmedi!")
        cv2.imshow('Detection Sonucu - ESC: Kapat', result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
    
    # Colors for different detections
    colors = [
        (0, 255, 0),      # Parlak Yeşil
        (0, 0, 255),      # Parlak Kırmızı  
        (255, 0, 255),    # Parlak Magenta
        (0, 255, 255),    # Parlak Cyan
        (255, 255, 0),    # Parlak Sarı
        (128, 0, 255),    # Mor
        (255, 128, 0),    # Turuncu
        (0, 128, 255),    # Açık Mavi
    ]
    
    # Draw detections
    for i, cell in enumerate(cell_info):
        color = colors[i % len(colors)]
        center = cell['center']
        area = cell['area']
        
        # Büyük daire (tespit edilen alan)
        radius = int(np.sqrt(area / np.pi)) + 10  # Alan'dan radius hesapla + margin
        cv2.circle(result, center, radius, color, 4)
        
        # Merkez nokta (çok büyük)
        cv2.circle(result, center, 12, color, -1)
        
        # Beyaz outline (daha görünür olsun)
        cv2.circle(result, center, radius, (255, 255, 255), 6)
        cv2.circle(result, center, radius, color, 4)
        
        # Numara (çok büyük font)
        font_scale = 2.0
        thickness = 4
        
        # Text size hesapla
        text = str(i + 1)
        (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        # Text pozisyonu (merkezin üstünde)
        text_x = center[0] - text_w // 2
        text_y = center[1] - radius - 20
        
        # Text background (siyah dikdörtgen)
        cv2.rectangle(result, 
                     (text_x - 10, text_y - text_h - 10), 
                     (text_x + text_w + 10, text_y + 10),
                     (0, 0, 0), -1)
        
        # Text (beyaz outline + renkli)
        cv2.putText(result, text, (text_x, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness + 2)
        cv2.putText(result, text, (text_x, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        
        # Terminal'de detayları yazdır
        print(f"🎯 TESPİT {i+1}:")
        print(f"   📍 Koordinat: ({center[0]}, {center[1]})")
        print(f"   📐 Alan: {area:.1f} piksel")
        print(f"   🔵 Circularity: {cell['circularity']:.3f}")
        print(f"   🎨 Renk: {color}")
        print()
    
    # Legend ekle (sağ üst köşe)
    legend_x, legend_y = result.shape[1] - 250, 30
    cv2.rectangle(result, (legend_x - 10, legend_y - 25), 
                 (result.shape[1] - 10, legend_y + len(cell_info) * 30 + 10), 
                 (0, 0, 0), -1)
    cv2.rectangle(result, (legend_x - 10, legend_y - 25), 
                 (result.shape[1] - 10, legend_y + len(cell_info) * 30 + 10), 
                 (255, 255, 255), 2)
    
    cv2.putText(result, "TESPIT EDILEN:", 
               (legend_x, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    for i, cell in enumerate(cell_info):
        color = colors[i % len(colors)]
        y_pos = legend_y + 25 + i * 30
        
        # Renkli daire
        cv2.circle(result, (legend_x + 15, y_pos), 8, color, -1)
        cv2.circle(result, (legend_x + 15, y_pos), 8, (255, 255, 255), 2)
        
        # Text
        cv2.putText(result, f"Bal Gozu {i+1}", 
                   (legend_x + 35, y_pos + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Title ekle
    title = f"DETECTION SONUCU: {len(cell_info)} BAL GOZU TESPIT EDILDI"
    cv2.putText(result, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
    cv2.putText(result, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    # Instructions
    instructions = "ESC: Kapat  |  S: Kaydet  |  SPACE: Devam"
    cv2.putText(result, instructions, (20, result.shape[0] - 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Show result
    cv2.imshow(f'BAL GOZU DETECTION - {image_path.name}', result)
    
    print("🖼️  GÖRÜNTÜ AÇILDI!")
    print("   ESC: Kapat")
    print("   S: Sonucu kaydet")
    print("   SPACE: Devam et")
    
    while True:
        key = cv2.waitKey(0) & 0xFF
        
        if key == 27:  # ESC
            break
        elif key == ord('s'):  # Save
            output_path = f"detection_result_{image_path.stem}.jpg"
            cv2.imwrite(output_path, result)
            print(f"💾 Sonuç kaydedildi: {output_path}")
        elif key == ord(' '):  # SPACE
            break
    
    cv2.destroyAllWindows()
    
    return result, cell_info

def test_multiple_images():
    """Birden fazla görüntüyü test et"""
    image_folder = Path("/home/zub/programFiles/projects/staj2/2025")
    image_files = list(image_folder.glob("*.jpg"))[:5]  # İlk 5 görüntü
    
    print(f"🔍 {len(image_files)} görüntü test edilecek")
    
    for i, img_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Test ediliyor...")
        
        result, detections = show_detections_clearly(img_path)
        
        if i < len(image_files):
            cont = input(f"\n➡️  Sonraki görüntüye geç? (y/n): ")
            if cont.lower() not in ['y', 'yes', 'evet']:
                break

def main():
    """Ana fonksiyon"""
    print("👁️  BASİT DETECTION GÖSTERİCİ")
    print("=" * 40)
    
    image_folder = Path("/home/zub/programFiles/projects/staj2/2025")
    image_files = list(image_folder.glob("*.jpg"))
    
    if not image_files:
        print("❌ Görüntü bulunamadı!")
        return
    
    print(f"📸 {len(image_files)} görüntü bulundu")
    
    print("\n🎯 Ne yapmak istiyorsun?")
    print("1. İlk görüntüyü test et")
    print("2. Belirli bir görüntüyü seç")
    print("3. İlk 5 görüntüyü sırayla test et")
    
    choice = input("\nSeçiminizi yapın (1-3): ")
    
    if choice == '1':
        show_detections_clearly(image_files[0])
    
    elif choice == '2':
        print("\nMevcut görüntüler:")
        for i, img in enumerate(image_files[:10], 1):
            print(f"   {i}. {img.name}")
        
        try:
            idx = int(input("Hangi görüntü? (1-10): ")) - 1
            if 0 <= idx < len(image_files):
                show_detections_clearly(image_files[idx])
        except:
            print("Geçersiz seçim!")
    
    elif choice == '3':
        test_multiple_images()
    
    print("\n🎉 Test tamamlandı!")

if __name__ == "__main__":
    main() 