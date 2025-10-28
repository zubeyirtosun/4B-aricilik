#!/usr/bin/env python3
"""
Görsel Detection Test
OpenCV'nin tespit ettiği yerleri açık şekilde gösterme
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from opencv_honeycomb_detector import HoneycombDetector

class VisualDetectionTester:
    def __init__(self, image_folder="/home/zub/programFiles/projects/staj2/2025"):
        self.image_folder = Path(image_folder)
        self.detector = HoneycombDetector()
    
    def test_single_image_detailed(self, image_path, show_steps=True):
        """Tek görüntüyü detaylı test et ve tüm adımları göster"""
        print(f"\n🔍 Detaylı test: {image_path.name}")
        
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            print("❌ Görüntü yüklenemedi!")
            return None
        
        # Resize if too large
        h, w = image.shape[:2]
        original_size = (w, h)
        if w > 1600:
            scale = 1600 / w
            new_w, new_h = int(w * scale), int(h * scale)
            image = cv2.resize(image, (new_w, new_h))
            print(f"📏 Resize: {w}x{h} -> {new_w}x{new_h}")
        
        # Run detection
        cell_info, debug_images = self.detector.detect_honeycomb_cells(image)
        
        print(f"✅ Tespit edilen bal gözü sayısı: {len(cell_info)}")
        
        # Create detailed visualization
        result_detailed = self.create_detailed_visualization(image, cell_info, debug_images)
        
        if show_steps:
            self.show_all_detection_steps(debug_images, cell_info)
        
        return result_detailed, cell_info, debug_images
    
    def create_detailed_visualization(self, original_image, cell_info, debug_images):
        """Detaylı görselleştirme oluştur"""
        result_image = original_image.copy()
        
        print(f"\n📊 TESPİT DETAYLARI:")
        print("=" * 50)
        
        for i, cell in enumerate(cell_info, 1):
            center = cell['center']
            area = cell['area']
            circularity = cell['circularity']
            vertices = cell['vertices']
            bbox = cell['bounding_box']
            
            # Farklı renklerle işaretle
            colors = [
                (0, 255, 0),    # Yeşil
                (255, 0, 0),    # Mavi  
                (0, 0, 255),    # Kırmızı
                (255, 255, 0),  # Cyan
                (255, 0, 255),  # Magenta
            ]
            color = colors[(i-1) % len(colors)]
            
            # Contour çiz (kalın)
            cv2.drawContours(result_image, [cell['contour']], -1, color, 3)
            
            # Merkez nokta (büyük daire)
            cv2.circle(result_image, center, 8, color, -1)
            
            # Numara (büyük font)
            cv2.putText(result_image, str(i), 
                       (center[0]-15, center[1]-15),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            
            # Bounding box
            x, y, w, h = bbox
            cv2.rectangle(result_image, (x, y), (x+w, y+h), color, 2)
            
            # Info box
            info_y = 30 + (i-1) * 80
            cv2.rectangle(result_image, (10, info_y-25), (400, info_y+50), (0, 0, 0), -1)
            cv2.rectangle(result_image, (10, info_y-25), (400, info_y+50), color, 2)
            
            cv2.putText(result_image, f"Bal Gozu {i}:", 
                       (15, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(result_image, f"Alan: {area:.1f}", 
                       (15, info_y+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(result_image, f"Circularity: {circularity:.2f}", 
                       (15, info_y+30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(result_image, f"Vertices: {vertices}", 
                       (15, info_y+45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Terminal'de detayları yazdır
            print(f"🎯 Bal Gözü {i}:")
            print(f"   📍 Merkez: {center}")
            print(f"   📐 Alan: {area:.1f} piksel")
            print(f"   🔵 Circularity: {circularity:.3f}")
            print(f"   🔺 Köşe sayısı: {vertices}")
            print(f"   📦 Bounding box: {bbox}")
            print()
        
        return result_image
    
    def show_all_detection_steps(self, debug_images, cell_info):
        """Tüm detection adımlarını göster"""
        steps = [
            ('original', 'Orijinal Görüntü'),
            ('gray', 'Gri Seviye'),
            ('blurred', 'Bulanıklaştırılmış'),
            ('equalized', 'Histogram Equalized'),
            ('adaptive_thresh', 'Adaptive Threshold'),
            ('opened', 'Morphological Opening'),
            ('closed', 'Morphological Closing'),
            ('result', 'Tespit Sonucu')
        ]
        
        # Create subplot
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        
        for i, (key, title) in enumerate(steps):
            img = debug_images[key]
            
            if len(img.shape) == 3:
                # BGR to RGB for matplotlib
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[i].imshow(img_rgb)
            else:
                axes[i].imshow(img, cmap='gray')
            
            axes[i].set_title(f"{title}\n({len(cell_info)} tespit)", fontsize=10)
            axes[i].axis('off')
        
        plt.suptitle('OpenCV Bal Gözü Detection Adımları', fontsize=16)
        plt.tight_layout()
        
        # Save plot
        output_path = f"detection_steps_analysis.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"📊 Detection adımları kaydedildi: {output_path}")
        
        plt.show()
    
    def interactive_detection_review(self, image_path):
        """İnteraktif detection inceleme"""
        print(f"\n🖱️  İnteraktif İnceleme: {image_path.name}")
        
        result_image, cell_info, debug_images = self.test_single_image_detailed(image_path, show_steps=False)
        
        if not cell_info:
            print("❌ Hiç tespit edilmedi!")
            return
        
        # Show result with instructions
        display_img = result_image.copy()
        
        # Add instructions
        instruction_y = result_image.shape[0] - 100
        cv2.rectangle(display_img, (10, instruction_y-20), 
                     (600, result_image.shape[0]-10), (0, 0, 0), -1)
        
        instructions = [
            "KONTROLLER:",
            "1-9: Bal gözü detayını göster",
            "S: Tüm detection steps",
            "ESC: Çıkış"
        ]
        
        for i, instruction in enumerate(instructions):
            cv2.putText(display_img, instruction, 
                       (15, instruction_y + i*15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Detection İnceleme', display_img)
        
        while True:
            key = cv2.waitKey(0) & 0xFF
            
            if key == 27:  # ESC
                break
            elif key == ord('s'):  # Show steps
                self.show_all_detection_steps(debug_images, cell_info)
            elif ord('1') <= key <= ord('9'):  # Show specific detection
                cell_num = key - ord('0')
                if 1 <= cell_num <= len(cell_info):
                    self.show_single_cell_detail(result_image, cell_info[cell_num-1], cell_num)
        
        cv2.destroyAllWindows()
    
    def show_single_cell_detail(self, image, cell, cell_num):
        """Tek bal gözünün detayını göster"""
        detail_img = image.copy()
        
        # Highlight selected cell
        cv2.drawContours(detail_img, [cell['contour']], -1, (0, 255, 255), 5)
        
        # Zoom to cell area
        x, y, w, h = cell['bounding_box']
        margin = 50
        crop_x1 = max(0, x - margin)
        crop_y1 = max(0, y - margin)
        crop_x2 = min(image.shape[1], x + w + margin)
        crop_y2 = min(image.shape[0], y + h + margin)
        
        cropped = detail_img[crop_y1:crop_y2, crop_x1:crop_x2]
        
        # Resize for better view
        if cropped.shape[1] < 300:
            scale = 300 / cropped.shape[1]
            new_w, new_h = int(cropped.shape[1] * scale), int(cropped.shape[0] * scale)
            cropped = cv2.resize(cropped, (new_w, new_h))
        
        cv2.imshow(f'Bal Gözü {cell_num} Detay - ESC: Kapat', cropped)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def main():
    """Ana test fonksiyonu"""
    print("👁️  GÖRSEL DETECTION TEST")
    print("=" * 30)
    
    tester = VisualDetectionTester()
    
    # Get image list
    image_files = list(tester.image_folder.glob("*.jpg"))
    
    print(f"📸 {len(image_files)} görüntü bulundu")
    
    print("\n🎯 Ne yapmak istiyorsun?")
    print("1. İlk görüntüyü detaylı test et")
    print("2. Belirli bir görüntüyü seç")
    print("3. İnteraktif detection inceleme")
    
    choice = input("\nSeçiminizi yapın (1-3): ")
    
    if choice == '1':
        if image_files:
            tester.test_single_image_detailed(image_files[0])
    
    elif choice == '2':
        print("\nMevcut görüntüler:")
        for i, img in enumerate(image_files[:10], 1):
            print(f"   {i}. {img.name}")
        
        try:
            idx = int(input("Hangi görüntü? (1-10): ")) - 1
            if 0 <= idx < len(image_files):
                tester.test_single_image_detailed(image_files[idx])
        except:
            print("Geçersiz seçim!")
    
    elif choice == '3':
        if image_files:
            tester.interactive_detection_review(image_files[0])
    
    print("\n🎉 Test tamamlandı!")

if __name__ == "__main__":
    main() 