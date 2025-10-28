#!/usr/bin/env python3
"""
OpenCV Parameter Optimizer
Farklı parametrelerle OpenCV'yi optimize etme
"""

import cv2
import numpy as np
from pathlib import Path
import itertools
from opencv_honeycomb_detector import HoneycombDetector

class ParameterOptimizer:
    def __init__(self, image_folder="/home/zub/programFiles/projects/staj2/2025"):
        self.image_folder = Path(image_folder)
        
        # Optimize edilecek parametre combinasyonları
        self.parameter_sets = {
            'aggressive': {
                'min_contour_area': 20,
                'max_contour_area': 3000,
                'adaptive_block_size': 7,
                'adaptive_c': 0.5,
                'circularity_threshold': 0.2,
                'blur_kernel': (3, 3)
            },
            'sensitive': {
                'min_contour_area': 50,
                'max_contour_area': 2000,
                'adaptive_block_size': 9,
                'adaptive_c': 1,
                'circularity_threshold': 0.3,
                'blur_kernel': (5, 5)
            },
            'balanced': {
                'min_contour_area': 100,
                'max_contour_area': 1500,
                'adaptive_block_size': 11,
                'adaptive_c': 2,
                'circularity_threshold': 0.4,
                'blur_kernel': (5, 5)
            },
            'strict': {
                'min_contour_area': 200,
                'max_contour_area': 1000,
                'adaptive_block_size': 13,
                'adaptive_c': 3,
                'circularity_threshold': 0.6,
                'blur_kernel': (7, 7)
            },
            'experimental_1': {
                'min_contour_area': 30,
                'max_contour_area': 800,
                'adaptive_block_size': 15,
                'adaptive_c': 1.5,
                'circularity_threshold': 0.25,
                'blur_kernel': (3, 3)
            },
            'experimental_2': {
                'min_contour_area': 80,
                'max_contour_area': 2500,
                'adaptive_block_size': 5,
                'adaptive_c': 0.8,
                'circularity_threshold': 0.35,
                'blur_kernel': (7, 7)
            }
        }
    
    def create_optimized_detector(self, params):
        """Verilen parametrelerle detector oluştur"""
        detector = HoneycombDetector()
        
        # Parametreleri uygula
        detector.min_contour_area = params['min_contour_area']
        detector.max_contour_area = params['max_contour_area']
        detector.adaptive_block_size = params['adaptive_block_size']
        detector.adaptive_c = params['adaptive_c']
        detector.circularity_threshold = params['circularity_threshold']
        detector.blur_kernel = params['blur_kernel']
        
        return detector
    
    def test_all_parameters(self, test_image_path):
        """Tüm parametre setlerini test et"""
        print(f"🔬 PARAMETER OPTİMİZASYONU: {test_image_path.name}")
        print("=" * 60)
        
        image = cv2.imread(str(test_image_path))
        if image is None:
            print("❌ Görüntü yüklenemedi!")
            return
        
        # Resize if needed
        h, w = image.shape[:2]
        if w > 1400:
            scale = 1400 / w
            new_w, new_h = int(w * scale), int(h * scale)
            image = cv2.resize(image, (new_w, new_h))
        
        results = []
        
        for set_name, params in self.parameter_sets.items():
            print(f"\n🔧 Test ediliyor: {set_name}")
            print(f"   Parametreler: {params}")
            
            try:
                detector = self.create_optimized_detector(params)
                cell_info, debug_images = detector.detect_honeycomb_cells(image)
                
                detection_count = len(cell_info)
                print(f"   ✅ Tespit: {detection_count} bal gözü")
                
                # Sonuçları kaydet
                result_image = self.visualize_detections(image.copy(), cell_info, set_name)
                output_path = f"optimization_{set_name}_{test_image_path.stem}.jpg"
                cv2.imwrite(output_path, result_image)
                
                results.append({
                    'name': set_name,
                    'params': params,
                    'detection_count': detection_count,
                    'output_file': output_path
                })
                
            except Exception as e:
                print(f"   ❌ Hata: {e}")
                results.append({
                    'name': set_name,
                    'params': params,
                    'detection_count': 0,
                    'error': str(e)
                })
        
        # Sonuçları sırala (en çok tespit eden)
        results.sort(key=lambda x: x['detection_count'], reverse=True)
        
        print("\n" + "=" * 60)
        print("📊 OPTİMİZASYON SONUÇLARI:")
        print("=" * 60)
        
        for i, result in enumerate(results, 1):
            if 'error' not in result:
                print(f"{i}. {result['name']}: {result['detection_count']} tespit")
                print(f"   📁 Sonuç: {result['output_file']}")
            else:
                print(f"{i}. {result['name']}: HATA - {result['error']}")
        
        # En iyi sonucu göster
        if results and results[0]['detection_count'] > 0:
            best = results[0]
            print(f"\n🏆 EN İYİ SONUÇ: {best['name']}")
            print(f"   Tespit sayısı: {best['detection_count']}")
            print(f"   Parametreler: {best['params']}")
            
            # En iyi sonucu görüntüle
            user_input = input(f"\n🖼️  En iyi sonucu görmek ister misin? (y/n): ")
            if user_input.lower() in ['y', 'yes', 'evet']:
                result_img = cv2.imread(best['output_file'])
                if result_img is not None:
                    cv2.imshow(f"En İyi Sonuç: {best['name']}", result_img)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
        
        return results
    
    def visualize_detections(self, image, cell_info, method_name):
        """Detection sonuçlarını görselleştir"""
        colors = [(0, 255, 0), (0, 0, 255), (255, 0, 255), (0, 255, 255), (255, 255, 0)]
        
        for i, cell in enumerate(cell_info):
            color = colors[i % len(colors)]
            center = cell['center']
            
            # Tespit edilen alanı çiz
            cv2.drawContours(image, [cell['contour']], -1, color, 3)
            cv2.circle(image, center, 8, color, -1)
            cv2.putText(image, str(i+1), (center[0]-10, center[1]-15),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Title ekle
        title = f"{method_name.upper()}: {len(cell_info)} TESPIT"
        cv2.putText(image, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        cv2.putText(image, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 1)
        
        return image
    
    def interactive_parameter_tuning(self, test_image_path):
        """İnteraktif parametre ayarlama"""
        print(f"🎛️  İNTERAKTİF PARAMETRE AYARLAMA: {test_image_path.name}")
        print("=" * 50)
        
        image = cv2.imread(str(test_image_path))
        if image is None:
            return
        
        # Resize if needed
        h, w = image.shape[:2]
        if w > 1000:
            scale = 1000 / w
            new_w, new_h = int(w * scale), int(h * scale)
            image = cv2.resize(image, (new_w, new_h))
        
        # Başlangıç parametreleri
        params = {
            'min_contour_area': 50,
            'max_contour_area': 1500,
            'adaptive_block_size': 11,
            'adaptive_c': 2,
            'circularity_threshold': 0.3
        }
        
        def update_detection():
            detector = HoneycombDetector()
            detector.min_contour_area = params['min_contour_area']
            detector.max_contour_area = params['max_contour_area']
            detector.adaptive_block_size = params['adaptive_block_size']
            detector.adaptive_c = params['adaptive_c']
            detector.circularity_threshold = params['circularity_threshold']
            
            try:
                cell_info, _ = detector.detect_honeycomb_cells(image.copy())
                result = self.visualize_detections(image.copy(), cell_info, "CURRENT")
                cv2.imshow('Parameter Tuning', result)
                return len(cell_info)
            except:
                return 0
        
        # İlk detection
        detection_count = update_detection()
        
        print(f"Başlangıç tespit: {detection_count}")
        print("\nKontroller:")
        print("Q/A: min_contour_area (±10)")
        print("W/S: max_contour_area (±50)")
        print("E/D: adaptive_block_size (±2)")
        print("R/F: adaptive_c (±0.5)")
        print("T/G: circularity_threshold (±0.05)")
        print("SPACE: Mevcut parametreleri yazdır")
        print("ESC: Çıkış")
        
        while True:
            key = cv2.waitKey(0) & 0xFF
            
            if key == 27:  # ESC
                break
            elif key == ord('q'):
                params['min_contour_area'] = max(10, params['min_contour_area'] - 10)
            elif key == ord('a'):
                params['min_contour_area'] += 10
            elif key == ord('w'):
                params['max_contour_area'] = max(100, params['max_contour_area'] - 50)
            elif key == ord('s'):
                params['max_contour_area'] += 50
            elif key == ord('e'):
                params['adaptive_block_size'] = max(3, params['adaptive_block_size'] - 2)
                if params['adaptive_block_size'] % 2 == 0:  # Odd number needed
                    params['adaptive_block_size'] += 1
            elif key == ord('d'):
                params['adaptive_block_size'] += 2
            elif key == ord('r'):
                params['adaptive_c'] = max(0.1, params['adaptive_c'] - 0.5)
            elif key == ord('f'):
                params['adaptive_c'] += 0.5
            elif key == ord('t'):
                params['circularity_threshold'] = max(0.1, params['circularity_threshold'] - 0.05)
            elif key == ord('g'):
                params['circularity_threshold'] = min(1.0, params['circularity_threshold'] + 0.05)
            elif key == ord(' '):  # SPACE
                print(f"\nMevcut parametreler:")
                for k, v in params.items():
                    print(f"  {k}: {v}")
                print(f"Tespit sayısı: {detection_count}")
                continue
            else:
                continue
            
            # Update detection
            detection_count = update_detection()
            print(f"Tespit: {detection_count}, Params: {params}")
        
        cv2.destroyAllWindows()
        
        print(f"\n🎯 FINAL PARAMETRELER:")
        for k, v in params.items():
            print(f"  {k}: {v}")
        print(f"Final tespit sayısı: {detection_count}")
        
        return params

def main():
    """Ana fonksiyon"""
    print("🔧 OPENCV PARAMETER OPTİMİZER")
    print("=" * 40)
    
    optimizer = ParameterOptimizer()
    
    # Test image seç
    image_files = list(optimizer.image_folder.glob("*.jpg"))
    
    if not image_files:
        print("❌ Görüntü bulunamadı!")
        return
    
    print(f"📸 {len(image_files)} görüntü bulundu")
    
    print("\n🎯 Ne yapmak istiyorsun?")
    print("1. İlk görüntü ile otomatik optimizasyon")
    print("2. Belirli görüntü ile otomatik optimizasyon")
    print("3. İnteraktif parametre ayarlama")
    
    choice = input("\nSeçiminizi yapın (1-3): ")
    
    if choice == '1':
        results = optimizer.test_all_parameters(image_files[0])
    
    elif choice == '2':
        print("\nMevcut görüntüler:")
        for i, img in enumerate(image_files[:10], 1):
            print(f"   {i}. {img.name}")
        
        try:
            idx = int(input("Hangi görüntü? (1-10): ")) - 1
            if 0 <= idx < len(image_files):
                results = optimizer.test_all_parameters(image_files[idx])
        except:
            print("Geçersiz seçim!")
    
    elif choice == '3':
        print("\nMevcut görüntüler:")
        for i, img in enumerate(image_files[:5], 1):
            print(f"   {i}. {img.name}")
        
        try:
            idx = int(input("Hangi görüntü? (1-5): ")) - 1
            if 0 <= idx < len(image_files):
                final_params = optimizer.interactive_parameter_tuning(image_files[idx])
        except:
            print("Geçersiz seçim!")
    
    print("\n🎉 Optimizasyon tamamlandı!")

if __name__ == "__main__":
    main() 