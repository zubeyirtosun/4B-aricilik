#!/usr/bin/env python3
"""
İyileştirilmiş Bal Gözü Detector - Strict Version
FALSE POSITIVE'leri önlemek için sıkılaştırılmış parametreler
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

class ImprovedHoneycombDetector:
    def __init__(self):
        """FALSE POSITIVE'leri önlemek için çok sıkı parametreler"""
        
        # Çok daha sıkı detection parametreleri
        self.detection_methods = {
            'large_cells': {
                'min_contour_area': 800,  # Çok daha yüksek
                'max_contour_area': 5000,
                'adaptive_block_size': 15,
                'adaptive_c': 2.5,  # Daha yüksek
                'circularity_threshold': 0.5,  # Çok daha sıkı
                'blur_kernel': (7, 7)
            },
            'medium_cells': {
                'min_contour_area': 400,  # Çok daha yüksek
                'max_contour_area': 2000,
                'adaptive_block_size': 11,
                'adaptive_c': 3.0,  # Daha yüksek
                'circularity_threshold': 0.6,  # Çok daha sıkı
                'blur_kernel': (5, 5)
            },
            'small_cells': {
                'min_contour_area': 200,  # 30'dan 200'e çıkardık
                'max_contour_area': 800,
                'adaptive_block_size': 7,
                'adaptive_c': 2.5,  # Daha yüksek
                'circularity_threshold': 0.7,  # Çok daha sıkı
                'blur_kernel': (3, 3)
            },
            'dark_cells': {
                'min_contour_area': 300,  # 50'den 300'e çıkardık
                'max_contour_area': 1500,
                'adaptive_block_size': 9,
                'adaptive_c': 2.0,  # Daha yüksek
                'circularity_threshold': 0.55,  # Çok daha sıkı
                'blur_kernel': (5, 5)
            }
        }
    
    def preprocess_image(self, image):
        """Daha temiz image preprocessing - edge detection kaldırıldı"""
        # Orijinal
        original = image.copy()
        
        # Gri seviye
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Noise reduction
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(denoised)
        
        # Multiple blur versions
        blur_light = cv2.GaussianBlur(enhanced, (3, 3), 0)
        blur_medium = cv2.GaussianBlur(enhanced, (5, 5), 0)
        blur_heavy = cv2.GaussianBlur(enhanced, (7, 7), 0)
        
        return {
            'original': original,
            'gray': gray,
            'denoised': denoised,
            'enhanced': enhanced,
            'blur_light': blur_light,
            'blur_medium': blur_medium,
            'blur_heavy': blur_heavy
        }
    
    def detect_with_method(self, processed_image, method_params, method_name):
        """Daha temiz detection - edge enhancement kaldırıldı"""
        
        # Blur version seç
        if 'blur_light' in method_name or 'small' in method_name:
            img = processed_image['blur_light']
        elif 'blur_heavy' in method_name or 'large' in method_name:
            img = processed_image['blur_heavy']
        else:
            img = processed_image['blur_medium']
        
        # Adaptive threshold
        adaptive_thresh = cv2.adaptiveThreshold(
            img,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            method_params['adaptive_block_size'],
            method_params['adaptive_c']
        )
        
        # Daha sıkı morphological operations
        kernel = np.ones((3, 3), np.uint8)
        
        # Küçük gürültüyü temizle
        opened = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_OPEN, kernel, iterations=2)  # iterations artırıldı
        
        # Boşlukları doldur
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=3)  # iterations artırıldı
        
        # EDGE DETECTION KALDIRILDI - noise kaynağıydı
        
        return self.find_contours_advanced(closed, method_params, method_name)
    
    def find_contours_advanced(self, binary_image, params, method_name):
        """ÇOK DAHA SIKICI contour detection ve filtreleme"""
        
        # Contour'ları bul
        contours, hierarchy = cv2.findContours(
            binary_image, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        detected_cells = []
        
        for i, contour in enumerate(contours):
            # Temel filtreler
            area = cv2.contourArea(contour)
            if area < params['min_contour_area'] or area > params['max_contour_area']:
                continue
            
            # Perimeter check
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            
            # SIKICI Circularity check
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity < params['circularity_threshold']:
                continue
            
            # SIKICI Aspect ratio check
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h
            if aspect_ratio > 2.0 or aspect_ratio < 0.5:  # Daha sıkı
                continue
            
            # SIKICI Convexity check
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = area / hull_area
                if solidity < 0.85:  # 0.7'den 0.85'e çıkardık
                    continue
            
            # Approximation for vertex count
            epsilon = 0.02 * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)
            vertex_count = len(approx)
            
            # Daha sıkı vertex count
            if vertex_count < 5 or vertex_count > 8:  # 4-10'dan 5-8'e daraltıldı
                continue
            
            # YENİ: Minimum enclosing circle ile circularity double check
            (circle_x, circle_y), radius = cv2.minEnclosingCircle(contour)
            circle_area = np.pi * (radius ** 2)
            circle_ratio = area / circle_area
            if circle_ratio < 0.6:  # Circle'a en az %60 benzemeli
                continue
            
            # YENİ: Contour complexity check
            # Çok karmaşık şekilleri eleme
            hull_perimeter = cv2.arcLength(hull, True)
            if hull_perimeter > 0:
                perimeter_ratio = perimeter / hull_perimeter
                if perimeter_ratio > 1.3:  # Çok jagged olamaz
                    continue
            
            # Merkez hesapla
            M = cv2.moments(contour)
            if M["m00"] != 0:
                center_x = int(M["m10"] / M["m00"])
                center_y = int(M["m01"] / M["m00"])
            else:
                center_x, center_y = x + w//2, y + h//2
            
            # SIKICI Kalite skoru hesapla
            quality_score = (
                circularity * 0.3 +
                solidity * 0.3 + 
                circle_ratio * 0.2 +  # Circle benzerliği
                min(1.0, area / 1000) * 0.1 +  # Size normalization
                (1.0 - abs(aspect_ratio - 1.0)) * 0.1  # Round preference
            )
            
            # Minimum kalite skoru gereksinimi
            if quality_score < 0.7:  # Çok yüksek threshold
                continue
            
            cell_info = {
                'contour': contour,
                'area': area,
                'circularity': circularity,
                'solidity': solidity,
                'aspect_ratio': aspect_ratio,
                'vertices': vertex_count,
                'center': (center_x, center_y),
                'bounding_box': (x, y, w, h),
                'quality_score': quality_score,
                'circle_ratio': circle_ratio,
                'detection_method': method_name
            }
            
            detected_cells.append(cell_info)
        
        return detected_cells
    
    def merge_detections(self, all_detections):
        """Farklı metodların sonuçlarını birleştir ve duplicate'leri temizle"""
        
        if not all_detections:
            return []
        
        # Tüm detection'ları birleştir
        combined = []
        for method_detections in all_detections:
            combined.extend(method_detections)
        
        # Duplicate removal - merkez noktalarına göre
        filtered = []
        min_distance = 30  # Minimum distance between centers
        
        for detection in combined:
            center = detection['center']
            is_duplicate = False
            
            for existing in filtered:
                existing_center = existing['center']
                distance = np.sqrt(
                    (center[0] - existing_center[0])**2 + 
                    (center[1] - existing_center[1])**2
                )
                
                if distance < min_distance:
                    # Kalite skoru yüksek olanı tut
                    if detection['quality_score'] > existing['quality_score']:
                        filtered.remove(existing)
                        break
                    else:
                        is_duplicate = True
                        break
            
            if not is_duplicate:
                filtered.append(detection)
        
        # Final sorting by quality score
        filtered.sort(key=lambda x: x['quality_score'], reverse=True)
        
        return filtered
    
    def detect_honeycomb_cells(self, image):
        """Ana detection fonksiyonu - tüm metodları birleştir"""
        
        print("🔍 Gelişmiş bal gözü detection başlıyor...")
        
        # Preprocessing
        processed = self.preprocess_image(image)
        
        # Her metod ile detection
        all_detections = []
        
        for method_name, params in self.detection_methods.items():
            print(f"   🔧 {method_name} metodu test ediliyor...")
            
            detections = self.detect_with_method(processed, params, method_name)
            all_detections.append(detections)
            
            print(f"      → {len(detections)} adet tespit")
        
        # Sonuçları birleştir
        final_detections = self.merge_detections(all_detections)
        
        print(f"✅ Toplam tespit: {len(final_detections)} bal gözü")
        
        return final_detections, processed
    
    def visualize_results(self, original_image, detections):
        """Sonuçları görselleştir"""
        result = original_image.copy()
        
        colors = [
            (0, 255, 0),    # Yeşil
            (0, 0, 255),    # Kırmızı
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cyan
            (255, 255, 0),  # Sarı
            (128, 0, 255),  # Mor
            (255, 128, 0),  # Turuncu
            (0, 128, 255),  # Açık Mavi
        ]
        
        for i, detection in enumerate(detections):
            color = colors[i % len(colors)]
            center = detection['center']
            contour = detection['contour']
            
            # Contour çiz
            cv2.drawContours(result, [contour], -1, color, 3)
            
            # Merkez nokta
            cv2.circle(result, center, 8, color, -1)
            cv2.circle(result, center, 8, (255, 255, 255), 2)
            
            # Numara
            cv2.putText(result, str(i+1), 
                       (center[0]-15, center[1]-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(result, str(i+1), 
                       (center[0]-15, center[1]-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
            
            # Method tag
            method = detection['detection_method']
            cv2.putText(result, method[:4], 
                       (center[0]+20, center[1]+5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Title
        title = f"İYİLEŞTİRİLMİŞ DETECTION: {len(detections)} BAL GÖZÜ"
        cv2.putText(result, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        cv2.putText(result, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 1)
        
        # Legend
        legend_x, legend_y = result.shape[1] - 300, 30
        cv2.rectangle(result, (legend_x-10, legend_y-25), 
                     (result.shape[1]-10, legend_y + min(len(detections), 8) * 25 + 20), 
                     (0, 0, 0), -1)
        
        cv2.putText(result, "DETECTION METHODS:", 
                   (legend_x, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        method_counts = {}
        for detection in detections:
            method = detection['detection_method']
            method_counts[method] = method_counts.get(method, 0) + 1
        
        for i, (method, count) in enumerate(method_counts.items()):
            y_pos = legend_y + 25 + i * 20
            color = colors[i % len(colors)]
            cv2.circle(result, (legend_x + 10, y_pos), 6, color, -1)
            cv2.putText(result, f"{method}: {count}", 
                       (legend_x + 25, y_pos + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return result

def test_improved_detector(image_path):
    """İyileştirilmiş detector'ı test et"""
    
    detector = ImprovedHoneycombDetector()
    
    # Görüntüyü yükle
    image = cv2.imread(str(image_path))
    if image is None:
        print("❌ Görüntü yüklenemedi!")
        return
    
    # Resize if needed
    h, w = image.shape[:2]
    if w > 1400:
        scale = 1400 / w
        new_w, new_h = int(w * scale), int(h * scale)
        image = cv2.resize(image, (new_w, new_h))
    
    print(f"\n🎯 İYİLEŞTİRİLMİŞ DETECTOR TEST: {image_path.name}")
    print("=" * 60)
    
    # Detection
    detections, processed = detector.detect_honeycomb_cells(image)
    
    # Sonuçları yazdır
    if detections:
        print(f"\n📊 DETECTION DETAYLARI:")
        print("-" * 40)
        
        for i, detection in enumerate(detections, 1):
            print(f"Bal Gözü {i}:")
            print(f"  Metod: {detection['detection_method']}")
            print(f"  Merkez: {detection['center']}")
            print(f"  Alan: {detection['area']:.1f}")
            print(f"  Kalite Skoru: {detection['quality_score']:.3f}")
            print(f"  Circularity: {detection['circularity']:.3f}")
            print()
        
        # Method distribution
        method_counts = {}
        for detection in detections:
            method = detection['detection_method']
            method_counts[method] = method_counts.get(method, 0) + 1
        
        print("📈 METOD DAĞILIMI:")
        for method, count in method_counts.items():
            print(f"  {method}: {count} tespit")
    
    # Visualize
    result = detector.visualize_results(image, detections)
    
    # Show result
    cv2.imshow(f'İyileştirilmiş Detection - {image_path.name}', result)
    print(f"\n🖼️  Sonuç gösteriliyor...")
    print("   ESC: Kapat")
    print("   S: Sonucu kaydet")
    
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('s'):  # Save
            output_path = f"improved_detection_{image_path.stem}.jpg"
            cv2.imwrite(output_path, result)
            print(f"💾 Sonuç kaydedildi: {output_path}")
    
    cv2.destroyAllWindows()
    
    return detections

def main():
    """Ana test fonksiyonu"""
    print("🚀 İYİLEŞTİRİLMİŞ BAL GÖZÜ DETECTOR")
    print("=" * 40)
    
    image_folder = Path("/home/zub/programFiles/projects/staj2/2025")
    image_files = list(image_folder.glob("*.jpg"))
    
    if not image_files:
        print("❌ Görüntü bulunamadı!")
        return
    
    print(f"📸 {len(image_files)} görüntü bulundu")
    
    print("\n🎯 Hangi görüntüyü test etmek istiyorsun?")
    for i, img in enumerate(image_files[:10], 1):
        print(f"   {i}. {img.name}")
    
    try:
        choice = int(input("\nSeçim (1-10): ")) - 1
        if 0 <= choice < len(image_files):
            detections = test_improved_detector(image_files[choice])
            
            if detections:
                print(f"\n🎉 BAŞARILI! {len(detections)} bal gözü tespit edildi!")
                print("🔧 Bu sonuç daha iyi mi? YOLOv8'e geçelim mi?")
            else:
                print("\n😞 Hiç tespit edilmedi. YOLOv8'e geçmek gerekiyor.")
        else:
            print("Geçersiz seçim!")
    except:
        print("Geçersiz input!")

if __name__ == "__main__":
    main() 