import cv2
import numpy as np
import matplotlib.pyplot as plt
from imutils import contours
import argparse

class HoneycombDetector:
    def __init__(self):
        # Parametreler - bunları fine-tune edeceksin
        self.blur_kernel = (5, 5)
        self.adaptive_block_size = 11
        self.adaptive_c = 2
        self.min_contour_area = 100
        self.max_contour_area = 2000
        self.circularity_threshold = 0.5
        
    def preprocess_image(self, image):
        """
        Görüntüyü processing için hazırla
        """
        # Gri seviyeye çevir
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Gürültüyü azalt
        blurred = cv2.GaussianBlur(gray, self.blur_kernel, 0)
        
        # Histogram equalization (ışık dengeleme)
        equalized = cv2.equalizeHist(blurred)
        
        return gray, blurred, equalized
    
    def detect_cells_adaptive_threshold(self, processed_image):
        """
        Adaptive thresholding ile bal gözlerini tespit et
        """
        # Adaptive threshold uygula
        adaptive_thresh = cv2.adaptiveThreshold(
            processed_image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            self.adaptive_block_size,
            self.adaptive_c
        )
        
        # Morphological operations ile noise temizle
        kernel = np.ones((3, 3), np.uint8)
        
        # Opening: küçük noktaları temizle
        opened = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_OPEN, kernel)
        
        # Closing: gözlerdeki boşlukları doldur
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        
        return adaptive_thresh, opened, closed
    
    def find_contours_and_filter(self, binary_image):
        """
        Contour'ları bul ve filtrele
        """
        # Contour'ları bul
        contours_found, _ = cv2.findContours(
            binary_image, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        filtered_contours = []
        cell_info = []
        
        for contour in contours_found:
            # Alan kontrolü
            area = cv2.contourArea(contour)
            if area < self.min_contour_area or area > self.max_contour_area:
                continue
            
            # Şekil analizi
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
                
            # Circularity hesapla (4π*area/perimeter²)
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            # Hexagonal şekil için approx polygon
            epsilon = 0.02 * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Filtrele: 4-8 köşeli ve yeterli circular olan şekilleri al
            if (len(approx) >= 4 and len(approx) <= 8 and 
                circularity > self.circularity_threshold):
                
                filtered_contours.append(contour)
                
                # Bounding box ve merkez hesapla
                x, y, w, h = cv2.boundingRect(contour)
                center_x, center_y = x + w//2, y + h//2
                
                cell_info.append({
                    'contour': contour,
                    'area': area,
                    'circularity': circularity,
                    'vertices': len(approx),
                    'center': (center_x, center_y),
                    'bounding_box': (x, y, w, h)
                })
        
        return filtered_contours, cell_info
    
    def detect_with_hough_circles(self, processed_image):
        """
        Alternatif metod: Hough Circle Transform
        """
        circles = cv2.HoughCircles(
            processed_image,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=30,
            param1=50,
            param2=30,
            minRadius=10,
            maxRadius=50
        )
        
        circle_info = []
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            for (x, y, r) in circles:
                circle_info.append({
                    'center': (x, y),
                    'radius': r,
                    'area': np.pi * r * r
                })
        
        return circle_info
    
    def visualize_results(self, original_image, cell_info, circles=None):
        """
        Sonuçları görselleştir
        """
        result_image = original_image.copy()
        
        # Contour tabanlı tespitleri çiz
        for i, cell in enumerate(cell_info):
            # Contour çiz
            cv2.drawContours(result_image, [cell['contour']], -1, (0, 255, 0), 2)
            
            # Merkez noktası
            cv2.circle(result_image, cell['center'], 3, (255, 0, 0), -1)
            
            # Numara yaz
            cv2.putText(result_image, str(i+1), 
                       (cell['center'][0]-10, cell['center'][1]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # Bounding box
            x, y, w, h = cell['bounding_box']
            cv2.rectangle(result_image, (x, y), (x+w, y+h), (255, 0, 255), 1)
        
        # Hough circles çiz (eğer var ise)
        if circles:
            for circle in circles:
                cv2.circle(result_image, circle['center'], circle['radius'], (0, 0, 255), 2)
                cv2.circle(result_image, circle['center'], 2, (0, 0, 255), 3)
        
        return result_image
    
    def detect_honeycomb_cells(self, image_path_or_array):
        """
        Ana detection fonksiyonu
        """
        # Görüntüyü yükle
        if isinstance(image_path_or_array, str):
            image = cv2.imread(image_path_or_array)
        else:
            image = image_path_or_array
            
        if image is None:
            print("Görüntü yüklenemedi!")
            return None, None
        
        # Preprocessing
        gray, blurred, equalized = self.preprocess_image(image)
        
        # Adaptive thresholding ile detection
        adaptive_thresh, opened, closed = self.detect_cells_adaptive_threshold(equalized)
        
        # Contour detection ve filtreleme
        filtered_contours, cell_info = self.find_contours_and_filter(closed)
        
        # Hough circles (alternatif metod)
        circles = self.detect_with_hough_circles(equalized)
        
        # Görselleştirme
        result_image = self.visualize_results(image, cell_info, circles)
        
        # Sonuçları yazdır
        print(f"Tespit edilen bal gözü sayısı: {len(cell_info)}")
        print(f"Hough circles ile tespit: {len(circles) if circles else 0}")
        
        for i, cell in enumerate(cell_info):
            print(f"Gözü {i+1}: Alan={cell['area']:.1f}, "
                  f"Circularity={cell['circularity']:.2f}, "
                  f"Köşe sayısı={cell['vertices']}")
        
        # Debug images döndür
        debug_images = {
            'original': image,
            'gray': gray,
            'blurred': blurred,
            'equalized': equalized,
            'adaptive_thresh': adaptive_thresh,
            'opened': opened,
            'closed': closed,
            'result': result_image
        }
        
        return cell_info, debug_images

def main():
    parser = argparse.ArgumentParser(description='Honeycomb Cell Detection')
    parser.add_argument('--image', required=True, help='Path to input image')
    parser.add_argument('--show_steps', action='store_true', help='Show processing steps')
    args = parser.parse_args()
    
    # Detector oluştur
    detector = HoneycombDetector()
    
    # Detection yap
    cell_info, debug_images = detector.detect_honeycomb_cells(args.image)
    
    if cell_info is None:
        return
    
    # Sonuçları göster
    if args.show_steps:
        # Tüm adımları göster
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        step_names = ['original', 'gray', 'blurred', 'equalized', 
                     'adaptive_thresh', 'opened', 'closed', 'result']
        
        for i, (name, img) in enumerate(zip(step_names, debug_images.values())):
            if len(img.shape) == 3:
                axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:
                axes[i].imshow(img, cmap='gray')
            axes[i].set_title(name)
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
    else:
        # Sadece sonucu göster
        cv2.imshow('Honeycomb Detection Result', debug_images['result'])
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# Real-time kamera kullanımı için
def real_time_detection():
    detector = HoneycombDetector()
    cap = cv2.VideoCapture(0)  # 0 = default camera
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detection yap
        cell_info, debug_images = detector.detect_honeycomb_cells(frame)
        
        # Sonucu göster
        cv2.imshow('Real-time Honeycomb Detection', debug_images['result'])
        
        # ESC tuşu ile çık
        if cv2.waitKey(1) & 0xFF == 27:
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Komut satırından çalıştır: python opencv_honeycomb_detector.py --image path/to/image.jpg --show_steps
    main()
    
    # Veya real-time için:
    # real_time_detection() 