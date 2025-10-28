#!/usr/bin/env python3
"""
Raspberry Pi Projesi - PC'de Development Başlangıcı
Bu script ile hemen geliştirmeye başlayabilirsin!
"""

import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt

def setup_development_environment():
    """Development environment'ı hazırla"""
    print("🚀 Raspberry Pi Honeycomb Detection Projesi")
    print("💻 PC'de Development Başlıyor...\n")
    
    # Klasör yapısını oluştur
    folders = [
        "test_images",
        "results", 
        "models",
        "datasets",
        "experiments"
    ]
    
    for folder in folders:
        Path(folder).mkdir(exist_ok=True)
        print(f"✅ {folder}/ klasörü hazır")
    
    print("\n📁 Proje klasör yapısı oluşturuldu!")
    return folders

def test_opencv_installation():
    """OpenCV kurulumunu test et"""
    print("\n🔍 OpenCV Installation Test:")
    
    try:
        print(f"✅ OpenCV Version: {cv2.__version__}")
        
        # Basit test
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        test_image[:] = (0, 255, 0)  # Yeşil
        
        gray = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
        print("✅ Color conversion: OK")
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        print("✅ Gaussian blur: OK")
        
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        print("✅ Adaptive threshold: OK")
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        print("✅ Contour detection: OK")
        
        print("🎉 OpenCV tamamen çalışıyor!")
        return True
        
    except Exception as e:
        print(f"❌ OpenCV Error: {e}")
        print("📦 Kurulum komutu: pip install opencv-python")
        return False

def test_with_sample_image():
    """Sample image ile quick test"""
    print("\n🖼️  Sample Image Test:")
    
    # Sample honeycomb pattern oluştur
    sample_image = create_sample_honeycomb()
    
    # Test klasörüne kaydet
    cv2.imwrite("test_images/sample_honeycomb.jpg", sample_image)
    print("✅ Sample honeycomb image oluşturuldu: test_images/sample_honeycomb.jpg")
    
    # Quick detection test
    from opencv_honeycomb_detector import HoneycombDetector
    detector = HoneycombDetector()
    
    try:
        cell_info, debug_images = detector.detect_honeycomb_cells(sample_image)
        print(f"🎯 Detection Test: {len(cell_info)} bal gözü tespit edildi")
        
        # Result'ı kaydet
        cv2.imwrite("results/sample_detection_result.jpg", debug_images['result'])
        print("✅ Test sonucu kaydedildi: results/sample_detection_result.jpg")
        
        return True
    except Exception as e:
        print(f"❌ Detection Error: {e}")
        return False

def create_sample_honeycomb():
    """Test için basit honeycomb pattern oluştur"""
    # 400x400 siyah image
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    
    # Hexagonal pattern simülasyonu (basit circles ile)
    centers = [
        (100, 100), (200, 100), (300, 100),
        (150, 180), (250, 180),
        (100, 260), (200, 260), (300, 260)
    ]
    
    for center in centers:
        # Outer circle (bal gözü kenarı)
        cv2.circle(img, center, 30, (150, 100, 50), 2)
        # Inner area (bal/petek)
        cv2.circle(img, center, 25, (200, 150, 100), -1)
        # Highlight
        cv2.circle(img, center, 15, (255, 200, 150), -1)
    
    return img

def check_webcam():
    """Webcam'i test et"""
    print("\n📹 Webcam Test:")
    
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Webcam açılamadı")
            return False
        
        ret, frame = cap.read()
        if ret:
            h, w = frame.shape[:2]
            print(f"✅ Webcam çalışıyor: {w}x{h}")
            
            # Test frame'i kaydet
            cv2.imwrite("test_images/webcam_test.jpg", frame)
            print("✅ Test frame kaydedildi: test_images/webcam_test.jpg")
            
            cap.release()
            return True
        else:
            print("❌ Frame okunamadı")
            cap.release()
            return False
            
    except Exception as e:
        print(f"❌ Webcam Error: {e}")
        return False

def show_next_steps():
    """Sonraki adımları göster"""
    print("\n" + "="*50)
    print("🎯 SONRAKİ ADIMLAR:")
    print("="*50)
    
    steps = [
        "1. 📸 Bal gözü görüntülerini test_images/ klasörüne koy",
        "2. 🔧 OpenCV algoritmasını test et:",
        "   python opencv_honeycomb_detector.py --image test_images/your_image.jpg --show_steps",
        "3. 📹 Webcam ile real-time test:",
        "   python -c \"from opencv_honeycomb_detector import real_time_detection; real_time_detection()\"",
        "4. ⚙️  Parametreleri optimize et (min_contour_area, adaptive_block_size, vb.)",
        "5. 📊 Farklı görüntülerle accuracy test et",
        "6. 🤖 YOLOv8 dataset hazırlamaya başla",
        "7. 🛒 Algoritma stable olunca Raspberry Pi satın al"
    ]
    
    for step in steps:
        print(step)
    
    print("\n💡 İPUCU: Önce OpenCV yaklaşımını test et, çalışırsa YOLOv8'e geç!")
    print("🚀 Başarılar! Sorularını sormaktan çekinme.")

def main():
    """Ana setup fonksiyonu"""
    print("🎬 Honeycomb Detection Project Setup başlıyor...\n")
    
    # 1. Environment setup
    setup_development_environment()
    
    # 2. OpenCV test
    opencv_ok = test_opencv_installation()
    
    # 3. Sample test
    if opencv_ok:
        test_with_sample_image()
    
    # 4. Webcam test
    check_webcam()
    
    # 5. Next steps
    show_next_steps()

if __name__ == "__main__":
    main() 