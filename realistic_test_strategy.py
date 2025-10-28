#!/usr/bin/env python3
"""
Gerçekçi Bal Gözü Test Stratejisi
Arıların kapattığı gözleri hesaba katarak daha doğru değerlendirme
"""

import cv2
import numpy as np
from pathlib import Path
import json
from datetime import datetime

class RealisticHoneycombTester:
    def __init__(self, image_folder="/home/zub/programFiles/projects/staj2/2025"):
        self.image_folder = Path(image_folder)
        self.test_results = []
        
    def count_visible_cells_interactive(self, image_path):
        """Görüntüdeki görünür bal gözlerini interaktif sayma"""
        print(f"\n👁️  Manuel sayım: {image_path.name}")
        
        img = cv2.imread(str(image_path))
        if img is None:
            return 0
        
        # Resize for screen
        h, w = img.shape[:2]
        if w > 1200:
            scale = 1200 / w
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h))
        
        # Clone for marking
        marked_img = img.copy()
        
        # Variables for counting
        visible_cells = []
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal visible_cells, marked_img
            
            if event == cv2.EVENT_LBUTTONDOWN:
                # Add a cell
                visible_cells.append((x, y))
                cv2.circle(marked_img, (x, y), 10, (0, 255, 0), 2)
                cv2.putText(marked_img, str(len(visible_cells)), 
                           (x+15, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
            elif event == cv2.EVENT_RBUTTONDOWN and visible_cells:
                # Remove last cell
                last_pos = visible_cells.pop()
                marked_img = img.copy()
                
                # Redraw all remaining circles
                for i, pos in enumerate(visible_cells, 1):
                    cv2.circle(marked_img, pos, 10, (0, 255, 0), 2)
                    cv2.putText(marked_img, str(i), 
                               (pos[0]+15, pos[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Set up window and callback
        window_name = f'Manuel Sayım: {image_path.name} - LEFT: Ekle, RIGHT: Sil, ESC: Bitir'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, mouse_callback)
        
        print("   🖱️  Sol tık: Bal gözü işaretle")
        print("   🖱️  Sağ tık: Son işaretlemeyi sil")
        print("   ⌨️  ESC: Bitir")
        
        while True:
            # Add instructions
            display_img = marked_img.copy()
            cv2.putText(display_img, f"Visible Cells: {len(visible_cells)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            cv2.putText(display_img, "LEFT: Add, RIGHT: Remove, ESC: Finish", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow(window_name, display_img)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
        
        cv2.destroyAllWindows()
        
        print(f"   ✅ Manuel sayım: {len(visible_cells)} görünür bal gözü")
        return len(visible_cells)
    
    def compare_manual_vs_opencv(self, max_images=10):
        """Manuel sayım vs OpenCV karşılaştırması"""
        from opencv_honeycomb_detector import HoneycombDetector
        
        print("🔬 MANUEL SAYIM vs OPENCV KARŞILAŞTIRMASI")
        print("=" * 50)
        
        detector = HoneycombDetector()
        image_files = list(self.image_folder.glob("*.jpg"))[:max_images]
        
        results = []
        
        for i, img_path in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}] Test ediliyor: {img_path.name}")
            
            # OpenCV detection
            try:
                cell_info, debug_images = detector.detect_honeycomb_cells(str(img_path))
                opencv_count = len(cell_info)
                print(f"   🤖 OpenCV tespit: {opencv_count}")
            except:
                opencv_count = 0
                print("   ❌ OpenCV hatası")
            
            # Manuel counting
            manual_count = self.count_visible_cells_interactive(img_path)
            
            # Calculate accuracy
            if manual_count > 0:
                accuracy = (opencv_count / manual_count) * 100
                accuracy = min(accuracy, 100)  # Cap at 100%
            else:
                accuracy = 0 if opencv_count > 0 else 100
            
            result = {
                'image_name': img_path.name,
                'manual_count': manual_count,
                'opencv_count': opencv_count,
                'accuracy': accuracy,
                'timestamp': datetime.now().isoformat()
            }
            
            results.append(result)
            
            print(f"   📊 Doğruluk: {accuracy:.1f}%")
            
            # Ask to continue
            if i < len(image_files):
                cont = input(f"\n➡️  Devam et? (y/n): ")
                if cont.lower() not in ['y', 'yes', 'evet']:
                    break
        
        # Save results
        self.save_comparison_results(results)
        
        # Show summary
        self.show_comparison_summary(results)
        
        return results
    
    def save_comparison_results(self, results):
        """Karşılaştırma sonuçlarını kaydet"""
        results_data = {
            'timestamp': datetime.now().isoformat(),
            'test_type': 'manual_vs_opencv',
            'total_images': len(results),
            'results': results
        }
        
        results_file = Path(f"manual_vs_opencv_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        print(f"\n💾 Sonuçlar kaydedildi: {results_file}")
    
    def show_comparison_summary(self, results):
        """Karşılaştırma özetini göster"""
        if not results:
            return
        
        print("\n📊 KARŞILAŞTIRMA ÖZETİ:")
        print("=" * 40)
        
        total_manual = sum(r['manual_count'] for r in results)
        total_opencv = sum(r['opencv_count'] for r in results)
        avg_accuracy = np.mean([r['accuracy'] for r in results])
        
        print(f"Test edilen görüntü: {len(results)}")
        print(f"Toplam manuel sayım: {total_manual}")
        print(f"Toplam OpenCV tespit: {total_opencv}")
        print(f"Genel doğruluk: {avg_accuracy:.1f}%")
        
        # En iyi ve en kötü
        best = max(results, key=lambda x: x['accuracy'])
        worst = min(results, key=lambda x: x['accuracy'])
        
        print(f"\n🏆 En iyi: {best['image_name']} ({best['accuracy']:.1f}%)")
        print(f"🔍 En kötü: {worst['image_name']} ({worst['accuracy']:.1f}%)")
        
        # Doğruluk dağılımı
        excellent = sum(1 for r in results if r['accuracy'] >= 80)
        good = sum(1 for r in results if 60 <= r['accuracy'] < 80)
        fair = sum(1 for r in results if 40 <= r['accuracy'] < 60)
        poor = sum(1 for r in results if r['accuracy'] < 40)
        
        print(f"\n📈 PERFORMANS DAĞILIMI:")
        print(f"   Mükemmel (≥80%): {excellent}")
        print(f"   İyi (60-79%): {good}")
        print(f"   Orta (40-59%): {fair}")
        print(f"   Kötü (<40%): {poor}")
        
        # Karar önerisi
        if avg_accuracy >= 70:
            print("\n✅ ÖNERİ: OpenCV yeterli! Parameter optimizasyonu ile iyileştir.")
        elif avg_accuracy >= 50:
            print("\n⚠️  ÖNERİ: OpenCV orta seviye. Daha fazla test gerekebilir.")
        else:
            print("\n❌ ÖNERİ: YOLOv8'e geç, OpenCV yetersiz.")
    
    def quick_5_image_test(self):
        """Hızlı 5 görüntü testi"""
        print("🚀 HIZLI 5 GÖRÜNTÜ TESTİ")
        print("=" * 30)
        
        # En iyi görünümlü 5 görüntüyü seç (file size'a göre)
        image_files = list(self.image_folder.glob("*.jpg"))
        
        # File size'a göre sırala (büyük dosyalar genelde daha kaliteli)
        image_files.sort(key=lambda x: x.stat().st_size, reverse=True)
        
        selected_images = image_files[:5]
        print(f"📸 Seçilen 5 görüntü (en büyük dosyalar):")
        for img in selected_images:
            size_mb = img.stat().st_size / (1024*1024)
            print(f"   - {img.name} ({size_mb:.1f}MB)")
        
        return self.compare_manual_vs_opencv(max_images=5)

def main():
    """Ana test fonksiyonu"""
    print("🎯 GERÇEKÇİ BAL GÖZÜ TEST STRATEJİSİ")
    print("=" * 40)
    
    tester = RealisticHoneycombTester()
    
    print("\n🎯 Ne yapmak istiyorsun?")
    print("1. Hızlı 5 görüntü testi (önerilen)")
    print("2. 10 görüntü detaylı test")
    print("3. Tek görüntü test")
    
    choice = input("\nSeçiminizi yapın (1-3): ")
    
    if choice == '1':
        results = tester.quick_5_image_test()
    
    elif choice == '2':
        results = tester.compare_manual_vs_opencv(max_images=10)
    
    elif choice == '3':
        image_files = list(tester.image_folder.glob("*.jpg"))
        print("Mevcut görüntüler:")
        for i, img in enumerate(image_files[:10], 1):
            print(f"   {i}. {img.name}")
        
        try:
            idx = int(input("Hangi görüntüyü test etmek istiyorsun? (1-10): ")) - 1
            if 0 <= idx < len(image_files):
                results = tester.compare_manual_vs_opencv_single(image_files[idx])
        except:
            print("Geçersiz seçim!")
    
    print("\n🎉 Test tamamlandı!")

if __name__ == "__main__":
    main() 