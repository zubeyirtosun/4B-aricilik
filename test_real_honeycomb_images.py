#!/usr/bin/env python3
"""
Gerçek Bal Gözü Fotoğrafları için OpenCV Test Scripti
172 adet gerçek fotoğraf ile toplu test ve analiz
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
from datetime import datetime
import pandas as pd
from opencv_honeycomb_detector import HoneycombDetector

class RealHoneycombTester:
    def __init__(self, image_folder="/home/zub/programFiles/projects/staj2/2025"):
        self.image_folder = Path(image_folder)
        self.results_folder = Path("test_results")
        self.results_folder.mkdir(exist_ok=True)
        
        # Sonuç klasörleri
        self.processed_images = self.results_folder / "processed_images"
        self.failed_images = self.results_folder / "failed_images"
        self.statistics = self.results_folder / "statistics"
        
        for folder in [self.processed_images, self.failed_images, self.statistics]:
            folder.mkdir(exist_ok=True)
        
        # Detector'ı farklı parameterlerle test etmek için
        self.detector_configs = {
            'default': HoneycombDetector(),
            'sensitive': self._create_sensitive_detector(),
            'strict': self._create_strict_detector(),
            'large_cells': self._create_large_cell_detector(),
            'small_cells': self._create_small_cell_detector()
        }
        
        self.test_results = []
    
    def _create_sensitive_detector(self):
        """Daha hassas (düşük threshold) detector"""
        detector = HoneycombDetector()
        detector.min_contour_area = 50  # Daha küçük alanları kabul et
        detector.circularity_threshold = 0.3  # Daha az circular şekilleri kabul et
        detector.adaptive_c = 1  # Daha hassas threshold
        return detector
    
    def _create_strict_detector(self):
        """Daha katı (yüksek threshold) detector"""
        detector = HoneycombDetector()
        detector.min_contour_area = 200  # Daha büyük alanlar gerekli
        detector.circularity_threshold = 0.7  # Daha circular şekiller gerekli
        detector.adaptive_c = 4  # Daha az hassas threshold
        return detector
    
    def _create_large_cell_detector(self):
        """Büyük bal gözleri için optimize"""
        detector = HoneycombDetector()
        detector.min_contour_area = 300
        detector.max_contour_area = 5000
        detector.adaptive_block_size = 15
        return detector
    
    def _create_small_cell_detector(self):
        """Küçük bal gözleri için optimize"""
        detector = HoneycombDetector()
        detector.min_contour_area = 30
        detector.max_contour_area = 800
        detector.adaptive_block_size = 7
        return detector
    
    def get_image_list(self):
        """Tüm JPG görüntülerini listele"""
        jpg_files = list(self.image_folder.glob("*.jpg")) + list(self.image_folder.glob("*.JPG"))
        print(f"📸 Toplam {len(jpg_files)} adet görüntü bulundu")
        return jpg_files
    
    def test_single_image(self, image_path, detector_name='default', show_result=True):
        """Tek görüntüyü test et"""
        print(f"\n🔍 Test ediliyor: {image_path.name}")
        
        detector = self.detector_configs[detector_name]
        
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"❌ Görüntü yüklenemedi: {image_path}")
                return None
            
            # Büyük görüntüleri resize et (hızlı işlem için)
            h, w = image.shape[:2]
            if w > 1600:
                scale = 1600 / w
                new_w, new_h = int(w * scale), int(h * scale)
                image = cv2.resize(image, (new_w, new_h))
                print(f"   📏 Görüntü yeniden boyutlandırıldı: {w}x{h} -> {new_w}x{new_h}")
            
            # Detection
            start_time = time.time()
            cell_info, debug_images = detector.detect_honeycomb_cells(image)
            process_time = time.time() - start_time
            
            # Sonuçları kaydet
            result = {
                'image_name': image_path.name,
                'detector_config': detector_name,
                'detected_cells': len(cell_info),
                'process_time': process_time,
                'image_size': f"{image.shape[1]}x{image.shape[0]}",
                'timestamp': datetime.now().isoformat()
            }
            
            # Detected image'i kaydet
            output_path = self.processed_images / f"{detector_name}_{image_path.stem}_detected.jpg"
            cv2.imwrite(str(output_path), debug_images['result'])
            
            print(f"   ✅ {len(cell_info)} bal gözü tespit edildi ({process_time:.2f}s)")
            print(f"   💾 Sonuç kaydedildi: {output_path.name}")
            
            # Show result if requested
            if show_result:
                self.show_detection_result(debug_images['result'], image_path.name)
            
            return result
            
        except Exception as e:
            print(f"   ❌ Hata: {e}")
            return None
    
    def batch_process_all_images(self, detector_name='default', max_images=None):
        """Tüm görüntüleri toplu işle"""
        print(f"\n🚀 Toplu işleme başlıyor - Detector: {detector_name}")
        
        image_list = self.get_image_list()
        
        if max_images:
            image_list = image_list[:max_images]
            print(f"   📊 İlk {max_images} görüntü işlenecek")
        
        successful_tests = []
        failed_tests = []
        
        for i, image_path in enumerate(image_list, 1):
            print(f"\n[{i}/{len(image_list)}] İşleniyor: {image_path.name}")
            
            result = self.test_single_image(image_path, detector_name, show_result=False)
            
            if result:
                successful_tests.append(result)
                self.test_results.append(result)
            else:
                failed_tests.append(image_path.name)
        
        # İstatistikleri kaydet
        self.save_batch_statistics(successful_tests, failed_tests, detector_name)
        
        print(f"\n📊 Toplu işleme tamamlandı:")
        print(f"   ✅ Başarılı: {len(successful_tests)}")
        print(f"   ❌ Başarısız: {len(failed_tests)}")
        
        return successful_tests, failed_tests
    
    def save_batch_statistics(self, successful_tests, failed_tests, detector_name):
        """İstatistikleri dosyaya kaydet"""
        stats = {
            'detector_config': detector_name,
            'total_images': len(successful_tests) + len(failed_tests),
            'successful': len(successful_tests),
            'failed': len(failed_tests),
            'success_rate': len(successful_tests) / (len(successful_tests) + len(failed_tests)) * 100,
            'timestamp': datetime.now().isoformat(),
            'results': successful_tests,
            'failed_images': failed_tests
        }
        
        # JSON olarak kaydet
        stats_file = self.statistics / f"batch_stats_{detector_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"   📊 İstatistikler kaydedildi: {stats_file.name}")
        
        # CSV olarak da kaydet (analiz için)
        if successful_tests:
            df = pd.DataFrame(successful_tests)
            csv_file = self.statistics / f"results_{detector_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            df.to_csv(csv_file, index=False)
            print(f"   📈 CSV dosyası: {csv_file.name}")
    
    def analyze_results(self):
        """Test sonuçlarını analiz et"""
        if not self.test_results:
            print("❌ Analiz için test sonucu bulunamadı!")
            return
        
        df = pd.DataFrame(self.test_results)
        
        print("\n📊 TEST SONUÇLARI ANALİZİ:")
        print("=" * 50)
        
        # Genel istatistikler
        print(f"Toplam test edilen görüntü: {len(df)}")
        print(f"Ortalama tespit edilen bal gözü: {df['detected_cells'].mean():.1f}")
        print(f"En çok tespit edilen: {df['detected_cells'].max()}")
        print(f"En az tespit edilen: {df['detected_cells'].min()}")
        print(f"Ortalama işlem süresi: {df['process_time'].mean():.2f} saniye")
        
        # Detector config'e göre karşılaştırma
        if 'detector_config' in df.columns:
            config_stats = df.groupby('detector_config').agg({
                'detected_cells': ['mean', 'std', 'max', 'min'],
                'process_time': ['mean', 'std']
            }).round(2)
            
            print("\n🔧 DETECTOR KONFIGÜRASYONU KARŞILAŞTIRMASI:")
            print(config_stats)
        
        # En iyi ve en kötü sonuçlar
        best_detection = df.loc[df['detected_cells'].idxmax()]
        worst_detection = df.loc[df['detected_cells'].idxmin()]
        
        print(f"\n🏆 En çok bal gözü: {best_detection['image_name']} ({best_detection['detected_cells']} adet)")
        print(f"🔍 En az bal gözü: {worst_detection['image_name']} ({worst_detection['detected_cells']} adet)")
        
        # Histogram çiz
        self.plot_detection_histogram(df)
    
    def plot_detection_histogram(self, df):
        """Detection sonuçlarının histogramını çiz"""
        plt.figure(figsize=(12, 8))
        
        # Detection count histogram
        plt.subplot(2, 2, 1)
        plt.hist(df['detected_cells'], bins=20, alpha=0.7, color='skyblue')
        plt.xlabel('Tespit Edilen Bal Gözü Sayısı')
        plt.ylabel('Görüntü Sayısı')
        plt.title('Bal Gözü Tespit Dağılımı')
        
        # Process time histogram
        plt.subplot(2, 2, 2)
        plt.hist(df['process_time'], bins=20, alpha=0.7, color='lightgreen')
        plt.xlabel('İşlem Süresi (saniye)')
        plt.ylabel('Görüntü Sayısı')
        plt.title('İşlem Süresi Dağılımı')
        
        # Detection vs time scatter
        plt.subplot(2, 2, 3)
        plt.scatter(df['process_time'], df['detected_cells'], alpha=0.6)
        plt.xlabel('İşlem Süresi (saniye)')
        plt.ylabel('Tespit Edilen Bal Gözü')
        plt.title('İşlem Süresi vs Tespit Sayısı')
        
        # Config comparison (if multiple configs)
        if 'detector_config' in df.columns and len(df['detector_config'].unique()) > 1:
            plt.subplot(2, 2, 4)
            df.boxplot(column='detected_cells', by='detector_config', ax=plt.gca())
            plt.title('Detector Konfigürasyonu Karşılaştırması')
            plt.xlabel('Detector Config')
            plt.ylabel('Tespit Edilen Bal Gözü')
        
        plt.tight_layout()
        
        # Kaydet
        plot_file = self.statistics / f"analysis_plots_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"📈 Analiz grafikleri kaydedildi: {plot_file.name}")
        plt.show()
    
    def show_detection_result(self, result_image, image_name):
        """Detection sonucunu göster"""
        # Görüntüyü ekrana sığacak şekilde resize et
        h, w = result_image.shape[:2]
        if w > 1200:
            scale = 1200 / w
            new_w, new_h = int(w * scale), int(h * scale)
            result_image = cv2.resize(result_image, (new_w, new_h))
        
        cv2.imshow(f'Detection Result: {image_name}', result_image)
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
        
        return key
    
    def compare_all_detectors(self, test_image_count=10):
        """Tüm detector konfigürasyonlarını karşılaştır"""
        print(f"\n🔬 TÜM DETECTOR KONFIGÜRASYONLARI KARŞILAŞTIRMASI")
        print(f"   📊 {test_image_count} görüntü ile test edilecek")
        print("=" * 60)
        
        image_list = self.get_image_list()[:test_image_count]
        
        comparison_results = {}
        
        for config_name in self.detector_configs.keys():
            print(f"\n🔧 Test ediliyor: {config_name}")
            results, failed = self.batch_process_all_images(config_name, test_image_count)
            
            if results:
                avg_detection = np.mean([r['detected_cells'] for r in results])
                avg_time = np.mean([r['process_time'] for r in results])
                success_rate = len(results) / (len(results) + len(failed)) * 100
                
                comparison_results[config_name] = {
                    'avg_detection': avg_detection,
                    'avg_time': avg_time,
                    'success_rate': success_rate
                }
                
                print(f"   ✅ Ortalama tespit: {avg_detection:.1f}")
                print(f"   ⏱️  Ortalama süre: {avg_time:.2f}s")
                print(f"   📈 Başarı oranı: {success_rate:.1f}%")
        
        # En iyi konfigürasyonu belirle
        if comparison_results:
            best_config = max(comparison_results.keys(), 
                            key=lambda k: comparison_results[k]['avg_detection'])
            
            print(f"\n🏆 EN İYİ KONFIGÜRASYON: {best_config}")
            print(f"   Ortalama tespit: {comparison_results[best_config]['avg_detection']:.1f}")
            print(f"   Ortalama süre: {comparison_results[best_config]['avg_time']:.2f}s")
        
        return comparison_results

def main():
    """Ana test fonksiyonu"""
    print("🍯 GERÇEK BAL GÖZÜ FOTOĞRAFLARI TEST EDİLİYOR")
    print("=" * 50)
    
    # Tester oluştur
    tester = RealHoneycombTester()
    
    # Görüntüleri kontrol et
    image_list = tester.get_image_list()
    
    if not image_list:
        print("❌ 2025 klasöründe görüntü bulunamadı!")
        return
    
    print("\n🎯 Ne yapmak istiyorsun?")
    print("1. Tek görüntü test et")
    print("2. İlk 10 görüntüyü test et")
    print("3. Tüm görüntüleri test et (172 adet)")
    print("4. Farklı detector konfigürasyonlarını karşılaştır")
    print("5. Sonuçları analiz et")
    
    choice = input("\nSeçiminizi yapın (1-5): ")
    
    if choice == '1':
        # İlk görüntüyü test et
        result = tester.test_single_image(image_list[0], 'default', show_result=True)
        if result:
            print(f"\n✅ Test tamamlandı! {result['detected_cells']} bal gözü tespit edildi.")
    
    elif choice == '2':
        # İlk 10 görüntüyü test et
        results, failed = tester.batch_process_all_images('default', max_images=10)
        tester.analyze_results()
    
    elif choice == '3':
        # Tüm görüntüleri test et
        print("⚠️  Bu işlem uzun sürebilir (10-20 dakika)")
        confirm = input("Devam etmek istiyor musunuz? (y/n): ")
        if confirm.lower() in ['y', 'yes', 'evet']:
            results, failed = tester.batch_process_all_images('default')
            tester.analyze_results()
    
    elif choice == '4':
        # Farklı konfigürasyonları karşılaştır
        comparison = tester.compare_all_detectors(test_image_count=5)
    
    elif choice == '5':
        # Mevcut sonuçları analiz et
        tester.analyze_results()
    
    print("\n🎉 Test tamamlandı!")
    print("📁 Sonuçlar test_results/ klasöründe")

if __name__ == "__main__":
    main() 