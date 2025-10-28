#!/usr/bin/env python3
"""
Akıllı Annotation Stratejisi
172 fotoğraftan en iyi 50-80 tanesini seçip etiketleme
"""

import cv2
import numpy as np
from pathlib import Path
import json
import shutil
from datetime import datetime

class SmartImageSelector:
    def __init__(self, source_folder="/home/zub/programFiles/projects/staj2/2025"):
        self.source_folder = Path(source_folder)
        self.selected_folder = Path("selected_for_annotation")
        self.rejected_folder = Path("rejected_images")
        
        # Klasörleri oluştur
        self.selected_folder.mkdir(exist_ok=True)
        self.rejected_folder.mkdir(exist_ok=True)
        
        self.image_scores = []
        self.selected_images = []
    
    def analyze_image_quality(self, image_path):
        """Görüntü kalitesini analiz et"""
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return 0, "Yüklenemedi"
            
            # Gri seviyeye çevir
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Kalite metrikleri
            # 1. Sharpness (Laplacian variance)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # 2. Brightness (ortalama parlaklık)
            brightness = np.mean(gray)
            
            # 3. Contrast (standart sapma)
            contrast = np.std(gray)
            
            # 4. Edge density (kenar yoğunluğu)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges) / (edges.shape[0] * edges.shape[1])
            
            # 5. Histogram analysis
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist_entropy = -np.sum(hist * np.log2(hist + 1e-7))
            
            # Composite score hesapla
            score = (
                min(sharpness / 100, 10) * 0.3 +  # Sharpness (0-10)
                (1 - abs(brightness - 128) / 128) * 0.2 +  # Optimal brightness
                min(contrast / 50, 10) * 0.2 +  # Contrast
                min(edge_density * 1000, 10) * 0.2 +  # Edge density
                min(hist_entropy / 8, 10) * 0.1  # Histogram diversity
            )
            
            # Quality assessment
            if score > 7:
                quality = "Excellent"
            elif score > 5:
                quality = "Good"
            elif score > 3:
                quality = "Fair"
            else:
                quality = "Poor"
            
            return score, quality, {
                'sharpness': sharpness,
                'brightness': brightness,
                'contrast': contrast,
                'edge_density': edge_density,
                'hist_entropy': hist_entropy
            }
            
        except Exception as e:
            return 0, f"Error: {e}", {}
    
    def scan_all_images(self):
        """Tüm görüntüleri tara ve skorla"""
        print("📊 Tüm görüntüler analiz ediliyor...")
        
        image_files = list(self.source_folder.glob("*.jpg")) + list(self.source_folder.glob("*.JPG"))
        
        for i, img_path in enumerate(image_files, 1):
            print(f"[{i}/{len(image_files)}] Analiz ediliyor: {img_path.name}")
            
            score, quality, metrics = self.analyze_image_quality(img_path)
            
            self.image_scores.append({
                'filename': img_path.name,
                'path': str(img_path),
                'score': score,
                'quality': quality,
                'metrics': metrics,
                'file_size': img_path.stat().st_size / (1024*1024)  # MB
            })
            
            print(f"   Score: {score:.2f}, Quality: {quality}")
        
        # Skora göre sırala
        self.image_scores.sort(key=lambda x: x['score'], reverse=True)
        
        print(f"\n✅ {len(self.image_scores)} görüntü analiz edildi")
        
        # İstatistikleri kaydet
        self.save_analysis_results()
    
    def save_analysis_results(self):
        """Analiz sonuçlarını kaydet"""
        results = {
            'timestamp': datetime.now().isoformat(),
            'total_images': len(self.image_scores),
            'analysis_results': self.image_scores
        }
        
        results_file = Path("image_quality_analysis.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"📊 Analiz sonuçları kaydedildi: {results_file}")
    
    def select_best_images(self, target_count=60, min_score=3.0):
        """En iyi görüntüleri seç"""
        print(f"\n🎯 En iyi {target_count} görüntü seçiliyor (min score: {min_score})")
        
        # Score threshold'a göre filtrele
        candidate_images = [img for img in self.image_scores if img['score'] >= min_score]
        
        if len(candidate_images) < target_count:
            print(f"⚠️  Sadece {len(candidate_images)} görüntü threshold'u geçti")
            target_count = len(candidate_images)
        
        # En iyi N tanesini seç
        selected = candidate_images[:target_count]
        
        # Seçilen görüntüleri kopyala
        for img_info in selected:
            src_path = Path(img_info['path'])
            dst_path = self.selected_folder / src_path.name
            shutil.copy2(src_path, dst_path)
            self.selected_images.append(img_info)
        
        print(f"✅ {len(selected)} görüntü seçildi ve kopyalandı")
        
        # Seçim sonuçlarını kaydet
        selection_results = {
            'timestamp': datetime.now().isoformat(),
            'target_count': target_count,
            'min_score': min_score,
            'selected_count': len(selected),
            'selected_images': selected
        }
        
        selection_file = Path("selected_images.json")
        with open(selection_file, 'w') as f:
            json.dump(selection_results, f, indent=2)
        
        return selected
    
    def show_selection_summary(self):
        """Seçim özetini göster"""
        if not self.selected_images:
            print("❌ Henüz görüntü seçimi yapılmadı!")
            return
        
        print("\n📋 SEÇİM ÖZETİ:")
        print("=" * 40)
        
        scores = [img['score'] for img in self.selected_images]
        print(f"Seçilen görüntü sayısı: {len(self.selected_images)}")
        print(f"Ortalama score: {np.mean(scores):.2f}")
        print(f"En yüksek score: {np.max(scores):.2f}")
        print(f"En düşük score: {np.min(scores):.2f}")
        
        quality_dist = {}
        for img in self.selected_images:
            quality = img['quality']
            quality_dist[quality] = quality_dist.get(quality, 0) + 1
        
        print("\nKalite dağılımı:")
        for quality, count in quality_dist.items():
            print(f"  {quality}: {count} adet")
        
        print(f"\n📁 Seçilen görüntüler: {self.selected_folder}")
    
    def interactive_selection(self):
        """Interaktif görüntü seçimi"""
        print("\n🖼️  İNTERAKTİF GÖRÜNTÜ SEÇİMİ")
        print("=" * 40)
        
        if not self.image_scores:
            print("❌ Önce görüntü analizi yapın!")
            return
        
        selected_count = 0
        target = 60
        
        for i, img_info in enumerate(self.image_scores):
            if selected_count >= target:
                break
            
            img_path = Path(img_info['path'])
            img = cv2.imread(str(img_path))
            
            if img is None:
                continue
            
            # Görüntüyü resize et
            h, w = img.shape[:2]
            if w > 800:
                scale = 800 / w
                new_w, new_h = int(w * scale), int(h * scale)
                img = cv2.resize(img, (new_w, new_h))
            
            # Info text
            info_text = f"Score: {img_info['score']:.2f} | Quality: {img_info['quality']} | {selected_count}/{target}"
            cv2.putText(img, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(img, f"File: {img_info['filename']}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Image Selection - SPACE:Accept, N:Skip, Q:Quit', img)
            
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord(' '):  # SPACE - kabul et
                dst_path = self.selected_folder / img_path.name
                shutil.copy2(img_path, dst_path)
                self.selected_images.append(img_info)
                selected_count += 1
                print(f"✅ Kabul edildi: {img_info['filename']} ({selected_count}/{target})")
                
            elif key == ord('n'):  # N - skip
                print(f"⏭️  Atlandı: {img_info['filename']}")
                
            elif key == ord('q'):  # Q - quit
                break
        
        cv2.destroyAllWindows()
        print(f"\n✅ İnteraktif seçim tamamlandı: {selected_count} görüntü seçildi")

def main():
    """Ana seçim fonksiyonu"""
    print("🎯 AKILLI GÖRÜNTÜ SEÇİMİ VE ANNOTATION HAZIRLIĞI")
    print("=" * 50)
    
    selector = SmartImageSelector()
    
    print("\n🎯 Ne yapmak istiyorsun?")
    print("1. Tüm görüntüleri analiz et (kalite skorlama)")
    print("2. Otomatik en iyi 60 görüntüyü seç")
    print("3. İnteraktif görüntü seçimi")
    print("4. Seçim özetini göster")
    print("5. Annotation setup'ına geç")
    
    choice = input("\nSeçiminizi yapın (1-5): ")
    
    if choice == '1':
        selector.scan_all_images()
    
    elif choice == '2':
        if not selector.image_scores:
            print("Önce görüntü analizi yapılacak...")
            selector.scan_all_images()
        
        selected = selector.select_best_images(target_count=60, min_score=3.0)
        selector.show_selection_summary()
    
    elif choice == '3':
        if not selector.image_scores:
            print("Önce görüntü analizi yapılacak...")
            selector.scan_all_images()
        
        selector.interactive_selection()
        selector.show_selection_summary()
    
    elif choice == '4':
        selector.show_selection_summary()
    
    elif choice == '5':
        print("\n🚀 Annotation setup başlatılıyor...")
        import subprocess
        subprocess.run(["python", "annotation_guide.py"])
    
    print("\n🎉 İşlem tamamlandı!")
    print("📁 Seçilen görüntüler: selected_for_annotation/")
    print("📝 Şimdi annotation'a başlayabilirsin!")

if __name__ == "__main__":
    main() 