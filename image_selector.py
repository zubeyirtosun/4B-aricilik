#!/usr/bin/env python3
"""
Akıllı Görüntü Seçici - YOLOv8 Annotation için En İyi Görüntüleri Seç
172 adet bal gözü fotoğrafından annotation için en uygun 50-60 tanesini seçer
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import json
import os

class SmartImageSelector:
    def __init__(self):
        self.selected_images = []
        self.rejected_images = []
        self.image_scores = {}
        
    def analyze_image_quality(self, image_path):
        """Görüntü kalitesini ve annotation uygunluğunu analiz et"""
        image = cv2.imread(str(image_path))
        if image is None:
            return 0
        
        # Gri seviye
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. Sharpness (Laplacian variance)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 2. Brightness analysis
        brightness = np.mean(gray)
        brightness_score = 1.0 - abs(brightness - 127) / 127  # 127 optimal
        
        # 3. Contrast analysis
        contrast = gray.std()
        contrast_score = min(1.0, contrast / 50)  # Normalize to 50
        
        # 4. Histogram analysis (distribution)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        dark_pixels = np.sum(hist[0:50])
        bright_pixels = np.sum(hist[200:256])
        hist_score = 1.0 - (dark_pixels + bright_pixels) / np.sum(hist)  # Avoid very dark/bright
        
        # 5. Size analysis (resolution)
        height, width = gray.shape
        total_pixels = height * width
        size_score = min(1.0, total_pixels / (1000 * 1000))  # Normalize to 1MP
        
        # 6. Noise analysis
        noise = cv2.medianBlur(gray, 5)
        noise_diff = np.mean(np.abs(gray.astype(float) - noise.astype(float)))
        noise_score = max(0, 1.0 - noise_diff / 20)
        
        # 7. Honeycomb potential (edge density)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / total_pixels
        edge_score = min(1.0, edge_density * 10)  # Honeycomb should have good edges
        
        # Combined score
        total_score = (
            sharpness / 1000 * 0.25 +  # Normalize sharpness
            brightness_score * 0.15 +
            contrast_score * 0.15 +
            hist_score * 0.15 +
            size_score * 0.1 +
            noise_score * 0.1 +
            edge_score * 0.1
        )
        
        return {
            'total_score': total_score,
            'sharpness': sharpness,
            'brightness': brightness,
            'contrast': contrast,
            'resolution': f"{width}x{height}",
            'edge_density': edge_density,
            'noise_level': noise_diff
        }
    
    def create_selection_interface(self, image_paths):
        """Interactive görüntü seçim interface'i"""
        print("🎯 AKILLI GÖRÜNTÜ SEÇİCİ")
        print("=" * 50)
        print("172 fotoğraftan annotation için en iyi 50-60 tanesini seçiyoruz...")
        print()
        
        # İlk olarak otomatik scoring yap
        print("📊 Görüntü kalite analizi yapılıyor...")
        scored_images = []
        
        for i, img_path in enumerate(image_paths, 1):
            print(f"   Analiz: {i}/{len(image_paths)} - {img_path.name}", end='\r')
            score_data = self.analyze_image_quality(img_path)
            scored_images.append({
                'path': img_path,
                'score': score_data['total_score'],
                'details': score_data
            })
        
        print("\n")
        
        # Score'a göre sırala
        scored_images.sort(key=lambda x: x['score'], reverse=True)
        
        return scored_images
    
    def auto_select_best_images(self, scored_images, target_count=60):
        """En iyi görüntüleri otomatik seç"""
        print(f"🏆 EN İYİ {target_count} GÖRÜNTÜ SEÇİLİYOR")
        print("=" * 50)
        
        # Top images'i al ama çok benzer olanları eleme
        selected = []
        
        for img_data in scored_images:
            if len(selected) >= target_count:
                break
                
            # Çok düşük score'u olanları pas geç
            if img_data['score'] < 0.3:
                continue
                
            selected.append(img_data)
        
        return selected
    
    def display_selection_summary(self, selected_images):
        """Seçim özetini göster"""
        print(f"\n✅ {len(selected_images)} GÖRÜNTÜ SEÇİLDİ")
        print("=" * 50)
        
        print("📈 KALITE İSTATİSTİKLERİ:")
        scores = [img['score'] for img in selected_images]
        print(f"   • Ortalama Score: {np.mean(scores):.3f}")
        print(f"   • En Yüksek Score: {np.max(scores):.3f}")
        print(f"   • En Düşük Score: {np.min(scores):.3f}")
        
        print(f"\n🔝 EN İYİ 10 GÖRÜNTÜ:")
        for i, img_data in enumerate(selected_images[:10], 1):
            details = img_data['details']
            print(f"   {i:2d}. {img_data['path'].name}")
            print(f"       Score: {img_data['score']:.3f} | Çözünürlük: {details['resolution']}")
            print(f"       Sharpness: {details['sharpness']:.0f} | Contrast: {details['contrast']:.1f}")
        
        return selected_images
    
    def copy_selected_images(self, selected_images, dest_folder):
        """Seçilen görüntüleri annotation workspace'e kopyala"""
        dest_path = Path(dest_folder)
        dest_path.mkdir(exist_ok=True)
        
        print(f"\n📋 GÖRÜNTÜLER KOPYALANIYOR...")
        
        copied_files = []
        for i, img_data in enumerate(selected_images, 1):
            src_path = img_data['path']
            dest_file = dest_path / src_path.name
            
            # Copy file
            import shutil
            shutil.copy2(src_path, dest_file)
            copied_files.append(dest_file)
            
            print(f"   ✓ {i}/{len(selected_images)}: {src_path.name}")
        
        print(f"\n🎯 Tüm görüntüler annotation_workspace'e kopyalandı!")
        print(f"📁 Konum: {dest_path}")
        
        return copied_files

def main():
    # Source directory
    source_dir = Path("2025")
    if not source_dir.exists():
        print("❌ 2025 klasörü bulunamadı!")
        return
    
    # Get all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_paths = [f for f in source_dir.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    print(f"📸 {len(image_paths)} görüntü bulundu")
    
    if len(image_paths) == 0:
        print("❌ Hiç görüntü bulunamadı!")
        return
    
    # Initialize selector
    selector = SmartImageSelector()
    
    # Analyze and score images
    scored_images = selector.create_selection_interface(image_paths)
    
    # Auto-select best images
    selected_images = selector.auto_select_best_images(scored_images, target_count=60)
    
    # Display summary
    selector.display_selection_summary(selected_images)
    
    # Copy to annotation workspace
    copied_files = selector.copy_selected_images(selected_images, "annotation_workspace")
    
    # Save selection metadata
    selection_data = {
        'total_images': len(image_paths),
        'selected_count': len(selected_images),
        'selected_files': [str(img['path']) for img in selected_images],
        'scores': [{'file': str(img['path']), 'score': img['score'], 'details': img['details']} 
                  for img in selected_images]
    }
    
    with open('annotation_workspace/selection_metadata.json', 'w') as f:
        json.dump(selection_data, f, indent=2)
    
    print(f"\n🚀 HAZIR! Annotation'a başlayabilirsin:")
    print(f"   labelImg annotation_workspace/")

if __name__ == "__main__":
    main() 