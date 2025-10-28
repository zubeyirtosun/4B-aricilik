#!/usr/bin/env python3
"""
Etiketi olmayan görüntüleri train setinden çıkarma scripti
"""

import os
import shutil
from pathlib import Path

def remove_images_without_labels():
    """Etiketi olmayan görüntüleri çıkar"""
    train_images_dir = "honeycomb_dataset/images/train"
    train_labels_dir = "honeycomb_dataset/labels/train"
    backup_dir = "honeycomb_dataset/images/removed_images"
    
    # Backup klasörü oluştur
    Path(backup_dir).mkdir(exist_ok=True)
    
    removed_count = 0
    
    for img_file in Path(train_images_dir).glob("*.jpg"):
        label_file = Path(train_labels_dir) / f"{img_file.stem}.txt"
        
        if not label_file.exists():
            # Görüntüyü backup klasörüne taşı
            backup_path = Path(backup_dir) / img_file.name
            shutil.move(str(img_file), str(backup_path))
            print(f"🗑️ {img_file.name} çıkarıldı (etiketi yok)")
            removed_count += 1
    
    return removed_count

def main():
    print("🔍 Etiketi olmayan görüntüler kontrol ediliyor...")
    
    removed_count = remove_images_without_labels()
    
    print(f"\n📊 {removed_count} görüntü çıkarıldı")
    
    # Son durumu kontrol et
    train_images = list(Path("honeycomb_dataset/images/train").glob("*.jpg"))
    train_labels = list(Path("honeycomb_dataset/labels/train").glob("*.txt"))
    
    print(f"📈 Train seti durumu:")
    print(f"  - Görüntü sayısı: {len(train_images)}")
    print(f"  - Etiket sayısı: {len(train_labels)}")
    
    if len(train_images) == len(train_labels):
        print("✅ Tüm görüntülerin etiketi var!")
    else:
        print(f"⚠️ Hala {abs(len(train_images) - len(train_labels))} uyumsuzluk var")

if __name__ == "__main__":
    main() 