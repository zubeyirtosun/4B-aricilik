#!/usr/bin/env python3
"""
Fazla etiketleri temizleme scripti
"""

import os
import shutil
from pathlib import Path

def clean_extra_labels():
    """Fazla etiketleri temizle"""
    train_images_dir = "honeycomb_dataset/images/train"
    train_labels_dir = "honeycomb_dataset/labels/train"
    backup_dir = "honeycomb_dataset/labels/removed_labels"
    
    # Backup klasörü oluştur
    Path(backup_dir).mkdir(exist_ok=True)
    
    removed_count = 0
    
    for label_file in Path(train_labels_dir).glob("*.txt"):
        # Görüntü dosyası yolu
        img_file = Path(train_images_dir) / f"{label_file.stem}.jpg"
        
        if not img_file.exists():
            # Etiketi backup klasörüne taşı
            backup_path = Path(backup_dir) / label_file.name
            shutil.move(str(label_file), str(backup_path))
            print(f"🗑️ {label_file.name} çıkarıldı (görüntüsü yok)")
            removed_count += 1
    
    return removed_count

def main():
    print("🔍 Fazla etiketler kontrol ediliyor...")
    
    removed_count = clean_extra_labels()
    
    print(f"\n📊 {removed_count} fazla etiket çıkarıldı")
    
    # Son durumu kontrol et
    train_images = list(Path("honeycomb_dataset/images/train").glob("*.jpg"))
    train_labels = list(Path("honeycomb_dataset/labels/train").glob("*.txt"))
    
    print(f"📈 Train seti durumu:")
    print(f"  - Görüntü sayısı: {len(train_images)}")
    print(f"  - Etiket sayısı: {len(train_labels)}")
    
    if len(train_images) == len(train_labels):
        print("✅ Görüntü ve etiket sayıları eşit!")
    else:
        print(f"⚠️ Hala {abs(len(train_images) - len(train_labels))} uyumsuzluk var")

if __name__ == "__main__":
    main() 