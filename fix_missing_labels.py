#!/usr/bin/env python3
"""
Eksik etiketleri tespit edip düzeltme scripti
"""

import os
import shutil
from pathlib import Path

def find_missing_labels():
    """Eksik etiketleri bul"""
    train_images_dir = "honeycomb_dataset/images/train"
    train_labels_dir = "honeycomb_dataset/labels/train"
    
    missing_labels = []
    
    # Tüm train görüntülerini kontrol et
    for img_file in Path(train_images_dir).glob("*.jpg"):
        # Etiket dosyası yolu
        label_file = Path(train_labels_dir) / f"{img_file.stem}.txt"
        
        if not label_file.exists():
            missing_labels.append(str(img_file))
    
    return missing_labels

def copy_labels_from_other_sources():
    """Diğer kaynaklardan etiketleri kopyala"""
    sources = [
        "honeycomb_dataset/labels/train",
        "annotation_workspace",
        "honeycomb_dataset/temp_labels"
    ]
    
    train_images_dir = "honeycomb_dataset/images/train"
    train_labels_dir = "honeycomb_dataset/labels/train"
    
    fixed_count = 0
    
    for img_file in Path(train_images_dir).glob("*.jpg"):
        label_file = Path(train_labels_dir) / f"{img_file.stem}.txt"
        
        if not label_file.exists():
            # Diğer kaynaklarda ara
            for source in sources:
                source_label = Path(source) / f"{img_file.stem}.txt"
                if source_label.exists():
                    shutil.copy2(source_label, label_file)
                    print(f"✅ {img_file.name} için etiket kopyalandı: {source}")
                    fixed_count += 1
                    break
    
    return fixed_count

def create_empty_labels_for_augmented():
    """Augmented görüntüler için boş etiketler oluştur"""
    train_images_dir = "honeycomb_dataset/images/train"
    train_labels_dir = "honeycomb_dataset/labels/train"
    
    created_count = 0
    
    for img_file in Path(train_images_dir).glob("*_aug_*.jpg"):
        label_file = Path(train_labels_dir) / f"{img_file.stem}.txt"
        
        if not label_file.exists():
            # Orijinal görüntüyü bul
            base_name = img_file.stem.split("_aug_")[0]
            original_label = Path(train_labels_dir) / f"{base_name}.txt"
            
            if original_label.exists():
                # Orijinal etiketi kopyala
                shutil.copy2(original_label, label_file)
                print(f"✅ {img_file.name} için augmented etiket oluşturuldu")
                created_count += 1
            else:
                # Boş etiket oluştur
                label_file.write_text("")
                print(f"⚠️ {img_file.name} için boş etiket oluşturuldu")
                created_count += 1
    
    return created_count

def main():
    print("🔍 Eksik etiketler tespit ediliyor...")
    missing_labels = find_missing_labels()
    
    print(f"📊 Toplam {len(missing_labels)} eksik etiket bulundu")
    
    if len(missing_labels) == 0:
        print("✅ Tüm etiketler mevcut!")
        return
    
    print("\n🔧 Eksik etiketler düzeltiliyor...")
    
    # Diğer kaynaklardan kopyala
    fixed_count = copy_labels_from_other_sources()
    print(f"📋 {fixed_count} etiket diğer kaynaklardan kopyalandı")
    
    # Augmented görüntüler için etiket oluştur
    created_count = create_empty_labels_for_augmented()
    print(f"📝 {created_count} augmented etiket oluşturuldu")
    
    # Son durumu kontrol et
    remaining_missing = find_missing_labels()
    print(f"\n📊 Kalan eksik etiket sayısı: {len(remaining_missing)}")
    
    if len(remaining_missing) > 0:
        print("\n⚠️ Hala eksik etiketler var:")
        for missing in remaining_missing[:10]:  # İlk 10'unu göster
            print(f"  - {os.path.basename(missing)}")
        if len(remaining_missing) > 10:
            print(f"  ... ve {len(remaining_missing) - 10} tane daha")
        
        print("\n💡 Öneriler:")
        print("1. Bu görüntüleri manuel olarak etiketleyin")
        print("2. Bu görüntüleri train setinden çıkarın")
        print("3. Bu görüntüler için boş etiketler oluşturun")
    else:
        print("✅ Tüm eksik etiketler düzeltildi!")

if __name__ == "__main__":
    main() 