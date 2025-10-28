#!/usr/bin/env python3
"""
Bal Gözü Annotation (Etiketleme) Rehberi
YOLOv8 için dataset hazırlama adımları
"""

import os
import subprocess
import sys
from pathlib import Path
import cv2
import json

def install_labelimg():
    """LabelImg annotation tool kurulumu"""
    print("📦 LabelImg Kurulumu Başlıyor...")
    
    try:
        # LabelImg'i pip ile kur
        subprocess.check_call([sys.executable, "-m", "pip", "install", "labelImg"])
        print("✅ LabelImg kuruldu!")
        
        # Test et
        subprocess.check_call([sys.executable, "-c", "import labelImg"])
        print("✅ LabelImg import test başarılı!")
        
        return True
    except Exception as e:
        print(f"❌ LabelImg kurulum hatası: {e}")
        print("🔧 Manuel kurulum:")
        print("   pip install labelImg")
        print("   veya")
        print("   pip install labelimg")
        return False

def setup_annotation_project():
    """Annotation projesi için klasör yapısı"""
    print("\n📁 Annotation Proje Yapısı Oluşturuluyor...")
    
    folders = {
        "raw_images": "Ham bal gözü görüntüleri",
        "annotations": "LabelImg XML dosyaları", 
        "yolo_labels": "YOLO formatına çevrilmiş labels",
        "annotated_samples": "Etiketlenmiş örnek görüntüler"
    }
    
    for folder, description in folders.items():
        Path(folder).mkdir(exist_ok=True)
        print(f"✅ {folder}/ - {description}")
    
    # LabelImg için classes.txt oluştur
    classes_file = Path("annotations/classes.txt")
    with open(classes_file, 'w') as f:
        f.write("honeycomb_cell\n")
    
    print(f"✅ classes.txt oluşturuldu: {classes_file}")
    
    return folders

def create_annotation_instructions():
    """Annotation talimatları oluştur"""
    instructions = """
🎯 BAL GÖZÜ ETİKETLEME TALİMATLARI
=====================================

📋 GENEL KURALLAR:
- Her bal gözünü ayrı ayrı işaretle
- Sadece açık, görünür bal gözlerini etiketle
- Yarım veya kapalı gözleri atla
- Çok bulanık veya bozuk gözleri atla

🔲 BOX ÇİZME KURALLARI:
- Box, bal gözünün tam etrafını çevirsin
- Çok büyük box çizme (background dahil olmasın)
- Çok küçük box çizme (gözün parçası eksik kalmasın)
- Hexagonal şekli mümkün olduğunca kapsasın

⚡ HIZLI ETİKETLEME İPUÇLARI:
- W tuşu: Rectangle tool
- A/D tuşları: Önceki/sonraki görüntü
- S tuşu: Kaydet
- Del tuşu: Seçili box'ı sil

📊 KALİTE KONTROL:
- Her 10 görüntüde bir kontrol et
- Tutarlı box boyutları kullan
- Aynı tip gözleri aynı şekilde etiketle

🎯 HEDEF:
- En az 200-300 görüntü etiketle
- Her görüntüde ortalama 5-15 bal gözü
- Toplam 2000+ bal gözü annotation'ı
"""
    
    with open("annotation_instructions.txt", 'w', encoding='utf-8') as f:
        f.write(instructions)
    
    print("✅ Annotation talimatları oluşturuldu: annotation_instructions.txt")

def start_labelimg():
    """LabelImg'i başlat"""
    print("\n🚀 LabelImg Başlatılıyor...")
    
    try:
        # LabelImg'i başlat
        os.system("labelImg raw_images annotations/classes.txt")
    except Exception as e:
        print(f"❌ LabelImg başlatma hatası: {e}")
        print("\n🔧 Manuel başlatma:")
        print("1. Terminal açın")
        print("2. labelImg komutunu çalıştırın") 
        print("3. raw_images klasörünü seçin")
        print("4. annotations klasörünü save directory olarak seçin")
        print("5. YOLO formatını seçin")

def check_annotation_progress():
    """Annotation ilerlemesini kontrol et"""
    print("\n📊 Annotation İlerleme Kontrolü:")
    
    raw_images = list(Path("raw_images").glob("*.jpg")) + list(Path("raw_images").glob("*.png"))
    annotations = list(Path("annotations").glob("*.xml"))
    
    total_images = len(raw_images)
    annotated_images = len(annotations)
    progress = (annotated_images / total_images * 100) if total_images > 0 else 0
    
    print(f"📸 Toplam görüntü: {total_images}")
    print(f"🏷️  Etiketlenmiş: {annotated_images}")
    print(f"📈 İlerleme: {progress:.1f}%")
    
    if progress < 70:
        print("⚠️  En az %70 annotation öneriliyor")
    elif progress >= 70:
        print("✅ Yeterli annotation mevcut!")
    
    return progress

def count_total_objects():
    """Toplam etiketlenmiş obje sayısını say"""
    import xml.etree.ElementTree as ET
    
    annotations = list(Path("annotations").glob("*.xml"))
    total_objects = 0
    
    for xml_file in annotations:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            objects = root.findall('object')
            total_objects += len(objects)
        except:
            continue
    
    print(f"🎯 Toplam etiketlenmiş bal gözü: {total_objects}")
    
    if total_objects < 1000:
        print("⚠️  En az 1000 bal gözü annotation'ı öneriliyor")
    elif total_objects >= 1000:
        print("✅ Yeterli bal gözü annotation'ı mevcut!")
    
    return total_objects

def validate_annotations():
    """Annotation kalitesini kontrol et"""
    print("\n🔍 Annotation Kalite Kontrolü:")
    
    import xml.etree.ElementTree as ET
    
    annotations = list(Path("annotations").glob("*.xml"))
    issues = []
    
    for xml_file in annotations:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            # Image size
            size = root.find('size')
            img_width = int(size.find('width').text)
            img_height = int(size.find('height').text)
            
            objects = root.findall('object')
            
            for obj in objects:
                bbox = obj.find('bndbox')
                xmin = int(bbox.find('xmin').text)
                ymin = int(bbox.find('ymin').text)
                xmax = int(bbox.find('xmax').text)
                ymax = int(bbox.find('ymax').text)
                
                # Box boyut kontrolü
                width = xmax - xmin
                height = ymax - ymin
                
                if width < 10 or height < 10:
                    issues.append(f"{xml_file.name}: Çok küçük box ({width}x{height})")
                
                if width > img_width/2 or height > img_height/2:
                    issues.append(f"{xml_file.name}: Çok büyük box ({width}x{height})")
                
                # Koordinat kontrolü
                if xmin >= xmax or ymin >= ymax:
                    issues.append(f"{xml_file.name}: Geçersiz koordinatlar")
                
                if xmin < 0 or ymin < 0 or xmax > img_width or ymax > img_height:
                    issues.append(f"{xml_file.name}: Sınır dışı koordinatlar")
        
        except Exception as e:
            issues.append(f"{xml_file.name}: Parse hatası - {e}")
    
    if issues:
        print(f"⚠️  {len(issues)} problem bulundu:")
        for issue in issues[:10]:  # İlk 10 problemi göster
            print(f"   - {issue}")
        if len(issues) > 10:
            print(f"   ... ve {len(issues)-10} problem daha")
    else:
        print("✅ Annotation kalitesi iyi görünüyor!")
    
    return issues

def create_quick_annotation_script():
    """Hızlı annotation için script oluştur"""
    script_content = '''#!/usr/bin/env python3
"""
Hızlı Annotation Helper Script
"""

import cv2
import os
from pathlib import Path

def quick_view_images():
    """Görüntüleri hızlıca gözden geçir"""
    images = list(Path("raw_images").glob("*.jpg")) + list(Path("raw_images").glob("*.png"))
    
    for i, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        # Görüntüyü resize et (screen'e sığsın)
        h, w = img.shape[:2]
        if w > 1200:
            scale = 1200 / w
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h))
        
        cv2.putText(img, f"{i+1}/{len(images)}: {img_path.name}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Image Preview - ESC:exit, SPACE:next', img)
        
        key = cv2.waitKey(0) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('s'):  # S tuşu - bu görüntüyü atla
            continue
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    quick_view_images()
'''
    
    with open("quick_annotation_helper.py", 'w') as f:
        f.write(script_content)
    
    print("✅ Hızlı annotation helper oluşturuldu: quick_annotation_helper.py")

def main():
    """Ana annotation setup fonksiyonu"""
    print("🏷️  BAL GÖZÜ ANNOTATION (ETİKETLEME) SETUP")
    print("="*50)
    
    # 1. LabelImg kurulumu
    labelimg_ok = install_labelimg()
    
    # 2. Proje yapısı
    setup_annotation_project()
    
    # 3. Talimatlar
    create_annotation_instructions()
    
    # 4. Helper script
    create_quick_annotation_script()
    
    # 5. Mevcut durumu kontrol et
    if Path("raw_images").exists():
        progress = check_annotation_progress()
        if Path("annotations").exists() and list(Path("annotations").glob("*.xml")):
            count_total_objects()
            validate_annotations()
    
    # 6. Sonraki adımlar
    print("\n" + "="*50)
    print("🎯 ANNOTATION ADIMLARININ SIRALAMASI:")
    print("="*50)
    
    steps = [
        "1. 📸 raw_images/ klasörüne bal gözü görüntülerini koy",
        "2. 🚀 LabelImg'i başlat: labelImg",
        "3. 🎯 Open Dir: raw_images klasörünü seç",
        "4. 💾 Change Save Dir: annotations klasörünü seç",
        "5. 📝 Format: YOLO formatını seç",
        "6. 🔲 Her bal gözü için rectangle çiz",
        "7. 🏷️  Label: 'honeycomb_cell' yaz",
        "8. 💾 Save: Ctrl+S ile kaydet",
        "9. ➡️  Next: A/D tuşları ile görüntüler arası geçiş",
        "10. 📊 Progress: python annotation_guide.py ile kontrol et"
    ]
    
    for step in steps:
        print(step)
    
    print(f"\n💡 İPUCU: annotation_instructions.txt dosyasını oku!")
    print(f"🎯 HEDEF: En az 200 görüntü, 1000+ bal gözü etiketlemesi")
    
    if labelimg_ok:
        user_input = input("\n🚀 LabelImg'i şimdi başlat? (y/n): ")
        if user_input.lower() in ['y', 'yes', 'evet']:
            start_labelimg()

if __name__ == "__main__":
    main() 