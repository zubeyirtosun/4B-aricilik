import os
import cv2
import numpy as np
import json
import yaml
from pathlib import Path
import shutil
import random
from PIL import Image, ImageEnhance, ImageOps
import albumentations as A

class HoneycombDatasetPreparer:
    def __init__(self, dataset_root="honeycomb_dataset"):
        self.dataset_root = Path(dataset_root)
        self.images_dir = self.dataset_root / "images"
        self.labels_dir = self.dataset_root / "labels"
        
        # Alt klasörler
        self.train_images = self.images_dir / "train"
        self.val_images = self.images_dir / "val"
        self.test_images = self.images_dir / "test"
        
        self.train_labels = self.labels_dir / "train"
        self.val_labels = self.labels_dir / "val"
        self.test_labels = self.labels_dir / "test"
        
        # Augmentation pipeline
        self.augmentation_pipeline = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
            A.RandomRotate90(p=0.5),
            A.Blur(blur_limit=3, p=0.2),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    def create_directory_structure(self):
        """Dataset klasör yapısını oluştur"""
        directories = [
            self.train_images, self.val_images, self.test_images,
            self.train_labels, self.val_labels, self.test_labels
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        print("Dataset klasör yapısı oluşturuldu:")
        print(f"├── {self.dataset_root}")
        print("│   ├── images/")
        print("│   │   ├── train/")
        print("│   │   ├── val/")
        print("│   │   └── test/")
        print("│   └── labels/")
        print("│       ├── train/")
        print("│       ├── val/")
        print("│       └── test/")
    
    def convert_labelimg_to_yolo(self, xml_dir, output_dir, class_names=['honeycomb_cell']):
        """
        LabelImg XML formatını YOLO formatına çevir
        """
        import xml.etree.ElementTree as ET
        
        xml_files = list(Path(xml_dir).glob("*.xml"))
        print(f"{len(xml_files)} XML dosyası bulundu")
        
        for xml_file in xml_files:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            # Görüntü boyutları
            size = root.find('size')
            img_width = int(size.find('width').text)
            img_height = int(size.find('height').text)
            
            # YOLO label dosyası
            label_file = Path(output_dir) / f"{xml_file.stem}.txt"
            
            with open(label_file, 'w') as f:
                for obj in root.findall('object'):
                    class_name = obj.find('name').text
                    if class_name not in class_names:
                        continue
                    
                    class_id = class_names.index(class_name)
                    
                    # Bounding box koordinatları
                    bbox = obj.find('bndbox')
                    xmin = int(bbox.find('xmin').text)
                    ymin = int(bbox.find('ymin').text)
                    xmax = int(bbox.find('xmax').text)
                    ymax = int(bbox.find('ymax').text)
                    
                    # YOLO formatına çevir (normalize edilmiş merkez x, y, width, height)
                    center_x = (xmin + xmax) / 2.0 / img_width
                    center_y = (ymin + ymax) / 2.0 / img_height
                    width = (xmax - xmin) / img_width
                    height = (ymax - ymin) / img_height
                    
                    f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
        
        print(f"YOLO formatına çevirme tamamlandı: {output_dir}")
    
    def apply_augmentation(self, image_path, label_path, output_dir, num_augmentations=5):
        """
        Bir görüntüye augmentation uygula
        """
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Label dosyasını oku
        bboxes = []
        class_labels = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        center_x, center_y, width, height = map(float, parts[1:])
                        bboxes.append([center_x, center_y, width, height])
                        class_labels.append(class_id)
        
        # Augmentation uygula
        for i in range(num_augmentations):
            try:
                augmented = self.augmentation_pipeline(
                    image=image, 
                    bboxes=bboxes, 
                    class_labels=class_labels
                )
                
                # Augmented image kaydet
                aug_image = cv2.cvtColor(augmented['image'], cv2.COLOR_RGB2BGR)
                aug_image_path = output_dir / f"{image_path.stem}_aug_{i}.jpg"
                cv2.imwrite(str(aug_image_path), aug_image)
                
                # Augmented labels kaydet
                aug_label_path = aug_image_path.with_suffix('.txt')
                with open(aug_label_path, 'w') as f:
                    for bbox, class_label in zip(augmented['bboxes'], augmented['class_labels']):
                        f.write(f"{class_label} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
                        
            except Exception as e:
                print(f"Augmentation hatası {image_path.name}, {i}: {e}")
                continue
    
    def split_dataset(self, source_images_dir, source_labels_dir, train_ratio=0.7, val_ratio=0.2):
        """
        Dataset'i train/val/test olarak böl
        """
        # Tüm görüntü dosyalarını al
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(Path(source_images_dir).glob(ext))
        
        # Karıştır
        random.shuffle(image_files)
        
        total = len(image_files)
        train_count = int(total * train_ratio)
        val_count = int(total * val_ratio)
        
        # Split
        train_files = image_files[:train_count]
        val_files = image_files[train_count:train_count + val_count]
        test_files = image_files[train_count + val_count:]
        
        # Dosyaları kopyala
        for split_name, files, img_dir, lbl_dir in [
            ('train', train_files, self.train_images, self.train_labels),
            ('val', val_files, self.val_images, self.val_labels),
            ('test', test_files, self.test_images, self.test_labels)
        ]:
            print(f"{split_name} split: {len(files)} dosya")
            
            for img_file in files:
                # Görüntüyü kopyala
                shutil.copy2(img_file, img_dir / img_file.name)
                
                # Label dosyasını kopyala
                label_file = Path(source_labels_dir) / f"{img_file.stem}.txt"
                if label_file.exists():
                    shutil.copy2(label_file, lbl_dir / f"{img_file.stem}.txt")
    
    def create_yaml_config(self, class_names=['honeycomb_cell']):
        """
        YOLOv8 için dataset.yaml oluştur
        """
        config = {
            'path': str(self.dataset_root.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(class_names),
            'names': class_names
        }
        
        yaml_path = self.dataset_root / "dataset.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"dataset.yaml oluşturuldu: {yaml_path}")
        return yaml_path
    
    def prepare_full_dataset(self, raw_images_dir, raw_labels_dir=None, xml_dir=None, 
                           augment=True, num_augmentations=3):
        """
        Tam dataset hazırlama pipeline'ı
        """
        print("Dataset hazırlama başlıyor...")
        
        # 1. Klasör yapısını oluştur
        self.create_directory_structure()
        
        # 2. XML'den YOLO formatına çevir (eğer XML varsa)
        if xml_dir:
            temp_labels_dir = self.dataset_root / "temp_labels"
            temp_labels_dir.mkdir(exist_ok=True)
            self.convert_labelimg_to_yolo(xml_dir, temp_labels_dir)
            raw_labels_dir = temp_labels_dir
        
        # 3. Dataset'i böl
        if raw_labels_dir:
            self.split_dataset(raw_images_dir, raw_labels_dir)
        else:
            # Sadece görüntüler varsa (annotation yapılacak)
            self.split_images_only(raw_images_dir)
        
        # 4. Augmentation uygula
        if augment and raw_labels_dir:
            print("Augmentation uygulanıyor...")
            self.apply_augmentation_to_split('train', num_augmentations)
        
        # 5. YAML config oluştur
        yaml_path = self.create_yaml_config()
        
        # 6. İstatistikleri yazdır
        self.print_dataset_statistics()
        
        print("Dataset hazırlama tamamlandı!")
        return yaml_path
    
    def split_images_only(self, source_images_dir, train_ratio=0.7, val_ratio=0.2):
        """Sadece görüntüleri böl (annotation için)"""
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(Path(source_images_dir).glob(ext))
        
        random.shuffle(image_files)
        
        total = len(image_files)
        train_count = int(total * train_ratio)
        val_count = int(total * val_ratio)
        
        train_files = image_files[:train_count]
        val_files = image_files[train_count:train_count + val_count]
        test_files = image_files[train_count + val_count:]
        
        for split_name, files, img_dir in [
            ('train', train_files, self.train_images),
            ('val', val_files, self.val_images),
            ('test', test_files, self.test_images)
        ]:
            for img_file in files:
                shutil.copy2(img_file, img_dir / img_file.name)
        
        print("Görüntüler train/val/test olarak bölündü")
        print("Annotation için LabelImg kullanabilirsiniz")
    
    def apply_augmentation_to_split(self, split_name, num_augmentations):
        """Belirli bir split'e augmentation uygula"""
        if split_name == 'train':
            img_dir = self.train_images
            lbl_dir = self.train_labels
        elif split_name == 'val':
            img_dir = self.val_images  
            lbl_dir = self.val_labels
        else:
            return
        
        image_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        
        for img_file in image_files:
            if "_aug_" in img_file.name:  # Zaten augmented dosyaları skip et
                continue
                
            label_file = lbl_dir / f"{img_file.stem}.txt"
            if label_file.exists():
                self.apply_augmentation(img_file, label_file, img_dir, num_augmentations)
    
    def print_dataset_statistics(self):
        """Dataset istatistiklerini yazdır"""
        train_imgs = len(list(self.train_images.glob("*.jpg"))) + len(list(self.train_images.glob("*.png")))
        val_imgs = len(list(self.val_images.glob("*.jpg"))) + len(list(self.val_images.glob("*.png")))
        test_imgs = len(list(self.test_images.glob("*.jpg"))) + len(list(self.test_images.glob("*.png")))
        
        print("\n=== Dataset İstatistikleri ===")
        print(f"Train: {train_imgs} görüntü")
        print(f"Validation: {val_imgs} görüntü")
        print(f"Test: {test_imgs} görüntü")
        print(f"Toplam: {train_imgs + val_imgs + test_imgs} görüntü")

def main():
    # Dataset preparer oluştur
    preparer = HoneycombDatasetPreparer("honeycomb_dataset")
    
    # Annotation workspace klasörünü kullan
    raw_images_dir = "annotation_workspace"  # Annotation yapılmış görüntüler
    raw_labels_dir = "annotation_workspace"  # YOLO label dosyaları
    
    # Dataset hazırla
    yaml_path = preparer.prepare_full_dataset(
        raw_images_dir=raw_images_dir,
        raw_labels_dir=raw_labels_dir,
        xml_dir=None,  # XML yok, YOLO format var
        augment=True,
        num_augmentations=3
    )
    
    print(f"Dataset hazır! YAML dosyası: {yaml_path}")

if __name__ == "__main__":
    main() 