#!/usr/bin/env python3
"""
JSON to YOLO Converter
Labelme JSON annotation'larını YOLOv8 formatına çevirir
"""

import json
import os
from pathlib import Path
import cv2

class JsonToYoloConverter:
    def __init__(self):
        self.class_names = ['honeycomb_cell']  # Class 0
        
    def convert_bbox_to_yolo(self, bbox, image_width, image_height):
        """Labelme bbox'ını YOLO formatına çevir"""
        # Labelme format: [x1, y1, x2, y2] (top-left, bottom-right)
        x1, y1, x2, y2 = bbox
        
        # YOLO format: [x_center, y_center, width, height] (normalized)
        x_center = (x1 + x2) / 2.0 / image_width
        y_center = (y1 + y2) / 2.0 / image_height
        width = (x2 - x1) / image_width
        height = (y2 - y1) / image_height
        
        return [x_center, y_center, width, height]
    
    def extract_rectangle_from_points(self, points):
        """Labelme points'den rectangle bbox çıkar"""
        # Points: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        x_coords = [point[0] for point in points]
        y_coords = [point[1] for point in points]
        
        x1, x2 = min(x_coords), max(x_coords)
        y1, y2 = min(y_coords), max(y_coords)
        
        return [x1, y1, x2, y2]
    
    def convert_json_file(self, json_path):
        """Tek bir JSON dosyasını YOLO formatına çevir"""
        
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # Image dimensions
        image_width = data['imageWidth']
        image_height = data['imageHeight']
        
        yolo_annotations = []
        
        for shape in data['shapes']:
            if shape['label'] == 'honeycomb_cell':
                # Rectangle points'den bbox çıkar
                if shape['shape_type'] == 'rectangle':
                    bbox = self.extract_rectangle_from_points(shape['points'])
                    
                    # YOLO formatına çevir
                    yolo_bbox = self.convert_bbox_to_yolo(bbox, image_width, image_height)
                    
                    # Class ID (honeycomb_cell = 0)
                    class_id = 0
                    
                    # YOLO line: class_id x_center y_center width height
                    yolo_line = f"{class_id} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}"
                    yolo_annotations.append(yolo_line)
        
        return yolo_annotations
    
    def process_annotation_folder(self, input_folder, output_folder):
        """Tüm JSON dosyalarını işle"""
        
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        output_path.mkdir(exist_ok=True)
        
        json_files = list(input_path.glob("*.json"))
        
        if not json_files:
            print("❌ Hiç JSON annotation dosyası bulunamadı!")
            return
        
        print(f"🔄 {len(json_files)} JSON dosyası işleniyor...")
        converted_count = 0
        
        for json_file in json_files:
            try:
                # JSON'ı YOLO'ya çevir
                yolo_annotations = self.convert_json_file(json_file)
                
                # Output dosya adı (.json → .txt)
                txt_filename = json_file.stem + '.txt'
                txt_path = output_path / txt_filename
                
                # YOLO dosyasını yaz
                with open(txt_path, 'w') as f:
                    for annotation in yolo_annotations:
                        f.write(annotation + '\n')
                
                print(f"   ✓ {json_file.name} → {txt_filename} ({len(yolo_annotations)} bal gözü)")
                converted_count += 1
                
            except Exception as e:
                print(f"   ❌ {json_file.name} işlenirken hata: {e}")
        
        print(f"\n🎯 TAMAMLANDI!")
        print(f"   📊 İşlenen dosya: {converted_count}/{len(json_files)}")
        print(f"   📁 YOLO dosyaları: {output_path}")
        
        return converted_count

def main():
    print("🔄 LABELME JSON → YOLO CONVERTER")
    print("=" * 50)
    
    converter = JsonToYoloConverter()
    
    # Annotation workspace'den YOLO labels'e çevir
    input_folder = "annotation_workspace"
    output_folder = "yolo_dataset/labels/train"
    
    # Output klasörünü oluştur
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Convert
    converted = converter.process_annotation_folder(input_folder, output_folder)
    
    if converted > 0:
        print(f"\n🚀 SONRAKI ADIM:")
        print(f"   • Görüntüleri de yolo_dataset/images/train/ klasörüne kopyala")
        print(f"   • python3 json_to_yolo_converter.py --copy-images")

if __name__ == "__main__":
    main() 