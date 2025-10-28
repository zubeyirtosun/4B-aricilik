#!/usr/bin/env python3
"""
Test-Time Augmentation (TTA) ile model performansını artırma scripti
"""

from ultralytics import YOLO
import cv2
import numpy as np
import os
from pathlib import Path
import json
from datetime import datetime

def apply_tta_predictions(model, image_path, tta_configs):
    """TTA ile tahmin yap"""
    predictions = []
    
    # Orijinal görüntü
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    # Orijinal tahmin
    results = model.predict(img, verbose=False)
    if len(results) > 0 and len(results[0].boxes) > 0:
        predictions.append(results[0])
    
    # TTA tahminleri
    for config in tta_configs:
        # Görüntüyü dönüştür
        transformed_img = apply_transformation(img, config)
        
        # Tahmin yap
        results = model.predict(transformed_img, verbose=False)
        if len(results) > 0 and len(results[0].boxes) > 0:
            # Ters dönüşüm uygula
            reversed_results = reverse_transformation(results[0], config, img.shape)
            predictions.append(reversed_results)
    
    return predictions

def apply_transformation(img, config):
    """Görüntüye dönüşüm uygula"""
    h, w = img.shape[:2]
    transformed = img.copy()
    
    if 'flip' in config:
        if config['flip'] == 'horizontal':
            transformed = cv2.flip(transformed, 1)
        elif config['flip'] == 'vertical':
            transformed = cv2.flip(transformed, 0)
    
    if 'rotate' in config:
        angle = config['rotate']
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        transformed = cv2.warpAffine(transformed, matrix, (w, h))
    
    if 'scale' in config:
        scale = config['scale']
        new_w, new_h = int(w * scale), int(h * scale)
        transformed = cv2.resize(transformed, (new_w, new_h))
        # Merkezi kırp
        start_x = (new_w - w) // 2
        start_y = (new_h - h) // 2
        transformed = transformed[start_y:start_y+h, start_x:start_x+w]
    
    if 'brightness' in config:
        brightness = config['brightness']
        transformed = cv2.convertScaleAbs(transformed, alpha=brightness, beta=0)
    
    if 'contrast' in config:
        contrast = config['contrast']
        transformed = cv2.convertScaleAbs(transformed, alpha=contrast, beta=0)
    
    return transformed

def reverse_transformation(result, config, original_shape):
    """Tahminleri ters dönüştür"""
    h, w = original_shape[:2]
    
    if 'flip' in config:
        if config['flip'] == 'horizontal':
            # Y koordinatlarını ters çevir
            if hasattr(result.boxes, 'xyxy'):
                boxes = result.boxes.xyxy.cpu().numpy()
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]  # x koordinatlarını ters çevir
                result.boxes.xyxy = result.boxes.xyxy.new_tensor(boxes)
    
    if 'scale' in config:
        scale = config['scale']
        if hasattr(result.boxes, 'xyxy'):
            boxes = result.boxes.xyxy.cpu().numpy()
            boxes /= scale
            result.boxes.xyxy = result.boxes.xyxy.new_tensor(boxes)
    
    return result

def ensemble_predictions(predictions, method='weighted_average'):
    """Tahminleri birleştir"""
    if not predictions:
        return None
    
    if len(predictions) == 1:
        return predictions[0]
    
    # Basit birleştirme: tüm tahminleri al ve NMS uygula
    all_boxes = []
    all_scores = []
    all_classes = []
    
    for pred in predictions:
        if hasattr(pred.boxes, 'xyxy') and len(pred.boxes.xyxy) > 0:
            boxes = pred.boxes.xyxy.cpu().numpy()
            scores = pred.boxes.conf.cpu().numpy()
            classes = pred.boxes.cls.cpu().numpy()
            
            all_boxes.extend(boxes)
            all_scores.extend(scores)
            all_classes.extend(classes)
    
    if not all_boxes:
        return predictions[0]  # İlk tahmini döndür
    
    # NMS uygula
    all_boxes = np.array(all_boxes)
    all_scores = np.array(all_scores)
    all_classes = np.array(all_classes)
    
    # OpenCV NMS kullan
    indices = cv2.dnn.NMSBoxes(
        all_boxes.tolist(), 
        all_scores.tolist(), 
        score_threshold=0.25, 
        nms_threshold=0.5
    )
    
    if len(indices) > 0:
        indices = indices.flatten()
        final_boxes = all_boxes[indices]
        final_scores = all_scores[indices]
        final_classes = all_classes[indices]
        
        # Sonucu oluştur
        result = predictions[0]  # Şablon olarak ilk tahmini kullan
        result.boxes.xyxy = result.boxes.xyxy.new_tensor(final_boxes)
        result.boxes.conf = result.boxes.conf.new_tensor(final_scores)
        result.boxes.cls = result.boxes.cls.new_tensor(final_classes)
        
        return result
    
    return predictions[0]

def test_tta_on_dataset():
    """Dataset üzerinde TTA test et"""
    # Model yükle
    model_paths = [
        "yolov8_comparison_optimized_200_epochs/nano_optimized/weights/best.pt",
        "yolov8_comparison_optimized_200_epochs/small_optimized/weights/best.pt"
    ]
    
    # TTA konfigürasyonları
    tta_configs = [
        {'flip': 'horizontal'},
        {'rotate': 5},
        {'rotate': -5},
        {'scale': 1.1},
        {'scale': 0.9},
        {'brightness': 1.2},
        {'brightness': 0.8},
        {'contrast': 1.2},
        {'contrast': 0.8},
        {'flip': 'horizontal', 'scale': 1.05},
        {'rotate': 3, 'brightness': 1.1},
    ]
    
    test_images_dir = "honeycomb_dataset/images/test"
    results = {}
    
    for model_path in model_paths:
        if not os.path.exists(model_path):
            print(f"⚠️ Model bulunamadı: {model_path}")
            continue
            
        print(f"🔍 {model_path} test ediliyor...")
        model = YOLO(model_path)
        model_name = Path(model_path).parent.parent.name
        
        results[model_name] = {
            'without_tta': [],
            'with_tta': []
        }
        
        # Test görüntülerini işle
        for img_path in Path(test_images_dir).glob("*.jpg"):
            print(f"  📸 {img_path.name} işleniyor...")
            
            # Normal tahmin
            normal_results = model.predict(str(img_path), verbose=False)
            if len(normal_results) > 0:
                normal_detections = len(normal_results[0].boxes)
                normal_confidences = normal_results[0].boxes.conf.cpu().numpy() if len(normal_results[0].boxes) > 0 else []
                results[model_name]['without_tta'].append({
                    'image': img_path.name,
                    'detections': normal_detections,
                    'avg_confidence': np.mean(normal_confidences) if len(normal_confidences) > 0 else 0
                })
            
            # TTA tahmin
            tta_predictions = apply_tta_predictions(model, img_path, tta_configs)
            if tta_predictions:
                ensemble_result = ensemble_predictions(tta_predictions)
                if ensemble_result:
                    tta_detections = len(ensemble_result.boxes)
                    tta_confidences = ensemble_result.boxes.conf.cpu().numpy() if len(ensemble_result.boxes) > 0 else []
                    results[model_name]['with_tta'].append({
                        'image': img_path.name,
                        'detections': tta_detections,
                        'avg_confidence': np.mean(tta_confidences) if len(tta_confidences) > 0 else 0
                    })
    
    return results

def analyze_tta_results(results):
    """TTA sonuçlarını analiz et"""
    analysis = {}
    
    for model_name, model_results in results.items():
        without_tta = model_results['without_tta']
        with_tta = model_results['with_tta']
        
        if not without_tta or not with_tta:
            continue
        
        # İstatistikler
        without_detections = [r['detections'] for r in without_tta]
        with_detections = [r['detections'] for r in with_tta]
        
        without_conf = [r['avg_confidence'] for r in without_tta]
        with_conf = [r['avg_confidence'] for r in with_tta]
        
        # İyileştirme analizi
        detection_improvement = []
        confidence_improvement = []
        
        for i, (w_det, w_conf) in enumerate(zip(without_detections, without_conf)):
            if i < len(with_detections):
                t_det = with_detections[i]
                t_conf = with_conf[i]
                
                # Tespit sayısı iyileştirmesi
                if w_det == 0 and t_det > 0:
                    detection_improvement.append('new_detection')
                elif t_det > w_det:
                    detection_improvement.append('more_detections')
                elif t_det < w_det:
                    detection_improvement.append('fewer_detections')
                else:
                    detection_improvement.append('same_detections')
                
                # Güven iyileştirmesi
                if t_conf > w_conf:
                    confidence_improvement.append('higher_confidence')
                elif t_conf < w_conf:
                    confidence_improvement.append('lower_confidence')
                else:
                    confidence_improvement.append('same_confidence')
        
        analysis[model_name] = {
            'total_images': len(without_tta),
            'avg_detections_without_tta': np.mean(without_detections),
            'avg_detections_with_tta': np.mean(with_detections),
            'avg_confidence_without_tta': np.mean(without_conf),
            'avg_confidence_with_tta': np.mean(with_conf),
            'detection_improvements': {
                'new_detections': detection_improvement.count('new_detection'),
                'more_detections': detection_improvement.count('more_detections'),
                'fewer_detections': detection_improvement.count('fewer_detections'),
                'same_detections': detection_improvement.count('same_detections')
            },
            'confidence_improvements': {
                'higher_confidence': confidence_improvement.count('higher_confidence'),
                'lower_confidence': confidence_improvement.count('lower_confidence'),
                'same_confidence': confidence_improvement.count('same_confidence')
            }
        }
    
    return analysis

def main():
    print("🚀 Test-Time Augmentation (TTA) test ediliyor...")
    
    # TTA test et
    results = test_tta_on_dataset()
    
    # Sonuçları analiz et
    analysis = analyze_tta_results(results)
    
    # Sonuçları kaydet
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"tta_results_{timestamp}.json"
    
    with open(results_file, 'w') as f:
        json.dump(analysis, f, indent=2)
    
    print(f"✅ TTA sonuçları {results_file} olarak kaydedildi.")
    
    # Özet yazdır
    print("\n📊 TTA Analiz Özeti:")
    for model_name, stats in analysis.items():
        print(f"\n🔍 {model_name}:")
        print(f"  📸 Toplam görüntü: {stats['total_images']}")
        print(f"  📊 Ortalama tespit sayısı:")
        print(f"    - TTA olmadan: {stats['avg_detections_without_tta']:.2f}")
        print(f"    - TTA ile: {stats['avg_detections_with_tta']:.2f}")
        print(f"  🎯 Ortalama güven:")
        print(f"    - TTA olmadan: {stats['avg_confidence_without_tta']:.3f}")
        print(f"    - TTA ile: {stats['avg_confidence_with_tta']:.3f}")
        
        # İyileştirmeler
        det_imp = stats['detection_improvements']
        conf_imp = stats['confidence_improvements']
        
        print(f"  📈 Tespit iyileştirmeleri:")
        print(f"    - Yeni tespitler: {det_imp['new_detections']}")
        print(f"    - Daha fazla tespit: {det_imp['more_detections']}")
        print(f"    - Daha az tespit: {det_imp['fewer_detections']}")
        print(f"    - Aynı tespit: {det_imp['same_detections']}")
        
        print(f"  🎯 Güven iyileştirmeleri:")
        print(f"    - Daha yüksek güven: {conf_imp['higher_confidence']}")
        print(f"    - Daha düşük güven: {conf_imp['lower_confidence']}")
        print(f"    - Aynı güven: {conf_imp['same_confidence']}")

if __name__ == "__main__":
    main() 