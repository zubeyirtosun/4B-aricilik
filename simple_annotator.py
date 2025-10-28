#!/usr/bin/env python3
"""
Basit Web-Based Bal Gözü Annotator
Flask ile çalışan basit annotation interface'i
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import cv2
import json
import os
from pathlib import Path
import base64

app = Flask(__name__)

class SimpleAnnotator:
    def __init__(self, images_folder):
        self.images_folder = Path(images_folder)
        self.annotations_folder = Path("annotations")
        self.annotations_folder.mkdir(exist_ok=True)
        
        # Get all images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        self.image_files = [f for f in self.images_folder.iterdir() 
                           if f.suffix.lower() in image_extensions]
        self.current_index = 0
        
        print(f"📸 {len(self.image_files)} görüntü bulundu")
    
    def get_current_image_info(self):
        """Mevcut görüntü bilgilerini al"""
        if self.current_index >= len(self.image_files):
            return None
            
        image_path = self.image_files[self.current_index]
        
        # Read image
        image = cv2.imread(str(image_path))
        height, width = image.shape[:2]
        
        # Convert to base64 for web display
        _, buffer = cv2.imencode('.jpg', image)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Check if annotation exists
        annotation_file = self.annotations_folder / f"{image_path.stem}.json"
        existing_annotations = []
        
        if annotation_file.exists():
            with open(annotation_file, 'r') as f:
                data = json.load(f)
                existing_annotations = data.get('annotations', [])
        
        return {
            'filename': image_path.name,
            'width': width,
            'height': height,
            'image_data': f"data:image/jpeg;base64,{image_base64}",
            'annotations': existing_annotations,
            'current': self.current_index + 1,
            'total': len(self.image_files)
        }
    
    def save_annotations(self, filename, annotations):
        """Annotation'ları kaydet"""
        # Find image
        image_path = None
        for img in self.image_files:
            if img.name == filename:
                image_path = img
                break
        
        if not image_path:
            return False
        
        # Read image for dimensions
        image = cv2.imread(str(image_path))
        height, width = image.shape[:2]
        
        # Save annotation file
        annotation_file = self.annotations_folder / f"{image_path.stem}.json"
        annotation_data = {
            'filename': filename,
            'width': width,
            'height': height,
            'annotations': annotations
        }
        
        with open(annotation_file, 'w') as f:
            json.dump(annotation_data, f, indent=2)
        
        print(f"✅ {filename} → {len(annotations)} bal gözü kaydedildi")
        return True

# Global annotator instance
annotator = SimpleAnnotator("annotation_workspace")

@app.route('/')
def index():
    """Ana annotation sayfası"""
    return '''
<!DOCTYPE html>
<html>
<head>
    <title>🍯 Bal Gözü Annotator</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .container { max-width: 1200px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 20px; }
        .image-container { position: relative; display: inline-block; border: 2px solid #ccc; }
        .annotation-canvas { position: absolute; top: 0; left: 0; cursor: crosshair; }
        .controls { margin: 20px 0; text-align: center; }
        .controls button { margin: 5px; padding: 10px 20px; font-size: 16px; }
        .info { margin: 10px 0; text-align: center; }
        .instructions { background: #f0f0f0; padding: 15px; border-radius: 5px; margin: 20px 0; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🍯 Bal Gözü Annotator</h1>
            <div class="info">
                <span id="image-info">Yükleniyor...</span>
            </div>
        </div>
        
        <div class="instructions">
            <h3>📋 Nasıl Kullanılır:</h3>
            <ul>
                <li><strong>Mouse ile çiz:</strong> Bal gözünün üzerine tıkla ve sürükle</li>
                <li><strong>Sil:</strong> Kutuya tıkla ve Delete tuşuna bas</li>
                <li><strong>Kaydet:</strong> "Kaydet" butonuna tıkla</li>
                <li><strong>Geç:</strong> "Sonraki" butonuyla devam et</li>
            </ul>
        </div>
        
        <div style="text-align: center;">
            <div class="image-container" id="image-container">
                <img id="main-image" style="max-width: 800px; height: auto;" />
                <canvas id="annotation-canvas" class="annotation-canvas"></canvas>
            </div>
        </div>
        
        <div class="controls">
            <button onclick="previousImage()">⬅️ Önceki</button>
            <button onclick="saveAnnotations()" style="background: #4CAF50; color: white;">💾 Kaydet</button>
            <button onclick="clearAnnotations()" style="background: #f44336; color: white;">🗑️ Temizle</button>
            <button onclick="nextImage()">➡️ Sonraki</button>
        </div>
    </div>

    <script>
        let currentImageData = null;
        let annotations = [];
        let isDrawing = false;
        let startX, startY;
        let canvas, ctx, img;

        // Initialize
        window.onload = function() {
            canvas = document.getElementById('annotation-canvas');
            ctx = canvas.getContext('2d');
            img = document.getElementById('main-image');
            loadCurrentImage();
            
            // Canvas events
            canvas.addEventListener('mousedown', startDrawing);
            canvas.addEventListener('mousemove', draw);
            canvas.addEventListener('mouseup', stopDrawing);
            canvas.addEventListener('click', selectAnnotation);
        };

        function loadCurrentImage() {
            fetch('/api/current-image')
                .then(response => response.json())
                .then(data => {
                    currentImageData = data;
                    annotations = data.annotations || [];
                    
                    // Update image
                    img.src = data.image_data;
                    img.onload = function() {
                        updateCanvas();
                        redrawAnnotations();
                    };
                    
                    // Update info
                    document.getElementById('image-info').textContent = 
                        `${data.current}/${data.total} - ${data.filename} (${data.width}x${data.height})`;
                });
        }

        function updateCanvas() {
            const rect = img.getBoundingClientRect();
            canvas.width = img.clientWidth;
            canvas.height = img.clientHeight;
            canvas.style.width = img.clientWidth + 'px';
            canvas.style.height = img.clientHeight + 'px';
        }

        function startDrawing(e) {
            isDrawing = true;
            const rect = canvas.getBoundingClientRect();
            startX = e.clientX - rect.left;
            startY = e.clientY - rect.top;
        }

        function draw(e) {
            if (!isDrawing) return;
            
            const rect = canvas.getBoundingClientRect();
            const currentX = e.clientX - rect.left;
            const currentY = e.clientY - rect.top;
            
            redrawAnnotations();
            
            // Draw current rectangle
            ctx.strokeStyle = '#ff0000';
            ctx.lineWidth = 2;
            ctx.strokeRect(startX, startY, currentX - startX, currentY - startY);
        }

        function stopDrawing(e) {
            if (!isDrawing) return;
            isDrawing = false;
            
            const rect = canvas.getBoundingClientRect();
            const endX = e.clientX - rect.left;
            const endY = e.clientY - rect.top;
            
            // Convert to image coordinates
            const scaleX = currentImageData.width / img.clientWidth;
            const scaleY = currentImageData.height / img.clientHeight;
            
            const annotation = {
                x1: Math.min(startX, endX) * scaleX,
                y1: Math.min(startY, endY) * scaleY,
                x2: Math.max(startX, endX) * scaleX,
                y2: Math.max(startY, endY) * scaleY,
                label: 'honeycomb_cell'
            };
            
            // Only add if rectangle is big enough
            if (Math.abs(endX - startX) > 10 && Math.abs(endY - startY) > 10) {
                annotations.push(annotation);
                redrawAnnotations();
            }
        }

        function redrawAnnotations() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            
            if (!currentImageData) return;
            
            const scaleX = img.clientWidth / currentImageData.width;
            const scaleY = img.clientHeight / currentImageData.height;
            
            annotations.forEach((ann, index) => {
                const x1 = ann.x1 * scaleX;
                const y1 = ann.y1 * scaleY;
                const x2 = ann.x2 * scaleX;
                const y2 = ann.y2 * scaleY;
                
                ctx.strokeStyle = '#00ff00';
                ctx.lineWidth = 2;
                ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                
                // Draw label
                ctx.fillStyle = '#00ff00';
                ctx.font = '12px Arial';
                ctx.fillText(`${index + 1}`, x1, y1 - 5);
            });
        }

        function saveAnnotations() {
            fetch('/api/save-annotations', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    filename: currentImageData.filename,
                    annotations: annotations
                })
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    alert('✅ Annotation kaydedildi!');
                } else {
                    alert('❌ Kayıt hatası!');
                }
            });
        }

        function clearAnnotations() {
            annotations = [];
            redrawAnnotations();
        }

        function nextImage() {
            fetch('/api/next-image', { method: 'POST' })
                .then(() => loadCurrentImage());
        }

        function previousImage() {
            fetch('/api/previous-image', { method: 'POST' })
                .then(() => loadCurrentImage());
        }

        // Keyboard shortcuts
        document.addEventListener('keydown', function(e) {
            if (e.key === 'Delete' || e.key === 'Backspace') {
                if (annotations.length > 0) {
                    annotations.pop(); // Remove last annotation
                    redrawAnnotations();
                }
            } else if (e.key === 's' && e.ctrlKey) {
                e.preventDefault();
                saveAnnotations();
            } else if (e.key === 'ArrowRight') {
                nextImage();
            } else if (e.key === 'ArrowLeft') {
                previousImage();
            }
        });

        // Resize handler
        window.addEventListener('resize', function() {
            setTimeout(function() {
                updateCanvas();
                redrawAnnotations();
            }, 100);
        });
    </script>
</body>
</html>
    '''

@app.route('/api/current-image')
def get_current_image():
    """Mevcut görüntü bilgilerini al"""
    image_info = annotator.get_current_image_info()
    if image_info:
        return jsonify(image_info)
    else:
        return jsonify({'error': 'No more images'})

@app.route('/api/save-annotations', methods=['POST'])
def save_annotations():
    """Annotation'ları kaydet"""
    data = request.json
    success = annotator.save_annotations(data['filename'], data['annotations'])
    return jsonify({'success': success})

@app.route('/api/next-image', methods=['POST'])
def next_image():
    """Sonraki görüntüye geç"""
    if annotator.current_index < len(annotator.image_files) - 1:
        annotator.current_index += 1
    return jsonify({'success': True})

@app.route('/api/previous-image', methods=['POST'])
def previous_image():
    """Önceki görüntüye geç"""
    if annotator.current_index > 0:
        annotator.current_index -= 1
    return jsonify({'success': True})

if __name__ == '__main__':
    print("🚀 Basit Annotation Server başlatılıyor...")
    print("📱 Tarayıcıda açın: http://localhost:5000")
    print("⌨️  Klavye kısayolları:")
    print("   • Ctrl+S: Kaydet")
    print("   • ← →: Önceki/Sonraki görüntü")
    print("   • Delete: Son kutuyu sil")
    
    app.run(debug=True, host='0.0.0.0', port=5000) 