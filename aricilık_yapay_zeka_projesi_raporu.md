# Arıcılıkta Yapay Zeka Destekli Kovan İzleme Sistemi

## Proje Amacı

Bu proje, arı kovanlarında bal üretimi ve kovan sağlığının gerçek zamanlı izlenmesi için görüntü işleme teknolojilerinin kullanılmasını amaçlamaktadır. Sistem, kovan içerisine yerleştirilen kamera ile petek yapılarındaki bal gözlerini otomatik olarak tespit edecek ve arıcılara kovan durumu hakkında objektif veri sağlayacaktır.

## Problem Tanımı

Geleneksel arıcılıkta kovan kontrolü fiziksel müdahale gerektirmekte ve bu durum arıları rahatsız etmektedir. Ayrıca, bal üretim miktarının tahmini ve kovan sağlığının değerlendirilmesi deneyime dayalı subjektif yöntemlerle yapılmaktadır. Bu proje ile:

- Kovan içi durumun invaziv olmayan yöntemlerle izlenmesi
- Bal üretim miktarının objektif ölçümü  
- Kovan sağlığı anomalilerinin erken tespiti
- Arıcılık operasyonlarının veri odaklı optimizasyonu

hedeflenmektedir.

## Teknik Yaklaşım

### Donanım Altyapısı

**Ana İşlem Birimi**: Raspberry Pi 4
- ARM Cortex-A72 quad-core 1.5GHz işlemci
- 4GB RAM
- Düşük güç tüketimi (5W)
- GPIO pinleri ile sensor entegrasyonu

**Görüntü Yakalama**: Pi Camera Module v2
- 8MP çözünürlük
- 1080p video kaydı
- Kızılötesi gecece görüş desteği opsiyonel

**Hızlandırıcı Donanım (Opsiyonel)**: Google Coral USB Accelerator
- 4 TOPS işlem gücü
- 2W ek güç tüketimi
- 100 FPS'e kadar real-time işleme

### Yazılım Mimarisi

#### Yaklaşım 1: Geleneksel Görüntü İşleme
OpenCV kütüphanesi kullanılarak contour detection, adaptive thresholding ve morphological operations ile bal gözlerinin tespiti yapılacaktır. Bu yaklaşım:
- Düşük hesaplama maliyeti (50+ FPS)
- Training verisi gerektirmez
- Lighting koşullarına hassasiyet gösterir

#### Yaklaşım 2: Hafif Derin Öğrenme Modelleri
YOLOv8 Nano modeli kullanılarak object detection yapılacaktır:
- Model boyutu: 6MB
- Raspberry Pi 4'te 15-20 FPS performans
- Custom dataset ile fine-tuning gerekli
- Yüksek doğruluk oranı beklenir

#### Yaklaşım 3: Edge AI Optimizasyonu
Google Coral TPU ile TensorFlow Lite modelleri:
- 100+ FPS işleme hızı
- INT8 quantization ile model optimizasyonu
- 2ms inference latency
- Ek donanım maliyeti (~$75)

## Teknik Karşılaştırma

| Metod | İşlem Hızı | Doğruluk | Model Boyutu | Ek Maliyet | Komplekslik |
|-------|-------------|-----------|--------------|------------|-------------|
| OpenCV Classical | 50+ FPS | Orta | - | - | Düşük |
| YOLOv8 Nano | 15-20 FPS | Yüksek | 6MB | - | Orta |
| Coral TPU + TFLite | 100+ FPS | Yüksek | 3-6MB | $75 | Orta |
| MobileNet-SSD | 20-25 FPS | Orta-Yüksek | 10MB | - | Orta |

## Uygulama Metodolojisi

### Faz 1: Veri Toplama ve Hazırlama (2-3 hafta)
- Farklı kovan durumlarından 300-500 görüntü toplama
- LabelImg veya Roboflow ile annotation
- Dataset augmentation (döndürme, parlaklık, kontrast ayarı)
- Train/validation/test split (70/20/10)

### Faz 2: Model Geliştirme (1-2 hafta)
- YOLOv8 Nano ile custom training
- Google Colab GPU kullanımı
- Hyperparameter tuning
- Model performans evaluasyonu

### Faz 3: Edge Deployment (1-2 hafta)
- ONNX/TensorFlow Lite format conversion
- Raspberry Pi optimizasyonu
- Inference pipeline implementasyonu
- Real-time performance testing

### Faz 4: Sistem Entegrasyonu (1 hafta)
- Kamera mount sistemi tasarımı
- Güç yönetimi optimizasyonu
- Data logging ve wireless transmission
- Kullanıcı interface geliştirme

## Beklenen Çıktılar

### Teknik Performans
- Bal gözü detection accuracy: >90%
- Real-time processing: 15+ FPS
- False positive rate: <5%
- Sistem uptime: >95%

### Praktik Faydalar
- Kovan kontrolü için fiziksel müdahale azalması
- Bal hasadı zamanlamasının optimizasyonu
- Kovan sağlığı problemlerinin erken tespiti
- Arıcılık operasyonlarının veri-driven hale gelmesi

## Risk Faktörleri ve Mitigasyon

**Çevresel Koşullar**: Nem, sıcaklık değişimleri donanımı etkileyebilir.
*Çözüm*: IP65 rated enclosure kullanımı

**Lighting Varyasyonları**: Gün içindeki ışık değişimleri detection performansını etkileyebilir.
*Çözüm*: Adaptive thresholding ve infrared illumination

**Güç Tüketimi**: Continuous operation için düşük güç gerekli.
*Çözüm*: Solar panel entegrasyonu ve power management

## Kod Örnekleri

### YOLOv8 Training
```python
from ultralytics import YOLO

# Model yükle
model = YOLO('yolov8n.pt')

# Training
model.train(
    data='honeycomb_dataset.yaml',
    epochs=100,
    batch=16,
    imgsz=640,
    device='cuda'  # Google Colab'da
)
```

### Raspberry Pi Inference
```python
import cv2
from ultralytics import YOLO

model = YOLO('best.pt')
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    results = model(frame)
    annotated_frame = results[0].plot()
    cv2.imshow('Honeycomb Detection', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Google Coral TPU Kullanımı
```python
import cv2
from pycoral.utils import edgetpu
from pycoral.adapters import common
from pycoral.adapters import detect
from PIL import Image

# TPU modelini yükle
interpreter = edgetpu.make_interpreter('honeycomb_detector_edgetpu.tflite')
interpreter.allocate_tensors()

def detect_honeycomb(image):
    # Görüntüyü hazırla
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_rgb)
    image_resized = image_pil.resize(common.input_size(interpreter), Image.ANTIALIAS)
    
    # Inference
    common.set_input(interpreter, image_resized)
    interpreter.invoke()
    
    # Sonuçları al
    objects = detect.get_objects(interpreter, threshold=0.5)
    return objects
```

## Gerekli Kütüphaneler ve Kurulum

### Python Kütüphaneleri
```bash
pip install ultralytics opencv-python numpy Pillow
pip install tensorflow-lite
pip install pycoral  # Coral TPU için
```

### Raspberry Pi Kurulumu
```bash
# Sistem güncellemesi
sudo apt update && sudo apt upgrade -y

# OpenCV kurulumu
sudo apt install python3-opencv

# Camera enable
sudo raspi-config
# -> Interface Options -> Camera -> Enable

# Edge TPU runtime (Coral için)
echo "deb https://packages.cloud.google.com/apt coral-edgetpu-stable main" | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo apt-key add -
sudo apt update
sudo apt install libedgetpu1-std
```

## Proje Zaman Çizelgesi

### Hafta 1-2: Veri Toplama
- [ ] Kovan görüntülerinin toplanması
- [ ] Annotation tool kurulumu
- [ ] Dataset hazırlama

### Hafta 3-4: Model Development
- [ ] YOLOv8 training setup
- [ ] Custom dataset training
- [ ] Model evaluation

### Hafta 5-6: Optimization
- [ ] Model quantization
- [ ] Raspberry Pi deployment
- [ ] Performance testing

### Hafta 7: Integration
- [ ] Hardware integration
- [ ] User interface
- [ ] Final testing

## Bütçe Tahmini

| Bileşen | Fiyat (USD) | Açıklama |
|---------|-------------|----------|
| Raspberry Pi 4 (4GB) | $75 | Ana işlem birimi |
| Pi Camera Module v2 | $25 | Görüntü yakalama |
| MicroSD Card (64GB) | $15 | Sistem storage |
| Power Supply | $10 | 5V 3A adaptör |
| Case + Kablolar | $20 | Koruma ve bağlantı |
| Google Coral USB (Opsiyonel) | $75 | AI hızlandırıcı |
| **Toplam (Temel)** | **$145** | - |
| **Toplam (Coral ile)** | **$220** | - |

## Sonuç

Bu proje, modern arıcılığa yapay zeka teknolojilerinin entegrasyonu için pratik bir yaklaşım sunmaktadır. Raspberry Pi 4 tabanlı sistem, maliyet-etkinlik dengesini koruyarak endüstriyel uygulamalara uygun performans sağlayacaktır. İlk fazda geleneksel yöntemlerle prototype geliştirilip, sonraki aşamalarda derin öğrenme optimizasyonları uygulanması risk yönetimi açısından optimal stratejidir.

### Başarı Kriterleri
- Sistem 7/24 çalışabilme kapasitesi
- Bal gözü tespitinde %90+ doğruluk
- Arıcı workflow'una minimum müdahale
- Ölçeklenebilir mimari tasarımı

### Gelecek Geliştirmeler
- Multi-kovan synchronization
- Cloud-based data analytics
- Mobile app integration
- Predictive maintenance algoritmaları

---

**Proje Sorumlusu**: [Zübeyir Tosun]  
**Başlangıç Tarihi**: [01.07.2025]  
**Versiyon**: 1.6

## **🚀 HEMEN BAŞLA - 172 FOTOĞRAFIN İLE OPENCV TEST**

### **Adım 1: Gerekli paketleri kur**
```bash
pip install opencv-python pandas matplotlib imutils
```

### **Adım 2: Hızlı test**
```bash
# Tek görüntü test et
python test_real_honeycomb_images.py

# Seçenek 1'i seç, sonucu göreceksin!
```

## **🎯 TEST SEÇENEKLERİ**

Script'i çalıştırdığında 5 seçenek göreceksin:

### **1. Tek Görüntü Test (Önerilen Başlangıç)**
- İlk fotoğrafınızı test eder
- Sonucu ekranda gösterir
- Hızlı feedback alırsın

### **2. İlk 10 Görüntü Test**
- İlk 10 fotoğrafla batch test
- İstatistik analizi yapar
- ~2-3 dakika sürer

### **3. Tüm 172 Görüntü Test**
- Tam dataset analizi
- Comprehensive sonuçlar
- ~15-20 dakika sürer

### **4. Farklı Algoritmalar Karşılaştır**
- 5 farklı detection ayarı test eder:
  - **default**: Standart ayarlar
  - **sensitive**: Daha hassas (küçük gözleri yakalar)
  - **strict**: Daha katı (sadece net gözleri yakalar)
  - **large_cells**: Büyük bal gözleri için optimize
  - **small_cells**: Küçük bal gözleri için optimize

### **5. Sonuç Analizi**
- Detaylı istatistikler
- Grafik çizimleri
- En iyi/kötü performans

## **📊 BEKLENEN SONUÇLAR**

### **İyi Sonuç (OpenCV Yeterli):**
```
✅ 15-30 bal gözü tespit edildi
✅ İşlem süresi: 0.5-2 saniye
✅ False positive az
✅ Çoğu görüntüde tutarlı sonuç
```

### **Kötü Sonuç (YOLOv8 Gerekli):**
```
❌ 0-5 bal gözü tespit edildi
❌ Çok fazla false positive
❌ Tutarsız sonuçlar
❌ Çoğu gözü kaçırıyor
```

## **💾 ÇIKTILAR**

Test sonrasında `test_results/` klasöründe bulacakların:

```
test_results/
├── processed_images/     # Detection sonuçlu görüntüler
├── statistics/          # JSON/CSV analiz dosyaları  
└── analysis_plots_*.png # Grafik analizleri
```

## **⚡ HEMEN ŞİMDİ YAP:**

```bash
<code_block_to_apply_changes_from>
```

## **🔍 SONRASINDA NE OLACAK?**

### **Eğer OpenCV İyi Çalışırsa:**
- ✅ Annotation gerekmez!
- ✅ Hemen Raspberry Pi alabilirsin
- ✅ 1-2 gün içinde proje tamamlanır
- ✅ Maliyet: ~$150 (sadece donanım)

### **Eğer OpenCV Yetersizse:**
- 🔄 YOLOv8'e geçeriz
- 📝 Annotation yapılacak (2-3 gün)
- 🤖 Model training (1-2 gün)
- 💰 Maliyet: aynı (time investment)

Hemen test etmeye başla ve sonuçları paylaş! İlk tek görüntü testinden ne çıktı?

# Proje Python Kod Dosyaları ve Amaçları

Bu bölümde, projede kullanılan ana Python dosyalarının işlevleri, hangi durumda kullanılacağı ve önemli kod bloklarının ne yaptığı özetlenmiştir.

## 1. Model Eğitim ve İyileştirme Scriptleri

### improve_accuracy.py
**Amaç:** Model doğruluğunu artırmak için veri analizi, augmentation, hyperparameter tuning, test-time augmentation, ensemble ve post-processing gibi adımları otomatikleştirir.

**Kritik Kod Blokları:**
```python
model = YOLO('yolov8n.pt')
model.train(
    data='honeycomb_dataset/dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    project='runs/detect',
    name='train_new'
)
```
**Açıklama:** Bu blok, YOLOv8 modelini verilen veri setiyle eğitir. Modelin eğitim parametreleri burada ayarlanır.

---

### advanced_training.py
**Amaç:** Daha büyük modellerle (YOLOv8s, YOLOv8m) eğitim, model karşılaştırma ve ensemble (birleşik model) scripti oluşturma.

**Kritik Kod Blokları:**
```python
model = YOLO('yolov8s.pt')
results = model.train(
    data='honeycomb_dataset/dataset.yaml',
    epochs=150,
    batch=16,
    imgsz=640,
    project='advanced_training_results',
    name='yolov8s_training'
)
```
**Açıklama:** YOLOv8s modeliyle eğitim başlatır. Daha büyük model kullanımı ile doğruluk artışı hedeflenir.

---

### quick_accuracy_boost.py
**Amaç:** Farklı threshold parametrelerini hızlıca dener, en iyi kombinasyonu bulur ve hızlı doğruluk artışı sağlar.

**Kritik Kod Blokları:**
```python
for conf in conf_thresholds:
    for iou in iou_thresholds:
        results_pred = model(img, conf=conf, iou=iou)
        detections = len(results_pred[0].boxes) if results_pred[0].boxes is not None else 0
        if detections > best_detections:
            best_detections = detections
            best_conf = conf
            best_iou = iou
```
**Açıklama:** Farklı confidence ve IoU değerleriyle inference yapar, en çok tespit edilen kombinasyonu bulur.

---

### immediate_improvements.py
**Amaç:** Görüntü boyutu optimizasyonu, kontrast artırma ve parametre denemeleriyle hızlı doğruluk artışı sağlar.

**Kritik Kod Blokları:**
```python
lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
l = clahe.apply(l)
enhanced = cv2.merge([l, a, b])
enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
```
**Açıklama:** Görüntülerin kontrastını artırarak modelin daha iyi tespit yapmasını sağlar.

---

### optimized_detector.py / optimized_honeycomb_detection.py
**Amaç:** Eğitilmiş modeli optimize edilmiş parametrelerle inference (tahmin) için kullanır.

**Kritik Kod Blokları:**
```python
results = self.model(processed_image, conf=self.OPTIMIZED_CONF, iou=self.OPTIMIZED_IOU)
```
**Açıklama:** Optimize edilmiş parametrelerle tespit işlemi yapar.

---

## 2. Annotation ve Dataset Hazırlama Scriptleri

### simple_annotator.py
**Amaç:** Görüntüleri hızlıca elle etiketlemek için basit bir arayüz/script.

**Kritik Kod Blokları:**
```python
cv2.setMouseCallback("Annotator", mouse_callback)
```
**Açıklama:** Kullanıcı fare ile kutu çizerek annotation yapar, sonuçlar .txt dosyasına kaydedilir.

---

### json_to_yolo_converter.py
**Amaç:** JSON formatındaki annotation’ları YOLO formatına çevirir.

**Kritik Kod Blokları:**
```python
for shape in data['shapes']:
    # ... koordinatları YOLO formatına çevir ve .txt'ye yaz
```
**Açıklama:** Farklı formatlardaki etiketleri YOLO formatına dönüştürür.

---

### yolo_dataset_preparation.py
**Amaç:** Veri setini eğitim/validasyon/test olarak böler, dosya kopyalama ve organizasyon işlemlerini yapar.

**Kritik Kod Blokları:**
```python
train_files, val_files = train_test_split(all_files, test_size=0.2)
```
**Açıklama:** Veri setini eğitim ve validasyon olarak böler.

---

## 3. Model Test ve Analiz Scriptleri

### visual_validation.py
**Amaç:** Modelin tahminlerini görsel olarak analiz eder, karşılaştırma ve hata analizi yapar.

**Kritik Kod Blokları:**
```python
annotated = results[0].plot()
cv2.imwrite('sonuc.jpg', annotated)
```
**Açıklama:** Modelin tespitlerini görsel olarak kaydeder ve analiz eder.

---

### model_validation.py
**Amaç:** Modelin doğruluk, precision, recall gibi metriklerini hesaplar ve raporlar.

**Kritik Kod Blokları:**
```python
precision = true_positives / (true_positives + false_positives)
recall = true_positives / (true_positives + false_negatives)
```
**Açıklama:** Modelin performansını sayısal olarak değerlendirir.

---

### threshold_optimizer.py
**Amaç:** Farklı confidence ve IoU threshold değerleri için modelin doğruluğunu optimize eder.

**Kritik Kod Blokları:**
```python
for conf in conf_range:
    for iou in iou_range:
        # ... metrikleri hesapla ve en iyisini bul
```
**Açıklama:** En iyi threshold değerlerini bulur.

---

## 4. Diğer Yardımcı Scriptler

### image_selector.py
**Amaç:** Belirli kriterlere göre görüntü seçimi yapar (ör. en zor, en kolay, en çok hata yapılan).

**Kritik Kod Blokları:**
```python
selected = sorted(images, key=lambda x: x['score'], reverse=True)[:n]
```
**Açıklama:** Belirli bir kritere göre en iyi veya en kötü görüntüleri seçer.

---

### opencv_honeycomb_detector.py
**Amaç:** OpenCV tabanlı klasik görüntü işleme ile bal gözü tespiti yapar (derin öğrenme olmadan).

**Kritik Kod Blokları:**
```python
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
```
**Açıklama:** Klasik görüntü işleme ile bal gözü konturlarını bulur.

---

# Sonuç ve Kullanım Önerisi

- Model eğitimi ve iyileştirme için:  `improve_accuracy.py`, `advanced_training.py`
- Hızlı parametre denemesi için:  `quick_accuracy_boost.py`, `immediate_improvements.py`
- Annotation ve dataset hazırlığı için:  `simple_annotator.py`, `yolo_dataset_preparation.py`, `json_to_yolo_converter.py`
- Modeli test etmek ve analiz etmek için:  `visual_validation.py`, `model_validation.py`, `threshold_optimizer.py`
- Inference (tahmin) yapmak için:  `optimized_detector.py`, `optimized_honeycomb_detection.py`
- Klasik yöntemle hızlı test için:  `opencv_honeycomb_detector.py`

Her dosyanın içinde, yukarıda referans verilen kod blokları, ilgili işlemin temelini oluşturur ve projenin farklı aşamalarında kullanılır. Detaylı kod veya ek açıklama istersen, dosya adını belirtmen yeterli!