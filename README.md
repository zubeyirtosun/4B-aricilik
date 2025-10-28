# 4B Arıcılık - Bal Gözü Tespit Projesi

YOLOv8 kullanarak bal peteği görüntülerinde bal gözü tespiti yapan yapay zeka projesi.

## Proje Hakkında

Bu proje, arıcılıkta bal peteği analizi için yapay zeka tabanlı bir tespit sistemi geliştirmeyi amaçlamaktadır. YOLOv8 modeli kullanılarak bal gözlerinin otomatik tespiti yapılmaktadır.

## Özellikler

- YOLOv8 tabanlı bal gözü tespiti
- Çoklu model karşılaştırması (nano, small, medium)
- Otomatik etiketleme araçları
- Görsel doğrulama sistemleri
- Model optimizasyon araçları

## Kurulum

```bash
# Gerekli paketleri yükleyin
pip install ultralytics opencv-python numpy matplotlib

# Projeyi klonlayın
git clone https://github.com/zubeyirtosun/4B-aricilik.git
cd 4B-aricilik
```

## Kullanım

### Model Eğitimi
```bash
python yolo_training.py
```

### Tespit Yapma
```bash
python improved_honeycomb_detector.py
```

### Model Doğrulama
```bash
python model_validation.py
```

## Proje Yapısı

- `*.py` - Python kaynak kodları
- `*.md` - Proje raporları ve dokümanlar
- Model eğitim ve tespit scriptleri

## Raporlar

Proje ile ilgili detaylı raporlar için şu dosyalara bakabilirsiniz:
- `FINAL_PROJE_RAPORU.md`
- `BAL_GOZU_TESPIT_RAPORU.md`
- `MODEL_GELISTIRME_REHBERI.md`

## Not

Bu repository kaynak kodları içermektedir. Dataset ve model ağırlıkları boyut kısıtlamaları nedeniyle dahil edilmemiştir.
