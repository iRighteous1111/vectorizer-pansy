# Lokal Vectorizer AI

Yerel olarak çalışan, yüksek kaliteli **Raster → Vector (SVG)** dönüştürme motoru, benchmark altyapısı ve yerel web arayüzü.

> **Durum:** Faz 0 (Benchmark & Vector IR) + Faz 1 (VTracer 1.0 & Open Vectorizer Baseline + Yerel Web UI) tamamlandı. Yol haritası için [ROADMAP.md](ROADMAP.md) dosyasına bakın.

## Mimari

```text
Girdi (PNG / JPG / WEBP)
  │
  ├─[Faz 3] AI Ön İşleme (planlı — ONNX)
  ├─[Faz 4] AI Yapı Tahmini (planlı — ONNX)
  │
  ├─[VectorizerEngine Trait → Ortak Vector IR]
  │     ├── Open Vectorizer (MIT)          → sub-pixel kapsama + primitive (circle/ellipse/rect)
  │     ├── VTracer 1.0 (MIT/Apache-2.0)   → stacked & cutout/mosaic (fotoğraf yedeği dahil)
  │     └── [Faz 2] Özel Geometri Motoru   → paylaşılan kenarlı Vector Graph + Oklab/sRGB
  │
  └─[Ortak Exporter] → SVG (primitive korumalı)
```

## Hızlı Başlangıç

### 1. Testler
```bash
cargo test --workspace
```

### 2. Yerel Web Arayüzünü Başlat (GUI)
```bash
cargo run --release -p vectorizer-app -- serve --port 3000
```
Tarayıcıdan `http://127.0.0.1:3000` adresini açın; görsel sürükleyip bırakın (veya `Ctrl+V` ile yapıştırın), motor/parametre ayarlarını değiştirin, **Önce/Sonra kaydırıcı** ve **Tüm Motorları Kıyasla** görünümüyle sonucu anında inceleyip `.svg` indirin.

### 3. CLI ile Tek Dosya Vektörleştirme
```bash
cargo run --release -p vectorizer-app -- vectorize data/real/fluent_rocket.png -o out.svg --engine open_vectorizer --profile logo
```

### 4. Benchmark Çalıştırma (İki Katmanlı)
```bash
cargo run --release -p bench -- generate-synthetic
cargo run --release -p bench -- run --save-baseline bench/baselines/faz1_baseline.json
```
Rapor `bench/out/report.html` ve `bench/out/results.json` olarak üretilir.

## Benchmark & Merge Kapısı Kuralı
- **Gerçek Görsel Seti (`data/real/`) — Merge Kapısı:** Açık lisanslı (MIT / ISC / CC0) gerçek ikon, logo, illüstrasyon ve düşük çözünürlüklü JPEG örnekleri. Gerçek sette skor düşüren değişiklikler merge edilmez.
- **Sentetik Altın Set (`data/synthetic/`) — Hızlı Geri Bildirim:** Yapısal primitive doğruluğu (`<circle>`, `<ellipse>`, `<rect>`) ve hızlı regresyon testi içindir. Seed ve üretici `ml/` eğitim setinden kesin olarak izoledir.

## Lisans
Bu proje `MIT OR Apache-2.0` ile lisanslanmıştır ([LICENSE](LICENSE)). Tüm bağımlılıklar ve kaynak varlıkların SPDX lisans kayıtları [LICENSES.md](LICENSES.md) dosyasındadır (GPL kod kabul edilmez).
