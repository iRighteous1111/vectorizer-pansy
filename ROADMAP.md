# Lokal Vectorizer AI — Yol Haritası

Dec 3, 2026 · @Eren

## 0. Karar: Sıfırdan mı, fork mu?

**Cevap: İkisi de değil — hibrit.** Tek bir repoyu fork'layıp üstüne yama yapmak da, her şeyi sıfırdan yazmak da yanlış.

- **Sıfırdan yazmak:** Kontur çıkarma, renk kümeleme, Bezier fitting gibi çözülmüş problemleri yeniden yazmak aylar yer. Kalite farkı orada değil.
- **Tek repo fork'lamak:** Açık kaynak araçlar (VTracer, Potrace vb.) "piksel → eğri" yapar ama vectorizer.ai'ı farklı kılan şeyler onlarda yok: AI ile girdi temizliği, tam şekil (daire/elips/dikdörtgen) oturtma, temiz köşeler, sub-pixel hassasiyet, paylaşılan sınırlar (boşluksuz şekiller).
- **Doğru yol:** Sağlam, MIT/Apache-2.0 lisanslı motorları **ortak bir `VectorizerEngine` arayüzü ve ara temsil (Vector IR: şekiller, yollar, primitive tipleri, renkler, opsiyonel topoloji)** arkasında topla. VTracer'ın piksel-ızgara iç yapısına yama yapmak yerine, VTracer ve Open Vectorizer bu arayüzde baseline/referans motor olarak durur (VTracer fotoğraf gibi hedef dışı girdilerde yedek motor olarak da kalır); kendi sub-pixel geometri + Vector Graph motorumuzu yanına temizce yazarız.

### Temel alınacak projeler

| Proje | Lisans | Ne için | Not |
| --- | --- | --- | --- |
| **VTracer 1.0** (visioncortex) | MIT / Apache-2.0 | Baseline + fotoğraf yedeği (fallback) | Rust; segmentasyon, curve fitting, renk ve çıktı aşamaları takılabilir. Mosaic (cutout) modu boşluksuz sınır üretiyor. `VectorizerEngine` arkasında baseline ve fotoğraf yedeği olarak durur; piksel-ızgara çekirdeğine yama yapmayız. |
| **Open Vectorizer** (vardirhq) | MIT | Fikir + kod kaynağı + baseline | Rust. Anti-aliased pikselleri "kapsama ölçümü" olarak işliyor, sub-pixel kontur, köşe tespiti, daire/elips/dikdörtgen hipotezleri, adayları yeniden rasterize edip puanlama. Tam istediğimiz felsefe. Genç ve küçük proje → kodu oku, fikirleri al, körü körüne bağımlı olma. |
| **Potrace** | **GPL** | Sadece referans/karşılaştırma | Ticari/kapalı ürün düşünüyorsan koduna dokunma. |
| **DiffVG** | Apache-2.0 | Sadece opsiyonel araştırma kıyası | Windows/CUDA derleme ve bakım yükü yüksek; üretimdeki ince ayar Rust içinde yapılır. DiffVG yalnızca çevrimdışı araştırma karşılaştırması için opsiyonel bırakılır. |
| **StarVector / OmniSVG** | model lisanslarını kontrol et | Ana motor DEĞİL | LLM tabanlı SVG üreticiler. Semantik olarak güzel ama piksel-hassas değil, yavaş, ağır GPU ister. En fazla ileride "ikon modu" deneyi. |

> **Ajanlara kural:** Her bağımlılığı eklemeden önce lisansını `LICENSES.md`'ye yaz. GPL kod ana repoya girmez.

## 1. vectorizer.ai'ı iyi yapan şeyler (hedef özellik listesi)

Kendi açıklamalarına göre derin öğrenme ağları + klasik algoritmaların birleşimi. Bizim kopyalamamız gereken *davranışlar*:

1. **Girdi temizliği (AI):** JPEG artefaktı, bulanıklık, düşük çözünürlük, gürültü temizlenir → "temiz piksel" elde edilir.
2. **Sub-pixel hassasiyet:** Kenarlar piksel ızgarasına değil gerçek konuma oturur (anti-aliasing bilgi olarak kullanılır).
3. **Tam şekil oturtma:** Daire gerçekten `<circle>`/tek elips yayı olur, düz kenar tek çizgi olur.
4. **Temiz köşeler:** Keskin köşe keskin kalır, yumuşak eğri yumuşak kalır; aradaki geçiş doğru tespit edilir.
5. **Teğet eşleme & eğri düzgünleştirme (fairing):** Segmentler G1/G2 süreklilikle birleşir, dalgalanma olmaz.
6. **Vektör graf (topoloji):** Komşu şekiller ortak sınırı paylaşır → aralarda kıl payı boşluk/çakışma yok.
7. **Az düğüm:** Aynı doğrulukta en sade geometri.
8. **Çoklu çıktı:** SVG, PDF, EPS, DXF + temizlenmiş PNG.

## 2. Mimari (pipeline)

```
Girdi (PNG/JPG/WEBP)
  │
  ├─[A] AI Ön İşleme         (Python→ONNX, GPU opsiyonel)
  │     • temiz girdi baypası (yüksek çözünürlük, PNG, az renkse atla)
  │     • artefakt/gürültü temizleme
  │     • 2x/4x süper çözünürlük (çizim/grafik odaklı hafif model)
  │     • palet tahmini (kaç renk, hangi renkler)
  │
  ├─[B] AI Yapı Tahmini       (kendi eğiteceğimiz küçük CNN/U-Net)
  │     • temiz segmentasyon haritası (renk bölgeleri)
  │     • kenar olasılık haritası (sub-pixel)
  │     • köşe heatmap'i
  │     • (sonra) gradyan bölgeleri, stroke/çizgi maskesi
  │
  ├─[VectorizerEngine Arayüzü → Ortak Vector IR]
  │     (Kendi Motorumuz: [C] Topoloji + [D] Geometri | Yedek/Baseline: VTracer, Open Vectorizer)
  │     │
  │     ├─[C] Topoloji (Vector Graph)  (Rust)
  │     │     • bölge sınırlarını ortak kenarlar olarak çıkar
  │     │     • düğümler = 3+ bölgenin buluştuğu noktalar + köşeler
  │     │
  │     └─[D] Geometri Oturtma       (Rust)
  │           • her kenar için hipotez: çizgi / yay / elips yayı / kübik Bezier
  │           • tüm kontur için: daire / elips / (yuvarlatılmış) dikdörtgen / poligon
  │           • teğet eşleme, fairing
  │           • model seçimi: en sade + hata eşiği altında olan aday
  │     ──► Çıktı: Ortak Vector IR (şekiller, yollar, primitive tipleri, renkler)
  │
  ├─[E] Optimizasyon           (Rust — Levenberg–Marquardt / koordinat inişi)
  │     • kapsama puanlayıcısı ile parametre ince ayarı (gerekirse sınır türevleri; DiffVG opsiyonel araştırma)
  │     • gereksiz düğüm sil, yakın renkleri birleştir
  │
  └─[F] Çıktı (Ortak IR'dan)   SVG (primitive'li), PDF, EPS, DXF, temiz PNG
```

**Neden ortak Vector IR?**
1. AI ön işleme (`[A]`), optimizasyon (`[E]`) ve SVG/PDF/EPS/DXF exporter'ları (`[F]`) her motor için ayrı ayrı yazılmaz, tek ortak katman olur.
2. Benchmark yalnızca piksel hatasını değil, yapısal metrikleri de ("daireyi daire olarak buldu mu") tüm motorlar için eşit ölçer.
3. VTracer, fotoğraf gibi özel geometri motorumuzun hedeflemediği girdilerde yedek motor olarak sistemde kalır.

**Teknoloji:** Çekirdek **Rust** (VTracer/Open Vectorizer ile uyumlu, hızlı, tek binary). ML eğitimi **Python/PyTorch**, modeller **ONNX**'e export edilip Rust'ta `ort` ile çalıştırılır. Arayüz: CLI + lokal web UI (Axum + basit frontend) veya Tauri masaüstü uygulaması. Python binding (pyo3) bonus.

**Donanım hedefi:** CPU'da çalışmalı (yavaş ama çalışmalı), NVIDIA GPU varsa hızlansın. Modeller küçük tutulmalı (<100 MB).

## 3. Asıl gizli silah: Sentetik veri

vectorizer.ai'ın en büyük avantajı kendi özel veri seti. Bizim çözümümüz: **veriyi kendimiz üretiriz, sonsuz ve bedava.**

1. Açık lisanslı SVG koleksiyonlarını topla (ör. açık ikon setleri, SVG-Stack / MMSVG gibi araştırma veri setleri — her birinin lisansını kontrol et) + **prosedürel rastgele SVG üretici** yaz (rastgele daireler, poligonlar, logolar benzeri kompozisyonlar; tipografi örnekleri için **OFL lisanslı fontlar**, ör. Google Fonts OFL fontları kullan ve `LICENSES.md`'ye kaydet).
2. Her SVG'yi rasterize et → **degradasyon** uygula: küçültme, bulanıklık, JPEG sıkıştırma (farklı kalite), gürültü, renk kayması, hafif döndürme/perspektif, tarama efekti.
3. Hedefler SVG'den birebir türetilir: temiz segmentasyon, sub-pixel kenar haritası, köşe noktaları, şekil tipleri (bu bir daire mi?), gradyan maskeleri.
4. Böylece \[A\] ve \[B\] modelleri **mükemmel etiketli** milyonlarca örnekle eğitilir.

> **Önemli (Veri Sızıntısı & Telif):**
> - Faz 3/4 eğitim verisinin üreticisi ve seed'leri, Faz 0 sentetik benchmark setinin üreticisinden ve seed'lerinden **kesin olarak ayrı** tutulur; aksi halde veri sızıntısı nedeniyle benchmark skorları yalan söyler.
> - vectorizer.ai'ın çıktılarını eğitim verisi olarak kullanma (kullanım şartlarına aykırı olabilir). Onu sadece göz ile kalite referansı olarak kullan.

## 4. Fazlar

Her faz sonunda çalışan bir ürün olmalı. Ajanlara faz faz ver, her fazın **kabul kriteri** geçmeden sonrakine geçme.

### Faz 0 — Altyapı ve Benchmark (1 hafta)

- Monorepo kur: `core/` (Rust), `ml/` (Python), `bench/`, `ui/`, `data/`.
- **İki katmanlı benchmark seti:**
  - **Sentetik Altın Set (30–50 SVG, ilk günden otomatik):** Bilinen tam şekiller (daire, yuvarlatılmış dikdörtgen, yıldız, iç içe şekiller), OFL fontlu tipografi, anti-aliased ve JPEG bozulmuş versiyonlar. Hızlı geri bildirim, yapısal doğruluk ve kapsama renk uzayı varsayımı testi için kullanılır. Üreticisi ve seed'leri Faz 3/4 eğitim üreticisinden kesin ayrıdır.
  - **Gerçek Görsel Seti (başlangıç 20–30 açık lisanslı CC0/MIT → zamanla 100–200):** Logo, ikon, düz illüstrasyon, metin/wordmark (OFL fontlu), el çizimi, düşük çözünürlüklü JPEG, pixel-art, foto (kontrol). **Merge kapısı gerçek settir** (sentetik set motorun kendi üreticisine ezberleme riskine karşı sadece hızlı geri bildirim içindir).
- **Metrik aracı:** Vector IR üzerinden üretilen SVG'yi `resvg` ile tekrar rasterize et → kaynakla karşılaştır. Raster metrikler: ortalama kapsama hatası, SSIM, kenar F-skoru, dosya boyutu, süre. **Yapısal metrikler (Vector IR):** düğüm sayısı, path sayısı, primitive doğruluğu (daire/elips/dikdörtgen bulma oranı), köşe doğruluğu.
- HTML rapor: kaynak | bizim çıktı | VTracer | Potrace yan yana + fark haritası (gerçek set ve sentetik set ayrı raporlanır).
- ✅ *Kabul:* `bench run` komutu tek seferde iki seti de işleyip HTML rapor üretiyor.

### Faz 1 — Baseline (1 hafta)

- Ortak `VectorizerEngine` trait'ini, **Vector IR** veri modelini ve ortak SVG exporter'ı tanımla.
- VTracer 1.0'ı (baseline + fotoğraf yedeği) ve Open Vectorizer'ı `VectorizerEngine` arkasına bağla; CLI ve basit web UI üzerinden çalıştır.
- ✅ *Kabul:* Benchmark'ta (gerçek + sentetik set) VTracer ve Open Vectorizer baseline skorları kayıtlı. Bundan sonraki her değişiklik bu skorlarla kıyaslanacak.

### Faz 2 — Klasik Geometri Kalitesi (3–4 hafta) ⭐ en büyük kalite sıçraması

AI'sız ama vectorizer.ai seviyesine en çok yaklaştıran faz.

- **Sub-pixel kontur & kapsama renk uzayı:** Anti-aliased pikselleri kapsama oranı olarak kullan, 0.5 isoline'dan kontur çıkar (Open Vectorizer yaklaşımı). Çoğu rasterizer (tarayıcılar, Illustrator, `resvg`) karışımı gamma-encoded sRGB'de doğrusal yaptığı için **kapsama hesabı sRGB doğrusal karışım** varsayımıyla çözülür (Oklab'da çözülen kapsama kenarları ~0.5 px kaydırabilir). Sentetik Altın Set üzerinde en düşük hatalı renk uzayı varsayımı ölçülerek doğrulanır.
- **Palet (Oklab):** Renk kümeleme ve "bu iki renk aynı mı" kararı için **Oklab** kullan; paleti sadece bölge içi piksellerden çıkar (kenar pikselleri ara renk üretip paleti kirletmesin).
- **Vector Graph:** Bölgeler arasında ortak kenar yapısı; her kenar bir kez fit edilir, iki komşu bölge aynı eğriyi kullanır → boşluk sıfır.
- **Köşe tespiti:** Eğrilik + açı tabanlı; çok ölçekli.
- **Primitive fitting:** çizgi, dairesel yay, elips yayı, kübik Bezier; tam konturda daire/elips/dikdörtgen/yuvarlatılmış dikdörtgen tespiti.
- **Model seçimi:** Her aday rasterize edilip puanlanır; hata eşiği altındaki **en sade** aday seçilir (MDL/BIC benzeri ceza).
- **Teğet eşleme + fairing:** Köşe olmayan birleşimlerde G1 süreklilik zorunlu.
- **Rust içi parametre optimizasyonu:** Kapsama puanlayıcısı üzerinden Levenberg–Marquardt veya koordinat inişi ile düğüm/eğri ince ayarı (DiffVG bağımlılığı olmadan).
- **Simetri/hizalama (bonus):** Neredeyse yatay/dikey çizgileri düzelt, neredeyse eşit yarıçapları eşitle.
- ✅ *Kabul:* Gerçek sette (özellikle logo/ikon kategorisinde) kapsama hatası ve düğüm sayısında baseline'ı açık farkla geçiyor; daireler `<circle>`/`<ellipse>` olarak çıkıyor; şekiller arasında görünür boşluk yok.

### Faz 3 — AI Ön İşleme (3 hafta)

- **Temiz girdi baypası:** Girdi zaten temizse (yüksek çözünürlük, PNG, az renk, düşük artefakt) ön işleme atlanır; gereksiz upscale temiz girdiyi bozmaz.
- Önce hafif çizim/grafik modeliyle başla: Fotoğrafik Real-ESRGAN düz logolarda sahte doku ve halo ürettiği için illüstrasyon/animasyon odaklı hafif bir modeli (ör. Real-ESRGAN reposundan `realesr-animevideov3` — BSD-3; `SPAN` vb. alternatiflerin ağırlık lisansları `LICENSES.md`'ye eklenmeden önce doğrulanır) ONNX'e çevir.
- Sonra **kendi modelini** eğit (Bölüm 3'teki sentetik veriyle — benchmark seed'lerinden ayrı): girdi = bozuk raster, çıktı = temiz, keskin, düz renkli raster. Düz renkli grafiklere özel eğitildiği için genel amaçlı upscaler'lardan çok daha iyi olur.
- Palet tahmini: kaç renk olduğunu ve renk merkezlerini tahmin eden küçük başlık (k-means'in yanlış renk sayısı seçme problemini çözer).
- ✅ *Kabul:* Düşük çözünürlüklü JPEG kategorisinde gerçek sette belirgin iyileşme; temiz girdilerde (baypas sayesinde) kalite düşmüyor.

### Faz 4 — AI Yapı Tahmini (4–6 hafta)

- Çok başlıklı U-Net (veya küçük ViT): segmentasyon + sub-pixel kenar + köşe heatmap + şekil tipi ipuçları.
- Çıktıları Faz 2 geometri motoruna **ipucu** olarak ver (köşe adayları, hangi kenarın düz/yay olduğu). AI karar vermez, klasik algoritma son sözü söyler → kararlılık.
- Patch tabanlı çalış (büyük görseller için), kenarlarda birleştirme.
- ✅ *Kabul:* Köşe tespiti F-skoru ve genel gerçek benchmark skoru Faz 3'ün üstünde; çıktılar "elle çizilmiş gibi" temiz.

### Faz 5 — İleri Özellikler (sürekli)

- **Gradyan tespiti:** Bantlar yerine `<linearGradient>`/`<radialGradient>`.
- **Stroke tespiti:** İnce çizgileri dolu şekil yerine `stroke` olarak çıkar (çizim/line-art için).
- **Pixel-art modu:** Piksel kareleri birebir koru.
- **Stacked vs cutout** seçeneği (üst üste dizilmiş şekiller vs yan yana parçalar).
- **İleri ince ayar & araştırma kıyası:** Rust içinde kenar örneklemeyle kapsamanın sınır parametrelerine göre türevini hesaplayıp gradyan tabanlı ince ayar; DiffVG yalnızca opsiyonel çevrimdışı araştırma kıyası olarak kalır.
- **Çıktı formatları:** PDF, EPS, DXF (kesim/nakış makineleri için önemli) — ortak Vector IR üzerinden tüm motorlar için.
- **Deneysel:** StarVector/OmniSVG'yi "ikon semantik modu" olarak değerlendirme.

### Faz 6 — Ürünleştirme (2 hafta)

- Tek binary CLI + lokal web UI (sürükle-bırak, canlı ayar, önce/sonra kaydırıcı, düğüm düzenleme önizlemesi).
- Ayar profilleri: Logo, İkon, İllüstrasyon, Line-art, Pixel-art, Foto.
- Batch işleme, klasör izleme.
- Paketleme: Windows/macOS/Linux; GPU yoksa CPU fallback.

## 5. Ajanlara görev dağılımı

| Ajan | Sorumluluk | Fazlar |
| --- | --- | --- |
| **Bench ajanı** | Benchmark seti, metrikler, HTML rapor, regresyon takibi | 0, sürekli |
| **Geometri ajanı** (Rust) | Kontur, vector graph, köşe, primitive fitting, fairing | 1, 2, 5 |
| **Veri ajanı** (Python) | SVG toplama, prosedürel üretici, degradasyon pipeline'ı, lisans kaydı | 3, 4 |
| **ML ajanı** (PyTorch) | Model eğitimi, ONNX export, boyut/hız optimizasyonu | 3, 4 |
| **Entegrasyon ajanı** | ONNX'i Rust'a bağlama, CLI, UI, paketleme | 1, 3, 6 |
| **Reviewer ajanı** | Her PR'da bench çalıştırır, skor düştüyse reddeder | sürekli |

**Ajanlar için genel kurallar:**

1. Her PR benchmark'ı çalıştırır; **merge kapısı gerçek görsel setidir** — gerçek sette skor düşerse merge yok (sentetik set hızlı geri bildirim içindir).
2. Benchmark sentetik üreticisi ve seed'leri eğitim üreticisinden kesin ayrı tutulur (veri sızıntısı yasak); tipografi örneklerinde OFL lisanslı fontlar kullanılır.
3. Her algoritma birim testli; sentetik şekiller (bilinen daire, kare) ile doğrulanır.
4. GPL kod yok; her bağımlılık (fontlar ve model ağırlıkları dahil) `LICENSES.md`'de.
5. Parametreler sabit kodlanmaz, config dosyasında durur.
6. Görsel çıktı her zaman fark haritasıyla raporlanır — "bence güzel oldu" kabul değil.

## 6. Gerçekçi beklenti

- **Faz 2 sonunda (\~1.5 ay):** Temiz logo/ikonlarda vectorizer.ai'a çok yakın kalite. Açık kaynak alternatiflerin hepsinden iyi.
- **Faz 4 sonunda (\~3–4 ay):** Bozuk/düşük kaliteli girdilerde de güçlü. vectorizer.ai'ın kalan farkı genelde kenar durumlarda (karmaşık illüstrasyon, gradyan, yazı).
- vectorizer.ai ekibinin alanda 15 yıllık birikimi var; birebir yakalamak uzun soluklu iş. Ama **logo/ikon odaklı** dar bir alanda onu yakalamak bu planla gerçekçi.

**Öncelik sırası (sıkışırsan):** Faz 0 → Faz 2 → Faz 3. Kalitenin %70'i geometri motorundan gelir; AI, kötü girdiyi kurtarmak içindir.
