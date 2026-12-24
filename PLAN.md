# Paralel çalışma planı

Bu dosya iki kişinin (ve ajanlarının) aynı anda, birbirinin dosyasına dokunmadan çalışması için.
Uzun vadeli hedefler [ROADMAP.md](ROADMAP.md) içinde; ikisi çelişirse **bu dosya geçerlidir**.

## Proje ne yapıyor

PNG/JPG/WEBP görseli bilgisayarda, internetsiz olarak temiz SVG/PDF/DXF'e çevirir. Rust ile yazıldı,
arayüz tek HTML dosyası. Hedef kalite vectorizer.ai: önce köşeler bulunur, sonra aralarına düz çizgi,
yay ve eğri çekilir.

Öncelik sırası: **doğruluk > temiz çizgi > az düğüm > hız.** Hiçbir detay kaybolmamalı. Ayarlar tek
bir görsele göre yapılmaz, her tür görselde doğru olmalıdır.

```
görsel ─► prepare (yavaş: 10-60 sn) ─► Prepared ─► draw (hızlı: ~1 sn) ─► VectorDocument ─► SVG/PDF/DXF
           mürekkepler, bölgeler,       bellekte      köşeler, simetri,       core/ir          core/svg-export
           kesin kenarlar               saklanır      tekrarlar, düzenlemeler
```

## Kim neye dokunur

| | **A: Motor** | **B: Uygulama** |
| --- | --- | --- |
| Klasörler | `core/geom`, `core/engines`, `core/preprocess`, `core/ir`, `bench`, `ml`, `models` | `app`, `ui`, `core/svg-export`, `README.md`, `start.bat`, `.github` |
| Dal | `feat/contour-engine` | `feat/app` (`feat/contour-engine` üzerinden açılır) |

- Diğer tarafın klasöründe değişiklik yapma. Gerekiyorsa bu dosyanın altındaki **İstekler** bölümüne yaz.
- `Cargo.toml` / `Cargo.lock`: yeni bağımlılık ayrı ve küçük bir commit olsun. Lisansı `LICENSES.md`'ye
  yazılır, GPL kod girmez.

## Ortak sözleşme (iki tarafın buluştuğu yer)

Bunları yalnızca A değiştirir; değişiklik ayrı commit olur ve başlığında `contract:` geçer.

**Rust**
- `engines::prepare_with_progress(&RasterImage, &EngineConfig, progress) -> Prepared`
- `Prepared::draw(&EngineConfig) -> VectorDocument`
- `ir`: `VectorDocument`, `Shape`, `ContourInfo`, `ContourCorner`, `Edit`, `Relation`, `EngineConfig`

**HTTP** (B'nin alanı, veri yapıları `core/ir`'den gelir)
- `POST /api/jobs/vectorize` `{image_base64, config}` → `{job_id}`
- `GET /api/jobs/{id}` → `{status: running|done|error, stage, percent, result, error}`
- `POST /api/export` `{image_base64, config, format: svg|pdf|dxf}` → dosya
- `result`: `width, height, svg, svg_bytes, runtime_ms, stats, contours[]`
- `contours[]`: `{id, d, fitted, axes: [[x0,y0,x1,y1]], turn, group, corners: [{x, y, sharp, radius}]}`

**`config` içindeki düzenleme alanları**
- `symmetry`, `repeats`, `preserve_primitives`, `strip_background`: açık/kapalı
- `corner_mode`: `auto | sharp | round`, `corner_sharpness`: 0..1, `corner_radius`: çarpan
- `edits[]`:
  - `{kind: "corner", contour, x, y, sharp}`: tekrar eden ve simetrik köşeler birlikte değişir
  - `{kind: "unlink", contour, relation: "symmetry" | "repeat" | "shape"}`
  - `{kind: "region", id, color}`: `color: null` bölgeyi siler, `id` SVG'deki şekil kimliğidir (`vg_12`, `background`)

## Durum

Bitti: prepare/draw ayrımı, düz grafik (logo, yazı, etiket) yolu, köşe öncelikli çizim, simetri ve
tekrar bulma, düzenleme API'si ve bellekte saklama, yeni arayüz (Result, Split, Inspect, Corners,
Shapes, Symmetry, Repeats, Regions).

### A: Motor işleri

Bitti: soluk konturların kopması ve yanlış renge dönmesi, siyah/beyaz kırıntılar, birbirine çok yakın iki
düz rengin (çıkartma beyazı ile kırık beyaz zemin) birleşmesi, büyük alanların kendi rengini alması,
gürültülü kenarlarda fazla düğüm, deneme anahtarları ve kullanılmayan yapı ağının silinmesi
(yalnızca tanı çıktısı veren `VZ_DEBUG` kaldı).

Kalan:
1. Genel yolda (çizgi film, fotoğraf) harflerin iç köşeleri, ör. "k", hâlâ yuvarlanabiliyor.
2. Çok ince ve sık çizgiler (gitar telleri, sap parçaları) parçalı çıkabiliyor.
3. Düşük çözünürlüklü ve bozuk JPEG'lerde kalan fazla düğüm (ör. `fluent_rocket_lowres_q35`: 480 düğüm).
4. Eski çizici (`fit.rs`, `optimize.rs`) yalnızca piksel art ve tam paletli görsellerde kullanılıyor; bunlar da
   yeni çiziciye geçince silinecek.

Son ölçüm (`bench`, önceki sürüm → şimdi): kapsama hatası gerçek 0.0037 → 0.0029, sentetik 0.0016 → 0.0011;
şekil tanıma 0.584 → 0.618; ortalama düğüm gerçek 46 → 84, sentetik 17 → 20.

### B: Uygulama işleri (bu sırayla)
1. **Arayüzü gerçek görsellerle sına:** logo, yazılı etiket, çizgi film, fotoğraf, saydam PNG, piksel art,
   çok küçük ve çok büyük görsel. Bulunan arayüz hatalarını düzelt.
2. **Büyük sonuçlarda akıcılık:** fotoğraflar 15-20 bin şekil ve 200 binden fazla düğüm üretebiliyor.
   Kaydırma, yakınlaştırma, Inspect merceği ve Regions seçimi takılmamalı.
3. **Düğüm görünümü:** sığdırılmış görünümde düğümler yazıyı kapatıyor; uzaktan seyrek ve küçük,
   yaklaşınca tam görünsün. Split'te hiçbir zaman özgün fotoğraf gösterilmez.
4. **API:** her düzenlemede görseli yeniden göndermek yerine bir kez yükleyip kimlikle kullan. Yeni görsel
   gelince eski işin sonucu yok sayılsın, hatalar anlaşılır yazılsın. Uç noktalara test ekle.
5. **Düzenleme rahatlığı:** ileri al (Ctrl+Y), klavye ile sekme geçişi, birden çok bölge seçme, aynı
   renkteki bölgeleri birlikte seçme.
6. **Dışa aktarma:** PDF ve DXF'in delikli şekil, çizgi (stroke), elips ve düzenlenmiş sonuçta SVG ile aynı
   göründüğünü sına. DXF dosyaları gereğinden büyük (örnek etikette SVG 165 KB, DXF 816 KB). EPS ve
   saydam PNG çıktısı ekle.
7. **Çalıştırma:** 3000 portu doluysa anlaşılır mesaj ya da boş porta geçme. README ve ekran görüntüleri
   yeni arayüze göre güncellensin.

Arayüz kuralları: tek renk, siyaha yakın zemin, köşeleri yuvarlatılmamış dikdörtgenler, İngilizce
etiketler, gereksiz düğme yok. Fit/100%/200%/400% düğmeleri, motor seçimi ve palet seçimi geri gelmeyecek.

## Çalışma düzeni

```powershell
git fetch
git switch feat/contour-engine
git switch -c feat/app          # yalnızca B, ilk kez
cargo test --workspace
cargo run --release -p vectorizer-app
```

- Her orta boy değişiklikten sonra test et, commit'le, gönder. Commit biçimi: `feat(UI): ...`, `fix(App): ...`.
- B her gün başında ve büyük bir işten önce `git fetch` + `git merge origin/feat/contour-engine` yapar.
  A, B'nin biten işlerini `feat/app` dalından alır.
- Geçmişi yeniden yazma (`push --force` yok). `main` dalına yalnızca ikisi birlikte sınandıktan sonra birleştirilir.
- Windows'ta uygulama açıkken `target\release\vectorizer-app.exe` kilitlidir. Derlemeden önce kapat ya da
  `CARGO_TARGET_DIR` ile `target-dev` klasörünü kullan.
- Arayüz `app` içine gömülüdür: `ui/index.html` değişince yeniden derlemek gerekir.

## İstekler

Karşı taraftan istenenler. Biçim: `- [B → A] ne lazım, neden`. Yapılınca satırı sil.

_(boş)_
