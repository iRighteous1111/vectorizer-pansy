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
| Dal | `main` (25.12.2026'dan beri) | `feat/app` (`main` üzerinden açılır) |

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
- `POST /api/images` gövde: dosyanın kendisi → `{image_id, width, height}`; aynı dosya aynı kimliği alır, son 4 dosya saklanır
- `POST /api/jobs/vectorize` `{image_id, config}` → `{job_id}`; kimlik bilinmiyorsa 404, sayfa görseli yeniden yükler
- `GET /api/jobs/{id}` → `{status: running|done|error, stage, percent, result, error}`
- `POST /api/export` `{image_id, config, format: svg|pdf|eps|dxf|dxf-cut|png}` → dosya
- İkisi de `image_id` yerine `image_base64` kabul eder. Hatalar `{error}` ile 400, 404 ya da 413 döner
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
(yalnızca tanı çıktısı veren `VZ_DEBUG` kaldı); saydam logoların düz grafik yoluna girmesi; doğrusal ve dairesel
gradyanlar (`gradient.rs`), küçük yazılarda ortak ölçüm; yarı saydam ve solan yüzeyler (`glass.rs`, beyaz kâğıttaki
renkleriyle çizilir); küçük ve JPEG logolarda düz grafik yolu; siyaha çok yakın tonların tek mürekkep sayılması;
JPEG'de birkaç piksellik dış çizgiler ve saf beyaz/siyah; iç içe halkalarda boşluklar; eliptik ve dönük gradyanlar,
kenarsız birleşen gradyanların ayrılması, çok hafif ve çok dik gradyanlar; kenar çözücü yaklaşık iki kat hızlandı; JPEG gürültüsünün gradyan sanılmaması
(`fading`), kenar dalgalarının ve lekelerin temizlenmesi, kaybolan ince renkli parçaların geri gelmesi (`rescue_tints`),
şekiller arasında ışık sızmaması (dikiş her boyda 0,9 piksel), AI temizliğinin karoları yan yana işlemesi;
ince çizgilerin piksel lekesi değil çizgi olarak ölçülmesi (`lines.rs`: merkez hattı, her noktada genişlik, tek mürekkep;
çizgi resimden çıkarılır, üstüne sivri uçlu dolu şekil olarak çizilir); küçük alanların ancak resmin piksellerine
uyuyorsa birleştirilmesi (`Evidence`); keskinleştirmenin koyu çizgi yanında bıraktığı parlak kırıntılar (`settle_remains`);
düz grafik yolunun sonucunun orijinalle karşılaştırılması (`engines/judge.rs`): hatalıysa resim genel yoldan da
çizilir, hata × düğüm yarıya iniyorsa o seçilir; açık zemindeki kısa ince çizgiler (kirpik, tırtık, kaş ucu);
küçük alanların da kenarından uzakta gösterdiği kendi rengini alması (`refine_region_colours`); koyu zemindeki uzun, eşit kalınlıktaki açık çizgiler
(`take_all_lines`: aynı ölçüm resmin negatifinde);
keskin köşeli çerçevelerin köşesini koruması (alan olarak okunuyor);
dik açılı şekillerin (piksel figürler, blok harfler) bütün kenarlarının birlikte okunması (`square.rs`): hepsi tam yatay ya da
dikey, aynı hizadakiler tek konumda; şekil bir bütün olarak uymuyorsa eski yol kullanılır; JPEG'de koyu rengin
parlak dolgunun yanında siyah sanılması (`misread`: karar parlaklığa göre);
yumuşak gölgeler (`shadow.rs`): çizimden önce resimden ayrılır, sonra altına en çok 9 saydam katman (`shadow_N`) olarak konur;
kâğıt rengindeki kenar ayrı şekil olur (`rim`); saydam PNG'lerin gölgesi de saydam kalır; DXF'te gölge yok; büyük resimlerde büyük
şekiller daha geniş toleransla çizilir (`FitOptions::ease`): aynı doğrulukta 2-12 kat az düğüm;
**bozuk resimlerin önce onarılması** (`preprocess/restore.rs`, `reader.rs`, model `models/reader_v1.bin`, eğitimi `ml/reader`):
sıkıştırılmış, bulanık ya da küçültülmüş resim kendi eğittiğimiz ağdan keskin ve çoğunlukla iki kat büyük çıkar, sonra
bilinen motor onu temiz bir resim gibi ölçer (`EngineConfig::crisp`, `Prepared::reduced`). Hiç bozulmamış resimler ağdan
geçmez (`is_untouched`), 2200 pikselden büyükler de. Çizgi film yolunda da gerçek gradyanlar (`gradient::flatten_apart`).
Denenip bırakılanlar: bölgeleri doğrudan ağın sınır çıktısından okuyan ayrı bir motor (büyük çıkartmada eşit, küçük
logoda kötü) ve birbirinin devamı olan kenarları tek eğri çizmek (ölçülebilir kazancı yok).

Kalan:
1. Genel yolda (çizgi film, fotoğraf) harflerin iç köşeleri, ör. "k", hâlâ yuvarlanabiliyor.
2. Çok ince ve sık çizgiler (gitar telleri, sap parçaları) ile iki ucu da başka çizgiye değen kısa ince çizgiler hâlâ
   alan olarak okunuyor, parçalı çıkabiliyor. Çok soluk ayraç çizgileri
   (zeminden ~15 ton farklı) hiç bulunmuyor: iz aşamasında çıkmıyorlar, nedeni henüz ölçülmedi.
3. 200 piksel genişliğindeki bozuk logolarda ince harfler hâlâ hatalı çıkabiliyor (ör. eclipse, diners club).
4. Eski çizici (`fit.rs`, `optimize.rs`) yalnızca piksel art ve tam paletli görsellerde kullanılıyor; bunlar da
   yeni çiziciye geçince silinecek.

5. Onarım, orta boy bir resimde birkaç saniye sürüyor; işlemcide çalışıyor, ekran kartı kullanılmıyor.
6. Serbest ışık gölge (üst üste binen birçok yarı saydam gradyan, ağ gradyanı) hâlâ bantlara bölünüyor.
7. Doku ve ton dolu büyük görsellerde (fotoğraf gibi) genel yol yavaş: 4 megapiksel için yaklaşık 12 sn.
8. Beyaz zemindeki beyaz kenarlı küçük (300 piksel) çıkartmalarda kenar hâlâ pürüzlü; genel yolda kalın siyah çizginin
   kenarında gri saçak kalabiliyor ve gradyanlar bantlanıyor.
9. Genel yolda koyu zemindeki küçük açık yazılar (ekran görüntüsü, ~10 piksel) bozuluyor: "total", "sharp".
10. Küçük JPEG'de yuvarlak hatlar hâlâ hafif dalgalı olabiliyor. `square.rs` yalnızca dik açılara bakıyor; aynı fikir
    paralel kenarlara, eşit kalınlıklara ve ortak merkezli yaylara genişletilebilir.

Son ölçüm (`bench`, `vector_graph_ai`, 25.12.2026): kapsama hatası gerçek 0.0023 → 0.0016, sentetik 0.0011 → 0.0006.

### B: Uygulama işleri (bu sırayla)
Bitti: arayüzün logo, saydam PNG, fotoğraf, piksel art, çok küçük ve çok büyük görselle sınanması; büyük
sonuçlarda akıcılık; düğüm görünümü; görseli bir kez yükleyen, testli API; ileri al, sekme tuşları (1-8),
Shift ile ve renge göre çoklu bölge seçimi; dolu portta boş porta geçme; DXF boyutu ve eğri hassasiyeti;
her dalda ve PR'da çalışan CI (derlenen `.exe` 14 gün saklanır); EPS ve saydam PNG çıktısı; gradyanların SVG, PDF
ve EPS'ye yazılması (DXF'te orta renk); README ve ekran görüntüsü; sunucunun yabancı sitelere kapatılması.

Son eklenenler: `dxf-cut` biçimi (kesim için, ortak kenar tek çizgi); `batch` bozuk dosyada durmuyor ve hiçbir görselin
üstüne yazmıyor; sürüm paketi `--locked` derleniyor ve üçüncü taraf lisanslarını içeriyor; Split'in solunda ve
Inspect'in yuvarlak büyütecinde düğümlerin arkasında özgün görsel duruyor (A ekledi, hataları görmek için). Bekleyen iş yok.

Arayüz kuralları: tek renk, siyaha yakın zemin, köşeleri yuvarlatılmamış dikdörtgenler, İngilizce
etiketler, gereksiz düğme yok. Fit/100%/200%/400% düğmeleri, motor seçimi ve palet seçimi geri gelmeyecek.

## Çalışma düzeni

```powershell
git fetch
git switch main
git switch -c feat/app          # yalnızca B, ilk kez
cargo test --workspace
cargo run --release -p vectorizer-app
```

- Her orta boy değişiklikten sonra test et, commit'le, gönder. Commit biçimi: `feat(UI): ...`, `fix(App): ...`.
- B her gün başında ve büyük bir işten önce `git fetch` + `git merge origin/main` yapar.
  A, B'nin biten işlerini `feat/app` dalından alır.
- Geçmişi yeniden yazma (`push --force` yok). `main` dalına yalnızca testleri geçen iş gönderilir.
- Windows'ta uygulama açıkken `target\release\vectorizer-app.exe` kilitlidir. Derlemeden önce kapat ya da
  `CARGO_TARGET_DIR` ile `target-dev` klasörünü kullan.
- Arayüz `app` içine gömülüdür: `ui/index.html` değişince yeniden derlemek gerekir.

## İstekler

Karşı taraftan istenenler. Biçim: `- [B → A] ne lazım, neden`. Yapılınca satırı sil.

_(boş)_
