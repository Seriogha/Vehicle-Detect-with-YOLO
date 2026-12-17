# Kavşak Araç Tespiti ve Sayımı

Trafik/kavşak kamerası görüntülerinden (kayıtlı video) araçları tespit eden,
sınıflandıran, isteğe bağlı bir çizgiyi geçen araçları sayan ve belirli bir
zaman aralığında geçen belirli bir araç türünü arayıp bulan, YOLOv8 tabanlı
özel eğitilmiş bir masaüstü uygulaması.

![Canlı tespit ve çizgi sayacı](docs/screenshots/canli_tespit_ve_sayim.jpg)
*Canlı tespit: çizilen turuncu çizgiyi geçen araçlar sağdaki panelde sınıf bazında sayılır.*

![Zaman aralığında arama](docs/screenshots/zaman_araliginda_arama.jpg)
*Zaman aralığında arama: 5:30 – 7:30 arasında geçen beton mikserleri bulunup küçük resim ve zaman damgasıyla listelenir; bir sonuca tıklanınca o kare gösterilir.*

## Öne çıkan özellikler

- **8 sınıflı özel araç dedektörü**: `car`, `bus`, `minibus`, `kamyonet`,
  `tir`, `hafriyat_kamyonu`, `beton_mikseri`, `motorcycle` — genel amaçlı
  COCO modelleri bu ayrımı yapamadığı için sıfırdan (transfer learning ile)
  eğitildi.
- **Çizgi sayacı**: video üzerine fareyle bir çizgi çizip, o çizgiyi geçen
  araçları sınıf bazında canlı sayar.
- **Zaman aralığında akıllı arama**: "1:20 - 8:00 arasında geçen tırları
  göster" gibi bir sorgu ile videoyu tarar, bulunan araçları küçük
  fotoğraf + zaman damgasıyla listeler, tıklayınca video o ana atlar.
- **Veri sızıntısı önleyen bölme**: eğitim/doğrulama seti rastgele kare
  bazında değil, video başına ardışık bloklar halinde ayrılır; böylece
  aynı anın birbirine çok benzeyen komşu kareleri farklı setlere düşüp
  doğrulama skorunu yapay şekilde şişirmez.
- **Kararlı kutu takibi**: bir aracın konumu hiç yumuşatılmadan (gecikme
  olmadan) gösterilirken, kutu boyutu ani tek karelik sıçramalara karşı
  ayrı bir mantıkla yumuşatılır — hem tepkisel hem titremesiz bir görüntü.
- **Modern masaüstü arayüzü**: PySide6 + QFluentWidgets (Fluent Design),
  koyu tema, canlı izleme veya arka planda hızlı işleme modu.
- **Yarı otomatik etiketleme hattı**: yeni bir video eklendiğinde, mevcut
  modelle ön-tahmin üretip Label Studio'ya aktaran ve düzeltilmiş sonucu
  tekrar YOLO formatına çeviren uçtan uca bir script zinciri.

## Proje yapısı

```
configs/      Sınıf listesi ve veri seti birleştirme ayarları (classes.yaml)
data/         Ham video dosyaları
datasets/     Etiketli veri (batch'ler) + birleştirilmiş train/val seti
models/       Ön-eğitimli ağırlıklar (pretrained/) ve eğitilen
              checkpoint'ler (checkpoints/)
runs/         Ultralytics eğitim çıktıları (grafikler, ağırlıklar, loglar)
outputs/      Uygulamanın ürettiği videolar/anlık görüntüler/sayım ve arama
              sonuçları
src/
  pipeline/   Veri seti hazırlama ve etiketleme scriptleri
  training/   Model eğitim scripti
  inference/  Tespit, takip, sayaç ve arama çekirdek mantığı
  app/desktop/ PySide6 masaüstü uygulaması
```

> `data/`, `datasets/`, `models/`, `runs/` ve `outputs/` klasörleri boyutları
> ve gizlilik nedeniyle (videolarda plaka/kişi görüntüleri bulunabilir) repoya
> dahil edilmemiştir. Eğitilmiş model ağırlıkları
> [Releases](https://github.com/Seriogha/Vehicle-Detect-with-YOLO/releases/tag/v1.0-models) sayfasından indirilebilir.

## Kurulum

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

> `torch`/`torchvision`, CUDA 12.1 destekli sürümle kuruldu. Farklı bir
> CUDA sürümü kullanılıyorsa (ya da GPU yoksa) [pytorch.org/get-started](https://pytorch.org/get-started/locally/)
> adresinden sisteme uygun kurulum komutu kullanılmalıdır.

### Eğitilmiş modeli indir

[v1.0-models](https://github.com/Seriogha/Vehicle-Detect-with-YOLO/releases/tag/v1.0-models) sürümünden
`vehicle_yolov8m_batch01_02_merged_v1_best.pt` dosyasını indirip şu konuma
`best.pt` adıyla kaydet:

```
runs/batch01_02_merged_v1/weights/best.pt
```

Uygulama, `runs/` altındaki en güncel `best.pt` dosyasını otomatik olarak
yükler.

### Model performansı

YOLOv8m tabanlı, 8 sınıflı model; doğrulama seti sonuçları (en iyi epoch):

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.674 | 0.717 | 0.746 | 0.595 |

Eğitim eğrileri ve confusion matrix, release'teki
`training_metrics_batch01_02_merged_v1.zip` dosyasında yer alır.

## Kullanım

### Masaüstü uygulamasını çalıştır

```bash
python -m src.app.desktop.main
```

Açılışta `data/raw_videos/` klasöründeki ilk video otomatik seçilir (bu
klasör oluşturulup içine `.mp4` video eklenmelidir). Sol
tarafta video, sağ tarafta sınıf filtreleri / sayım / arama / sonuç
panelleri yer alır.

### Yeni bir video için etiketleme + eğitim döngüsü

1. **Ön-etiketleme** (mevcut modelle otomatik tahmin üret):
   ```bash
   python -m src.pipeline.auto_label
   ```
2. **Label Studio'ya aktar**:
   ```bash
   python -m src.pipeline.convert_to_ls
   python -m src.pipeline.kavsak_server   # görüntüleri Label Studio'ya servis eder
   ```
   Ardından Label Studio arayüzünde kutuları kontrol/düzelt, sonucu export et.
3. **Düzeltilmiş etiketi YOLO formatına çevir**:
   ```bash
   python -m src.pipeline.ls_json_to_yolo
   ```
4. **`configs/classes.yaml`** içindeki `sources` listesine yeni batch
   klasörünü ekle.
5. **Veri setini birleştir**:
   ```bash
   python -m src.pipeline.dataset_builder
   ```
6. **Modeli eğit**:
   ```bash
   python -m src.training.train
   ```

## Kullanılan Teknolojiler

Python · [Ultralytics YOLOv8](https://docs.ultralytics.com/) (tespit +
ByteTrack takip) · PyTorch · OpenCV · PySide6 · [PySide6-Fluent-Widgets](https://qfluentwidgets.com/)
· [Label Studio](https://labelstud.io/) (etiketleme)

## Bilinen sınırlamalar

- Veri seti sınırlı sayıda kamera görüntüsünden oluştuğu için model,
  farklı kamera açılarında ve ışık koşullarında daha düşük başarı
  gösterebilir. `tir` ve `hafriyat_kamyonu` gibi birbirine benzeyen
  sınıflar zaman zaman karışabilir.
- Araç takibi (ByteTrack) bir araç kısa süreliğine kadraj dışına çıkarsa/
  örtülürse yeni bir kimlik atayabilir; zaman aralığı aramasında bu durum
  kısmen telafi ediliyor, canlı sayaçta henüz değil.
