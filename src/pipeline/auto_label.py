# =====================================================================
# 1. ADIM: Bu script, verilen bir YOLOv8 modelini kullanarak ham fotoğrafları tarar ve her biri için bir YOLO .txt tahmini üretir.
# Akış: auto_label.py (bu dosya, mevcut model ile ön-tahmin üretir)
#       -> convert_to_ls.py (bu tahminleri Label Studio JSON'una çevirir)
#       -> Label Studio'da insan tüm kutuları kontrol/düzeltir, JSON indirilir
#       -> ls_json_to_yolo.py (düzeltilmiş JSON'u nihai YOLO .txt etiketlerine çevirir)
# =====================================================================
import os
from pathlib import Path
import cv2
import shutil
from ultralytics import YOLO

def auto_label_frames( # otomatik etiketleme için parametreler
    input_images_dir="data/raw_frames_cimentokavsagi",   # etiketlenecek ham (video'dan çıkarılmış) kareler
    output_dir="datasets/batch_002_cimento",              # ön-etiketli çıktı: images/ + labels/ + classes.txt
    model_path="runs/detect/batch01_initial_v1/weights/best.pt",  # proje köküne göre GÖRELİ yol
    conf_thresh=0.25  # İnsan kontrolü için bilerek düşük tutuldu
):
    """Ham fotoğrafları verilen model ile tarayıp her biri için bir YOLO .txt
    tahmini üretir (kutu yoksa boş .txt). Görüntüleri de output_dir/images
    altına kopyalar ki images+labels çifti Label Studio'ya birlikte aktarılabilsin."""
    print("=== YARI-OTOMATİK ETİKETLEME BAŞLIYOR ===")

    img_in_dir = Path(input_images_dir)
    out_img_dir = Path(output_dir) / "images"
    out_lbl_dir = Path(output_dir) / "labels"

    if not img_in_dir.exists(): # Girdi klasörü yoksa hata ver ve çık
        print(f"HATA: Girdi klasörü bulunamadı: {img_in_dir}")
        print("Lütfen 'input_images_dir' yolunu 890 fotoğrafının olduğu klasöre göre düzeltin.")
        return

    # Eski kalıntıları temizle ve klasörleri sıfırdan oluştur
    # bu script sadece "ilk ön-etiketleme" adımında, henüz Label Studio'ya
    # gitmeden önce çalıştırılmalı.)
    if Path(output_dir).exists():
        shutil.rmtree(output_dir) # önceki çalıştırmadan kalmışsa temizle
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Modeli Yükle
    print(f" -> Model yükleniyor: {model_path}")
    model = YOLO(model_path)

    # 1. GÜVENLİK: Label Studio için classes.txt oluştur
    # classes.txt Label Studio'nun sınıf ID <-> isim eşlemesini nasıl okuduğu
    # dosyadır; model.names'ten üretiliyor ki configs/classes.yaml ile aynı
    # sırada olsun (sıra kayarsa Label Studio'da yanlış sınıf adı gösterilir).
    classes_txt_path = Path(output_dir) / "classes.txt"
    with open(classes_txt_path, "w", encoding="utf-8") as f:
        for idx in range(len(model.names)):
            f.write(f"{model.names[idx]}\n") # model.names sırasıyla 0,1,2,... sınıf ID'lerini verir
    print(f" -> Label Studio uyumluluğu için '{classes_txt_path}' oluşturuldu.")

    # Fotoğrafları tara
    valid_exts = {".jpg", ".jpeg", ".png"}
    image_files = [p for p in img_in_dir.iterdir() if p.suffix.lower() in valid_exts] # bu klasördeki tüm geçerli resim dosyalarını al
    print(f" -> Toplam {len(image_files)} fotoğraf işlenecek. Lütfen bekleyin...") # anlık olarak kaç fotoğrafın işleneceğini göster

    processed_count = 0 # işlenen fotoğraf sayısını takip etmek için sayaç
    for img_path in image_files: # her bir fotoğraf için
        # Resmi doğrudan hedef images klasörüne kopyala (Senkronizasyon için)
        dest_img_path = out_img_dir / img_path.name 
        shutil.copy2(img_path, dest_img_path) # kopyalama sırasında metadata'yı da koru

        # YOLO modelinden tahmin al (Sadece kutu koordinatlarını istiyoruz, çizim değil)
        results = model.predict(source=str(img_path), conf=conf_thresh, verbose=False) # verbose=False ile gereksiz çıktı engellenir
        result = results[0] # ilk (ve tek) resim için tahmin

        # .txt dosyasını oluştur
        txt_name = img_path.stem + ".txt"
        txt_path = out_lbl_dir / txt_name

        with open(txt_path, "w", encoding="utf-8") as f: # YOLO formatında .txt dosyası oluştur, kutular yoksa boş bırak (Label Studio bunu "kutu yok" olarak yorumlar)
            if result.boxes is not None and len(result.boxes) > 0: # kutular varsa
                # Koordinatları Label Studio'nun sevdiği Normalized (0-1 arası) YOLO formatına çevir
                boxes = result.boxes.xywhn.cpu().numpy() # x_center, y_center, width, height (normalized)
                classes = result.boxes.cls.cpu().numpy() # bu satırlar sonunda classes.txt ile eşleşecek sınıf ID'lerini verir

                for box, cls in zip(boxes, classes): # eğer kutu yoksa bu döngü hiç çalışmaz ve .txt boş kalır (Label Studio bunu "kutu yok" olarak yorumlar)
                    cls_id = int(cls) # sınıf ID'si (0,1,2,...)
                    x_c, y_c, w, h = box
                    # Format: sınıf_id x_merkez y_merkez genişlik yükseklik
                    f.write(f"{cls_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
                    # NOT: kutu yoksa döngü hiç çalışmaz ve .txt boş kalır —
                    # bu kasıtlı, YOLO boş .txt'yi "bu karede araç yok" olarak okur.

        processed_count += 1 # işlenen fotoğraf sayısını artır
        if processed_count % 50 == 0 or processed_count == len(image_files): # her 50 fotoğrafta bir veya son fotoğrafta ilerlemeyi yazdır
            print(f" -> İşlenen: [{processed_count}/{len(image_files)}]", end="\r") # \r ile aynı satırda güncelleme yap

    print("\n\n=== İŞLEM KUSURSUZ TAMAMLANDI ===")
    print(f" -> Veriler '{output_dir}' klasöründe Label Studio'ya aktarılmaya hazır bekliyor!")

if __name__ == "__main__": # Bu script doğrudan çalıştırıldığında otomatik etiketleme başlatılır
    auto_label_frames()