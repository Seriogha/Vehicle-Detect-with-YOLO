# =====================================================================
# PIPELINE'DAKİ YERİ: 3. (son) adım. Label Studio'dan "Export" edilen,
# insan tarafından kontrol/düzeltilmiş annotation JSON'unu (ör.
# cimento_frames_done.json) nihai YOLO .txt etiketlerine çevirir.
# Eskiden bu iş kökteki json_to_yolo.py'de yapılıyordu; o script'te
# sınıf listesi elle (kopyala-yapıştır) tanımlıydı ve sadece ilk
# annotation'ı alıyordu. Burada sınıf listesi tek kaynaktan
# (configs/classes.yaml) okunuyor ve birden fazla annotation/rotation/
# görüntü-dışı-taşan-kutu gibi durumlar da ayrıca ele alınıyor.
# =====================================================================
import json
import os
import urllib.parse
from pathlib import Path

import yaml

def ls_json_to_yolo(
    json_path="datasets/batch_002_cimento/cimento_frames_done.json",  # Label Studio export'u, 
    output_labels_dir="datasets/batch_002_cimento/labels",             # üretilecek YOLO .txt'lerin yeri
    classes_yaml="configs/classes.yaml",                                # sınıf adı -> class_id kaynağı
):
    """Label Studio'nun export ettiği JSON'daki her 'task' (=görüntü) için
    bir YOLO .txt etiket dosyası yazar. Kutusuz/etiketlenmemiş görevler
    atlanır; birden fazla annotation varsa en son güncellenen kullanılır;
    döndürülmüş veya görüntü sınırları dışına taşan kutular için uyarı
    basılır (rotation desteklenmiyor, taşan kutular sınıra kırpılıyor)."""
    print("=== LABEL STUDIO JSON -> YOLO DONUSTURUCU BASLIYOR ===")

    # Sınıf adı <-> ID eşlemesini classes.yaml'dan oku (auto_label.py'nin
    # ürettiği classes.txt ile aynı sırada olduğundan burada da tutarlı).
    with open(classes_yaml, "r", encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    sinif_id = {name: cid for cid, name in names.items()}

    out_dir = Path(output_labels_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(json_path, "r", encoding="utf-8") as f:
        veri = json.load(f)

    # İşlem sonunda özet basmak için sayaçlar (sessizce hata yutmamak için)
    n_written, n_skipped_unlabeled, n_multi_ann, n_rotated, n_clipped, n_unknown_cls = 0, 0, 0, 0, 0, 0

    for oge in veri:
        # Label Studio görüntü URL'sini tutar (ör. http://localhost:8081/xxx.jpg);
        # dosya adını URL-decode ederek ve query string'i atarak çıkarıyoruz.
        resim_url = oge["data"]["image"]
        resim_adi = urllib.parse.unquote(resim_url.split("/")[-1].split("?")[0])
        txt_yolu = out_dir / (os.path.splitext(resim_adi)[0] + ".txt")

        anns = oge.get("annotations", [])
        if not anns:
            # Henuz etiketlenmemis gorev: dosya yazma, sessizce atlanmasin diye sayalim
            n_skipped_unlabeled += 1
            continue

        if len(anns) > 1:
            n_multi_ann += 1
        # Birden fazla annotation varsa en son guncellenmis olani kullan
        secilen = max(anns, key=lambda a: a.get("updated_at", ""))

        satirlar = []
        for sonuc in secilen.get("result", []):
            if sonuc.get("type") != "rectanglelabels":
                continue

            if sonuc.get("value", {}).get("rotation", 0) != 0:
                n_rotated += 1

            etiket_adi = sonuc["value"]["rectanglelabels"][0]
            cid = sinif_id.get(etiket_adi)
            if cid is None:
                print(f"UYARI: '{etiket_adi}' sinifi classes.yaml'da yok, bu kutu atlandi ({resim_adi})")
                n_unknown_cls += 1
                continue

            # Label Studio: sol-üst köşe + yüzde (0-100). YOLO: merkez + normalize (0-1).
            x = sonuc["value"]["x"]
            y = sonuc["value"]["y"]
            w = sonuc["value"]["width"]
            h = sonuc["value"]["height"]

            yolo_w = w / 100.0
            yolo_h = h / 100.0
            yolo_cx = (x + w / 2.0) / 100.0
            yolo_cy = (y + h / 2.0) / 100.0

            # Bazı kutular (ör. görüntü kenarındaki araçlar) Label Studio'da
            # görüntü sınırlarının biraz dışına taşmış olabilir; YOLO 0-1
            # aralığı dışında değer kabul etmediği için kutuyu sınıra kırpıyoruz.
            clipped = False
            x1, y1 = yolo_cx - yolo_w / 2.0, yolo_cy - yolo_h / 2.0
            x2, y2 = yolo_cx + yolo_w / 2.0, yolo_cy + yolo_h / 2.0
            if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1:
                x1, y1, x2, y2 = max(x1, 0.0), max(y1, 0.0), min(x2, 1.0), min(y2, 1.0)
                yolo_cx, yolo_cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                yolo_w, yolo_h = x2 - x1, y2 - y1
                clipped = True
            if clipped:
                n_clipped += 1

            satirlar.append(f"{cid} {yolo_cx:.6f} {yolo_cy:.6f} {yolo_w:.6f} {yolo_h:.6f}")

        # Kutu yoksa (satirlar boş) yine de boş bir .txt yazılır — YOLO bunu
        # "bu karede araç yok" (negatif örnek) olarak yorumlar.
        with open(txt_yolu, "w", encoding="utf-8") as f_out:
            f_out.write("\n".join(satirlar) + ("\n" if satirlar else ""))
        n_written += 1

    print(f" -> {n_written} etiket dosyasi yazildi -> '{out_dir}'")
    if n_skipped_unlabeled:
        print(f" -> UYARI: {n_skipped_unlabeled} gorev hic etiketlenmemis, dosya yazilmadi (atlandi)")
    if n_multi_ann:
        print(f" -> BILGI: {n_multi_ann} gorevde birden fazla annotation vardi, en guncel olan kullanildi")
    if n_rotated:
        print(f" -> UYARI: {n_rotated} kutuda rotation != 0, donusum bunu dikkate almadi")
    if n_clipped:
        print(f" -> UYARI: {n_clipped} kutu goruntu sinirlarina clip edildi")
    if n_unknown_cls:
        print(f" -> UYARI: {n_unknown_cls} kutu bilinmeyen sinif adi yuzunden atlandi")
    print("=== ISLEM TAMAMLANDI ===")


if __name__ == "__main__":
    ls_json_to_yolo()
