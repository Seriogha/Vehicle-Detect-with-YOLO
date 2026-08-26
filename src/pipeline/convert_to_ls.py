# =====================================================================
# Zincirdeki 2. adım. auto_label.py'nin ürettiği YOLO .txt tahminlerini, 
# Label Studio'nun anlayacağı JSON formatına çeviriyor. Label Studio .txt dosyası okuyamaz, 
# kendi task+prediction JSON şemasını bekler.
# =====================================================================

# Label Studio .txt okuyamadığı için yarı etiketlenmiş YOLO .txt dosyalarını, Label Studio'nun anlayacağı JSON formatına çevirir.
# bu dosyaların içindeki 0-1 arası YOLO koordinatlarını 0-100 arası yüzdelik piksel formatına dönüştürür.
# işlem sonunda datasets/batch_002_cimento/label_studio_tasks.json dosyası oluşur ve Label Studio'ya import edilir.
import json
from pathlib import Path

def convert_yolo_to_label_studio(
    dataset_dir="datasets/batch_002_cimento",
    output_json="datasets/batch_002_cimento/label_studio_tasks.json" # Label Studio'ya import edilecek JSON dosyası
):
    """dataset_dir/images + dataset_dir/labels (YOLO .txt) + classes.txt'i
    okuyup, her görüntü için Label Studio 'task' formatında bir prediction
    (ön-tahmin) üretir. Etiket dosyası olmayan/boş olan görüntüler de
    task olarak eklenir, sadece prediction'ları boş kalır (kutu yok demektir)."""
    print("=== LABEL STUDIO JSON DÖNÜŞTÜRÜCÜ BAŞLIYOR ===")
    base_path = Path(dataset_dir)
    img_dir = base_path / "images"
    lbl_dir = base_path / "labels"
    classes_file = base_path / "classes.txt"

    if not classes_file.exists():
        print(f"HATA: '{classes_file}' bulunamadı!")
        return

    # classes.txt: satır numarası = YOLO class_id, satır içeriği = sınıf adı
    # (auto_label.py bu dosyayı model.names'ten üretir).
    with open(classes_file, "r", encoding="utf-8") as f: # classes.txt dosyasını oku ve satırları temizle
        classes = [line.strip() for line in f if line.strip()]

    tasks = []
    valid_exts = {".jpg", ".jpeg", ".png"}
    image_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in valid_exts])

    print(f" -> {len(image_files)} fotoğraf için JSON şablonu hazırlanıyor...")

    for img_path in image_files: # her bir fotoğraf için, bu döngüde YOLO .txt dosyası okunur ve Label Studio JSON formatına çevrilir
        txt_path = lbl_dir / f"{img_path.stem}.txt"
        predictions_results = []

        if txt_path.exists():
            with open(txt_path, "r", encoding="utf-8") as f: # YOLO .txt dosyasını oku
                lines = f.readlines() # her satır: "class_id x_center y_center width height" (0-1 arası normalize edilmiş)

            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue

                cls_id = int(parts[0])
                x_center, y_center, w, h = map(float, parts[1:])

                # YOLO (merkez, 0-1 arası normalize) formatını Label Studio'nun
                # beklediği (sol-üst köşe, 0-100 yüzde) formatına çevir.
                x = (x_center - w / 2.0) * 100.0
                y = (y_center - h / 2.0) * 100.0
                width = w * 100.0
                height = h * 100.0

                class_name = classes[cls_id] if cls_id < len(classes) else str(cls_id)

                predictions_results.append({
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "value": {
                        "x": round(x, 4),
                        "y": round(y, 4),
                        "width": round(width, 4),
                        "height": round(height, 4),
                        "rotation": 0,
                        "rectanglelabels": [class_name]
                    }
                })

        # Label Studio task şeması: "data.image" gösterilecek görüntüyü,
        # "predictions" ise Label Studio'nun kutu önerisi olarak çizeceği
        # (insanın düzeltebileceği) başlangıç tahminlerini taşır.
        task = {
            "data": {
                "image": img_path.name
            },
            "predictions": [
                {
                    "model_version": "YOLOv8_autolabel",
                    "result": predictions_results
                }
            ]
        }
        tasks.append(task)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)

    print(f"\n=== KUSURSUZ TAMAMLANDI ===")
    print(f" -> Hazırlanan JSON Dosyası: '{output_json}'")

if __name__ == "__main__":
    convert_yolo_to_label_studio()