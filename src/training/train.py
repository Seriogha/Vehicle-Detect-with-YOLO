import os
from pathlib import Path
import torch
from ultralytics import YOLO

def run_training(
    data_yaml="datasets/merged/data.yaml",     # dataset_builder.py'nin ürettiği YOLO config'i
    model_name="models/pretrained/yolov8m.pt",  # COCO ön-eğitimli YOLOv8 Medium ağırlıkları
    epochs=80,          # üst sınır; 'patience' erken bitirebilir (aşağıya bak)
    imgsz=640,           # eğitim/çıkarım kare boyutu (piksel)
    batch=16,             # aynı anda işlenen görüntü sayısı (GPU belleğine göre ayarla)
    patience=20,          # bu kadar epoch boyunca val skoru iyileşmezse eğitimi erken durdur (overfit'i önler)
    seed=42,              # Ultralytics'in kendi iç rastgeleliği (augmentasyon vb.) için tohum
    project_dir="runs",   # ağırlıkların/loğların yazılacağı ana klasör
    run_name="batch01_02_merged_v1",  # bu çalıştırmaya özel alt klasör adı
    exist_ok=False        # True olursa aynı run_name'in üzerine yazılabilir (aşağıdaki güvenlik kontrolüne bak)
):
    """datasets/merged/data.yaml üzerinden YOLO modelini COCO ön-eğitimli
    ağırlıklardan (model_name) başlayarak eğitir. Mevcut best.pt'den DEVAM
    ETMEZ, bilerek sıfırdan (ama COCO transfer learning ile) birleşik
    (batch001+batch002) veri setinde eğitir — böylece eski verideki
    sahneleri/sınıfları 'unutma' (catastrophic forgetting) riski azalır."""
    print("=== MODEL EĞİTİM BORU HATTI (TRAINING PIPELINE) BAŞLIYOR ===")

    # Göreli 'project' verilirse ultralytics onu <ayarlar_runs_dir>/detect/<project>/ şeklinde
    # kendi runs dizininin İÇİNE gömüyor (runs/detect/runs/... gibi iç içe klasörler oluşuyor).
    # Mutlak yol vererek bunu engelliyoruz.
    project_dir = str(Path(project_dir).resolve())

    # 1. Config dosyasının varlığını kontrol et
    data_path = Path(data_yaml)
    if not data_path.exists():
        print(f"HATA: '{data_yaml}' bulunamadı! Lütfen önce dataset_builder scriptini çalıştırın.")
        return

    # 1b. Aynı isimde bir run zaten varsa (eski ağırlıkların üzerine yazılmaması için) dur
    existing_run = Path(project_dir) / run_name
    if existing_run.exists() and not exist_ok:
        print(f"HATA: '{existing_run}' zaten var! Eski sonuçların üzerine yazılmasın diye durduruldu.")
        print("      Farklı bir 'run_name' verin ya da bilerek üzerine yazmak için exist_ok=True kullanın.")
        return

    # 2. Ekran kartı (CUDA) kontrolü
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == 0:
        gpu_name = torch.cuda.get_device_name(0)
        print(f" -> Donanım Hızlandırma Aktif: {gpu_name} (CUDA)")
    else:
        print(" -> UYARI: CUDA bulunamadı, eğitim CPU üzerinde çalışacak (Yavaş olabilir).")

    # 3. Modelin yüklenmesi (Hazır ağırlıklardan transfer learning)
    print(f" -> Model yükleniyor: {model_name}")
    model = YOLO(model_name)

    # 4. Eğitimi Başlat
    print(f" -> Eğitim başlıyor... Hedef Epoch: {epochs}, Batch Size: {batch}, Görüntü Boyutu: {imgsz}")
    
    results = model.train(
        data=str(data_path.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        seed=seed,
        device=device,
        project=project_dir,
        name=run_name,
        exist_ok=exist_ok,
        pretrained=True,    # Transfer learning aktif
        verbose=True
    )

    # 5. Sonuç Bilgilendirmesi
    best_model_path = Path(project_dir) / run_name / "weights" / "best.pt"
    print("\n=== EĞİTİM TAMAMLANDI! ===")
    print(f" -> En İyi Ağırlık Dosyası: {best_model_path}")
    print(f" -> Eğitim grafiklerine ve confusion matrix'e '{project_dir}/{run_name}' klasöründen bakabilirsiniz.")

if __name__ == "__main__":
    run_training()