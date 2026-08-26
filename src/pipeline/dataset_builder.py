import json
import os
import random
import re
import shutil
import yaml
from pathlib import Path
from collections import defaultdict

# Dosya adından video grubunu ve o videodaki kare sırasını (idx) çıkarır.
# Eşleştiği örnekler:
#   "00d680db-konyayol2_frame_0068" -> video="konyayol2", idx=68   (batch001, Label Studio hash önekli)
#   "cimento_kavsagi_0000"          -> video="cimento_kavsagi", idx=0  (batch002, tek video)
# Önce isteğe bağlı "hex-" öneki (Label Studio'nun eklediği hash), sonra isteğe bağlı
# "_frame" kelimesi atlanıyor; sondaki sayı her zaman kare indexi olarak alınıyor.
FRAME_NAME_RE = re.compile(r'^(?:[0-9a-f]{6,}-)?(?P<video>.*?)(?:_frame)?_(?P<idx>\d+)$')


def group_key(stem):
    """img_path.stem (uzantısız dosya adı) alır, (video_grubu, kare_indexi) döner."""
    m = FRAME_NAME_RE.match(stem)
    if m:
        return m.group("video"), int(m.group("idx"))
    # Regex eşleşmezse (beklenmedik bir isimlendirme), dosyayı kendi başına
    # tek elemanlı bir grup yap. Böylece script çökmez, sadece o dosya için
    # video-bazlı sızıntı koruması devre dışı kalır.
    return stem, 0


def split_by_video_blocks(dataset_pairs, val_ratio, block_size, rng):
    # 1) Her görüntüyü ait olduğu video grubuna topla (grup -> [(idx, img, txt), ...])
    groups = defaultdict(list)
    for img_path, txt_path in dataset_pairs:
        video, idx = group_key(img_path.stem)
        groups[video].append((idx, img_path, txt_path))

    train_pairs, val_pairs = [], []
    # sorted(groups): video isimleri her çalıştırmada aynı sırada işlensin diye
    # (rng.shuffle çağrı sırasına duyarlı olduğundan bu da tekrarlanabilirliği korur)
    for video in sorted(groups):
        # 2) Video içindeki kareleri zaman sırasına (idx) diz
        items = sorted(groups[video], key=lambda t: t[0])
        # 3) Ardışık block_size'lık parçalara böl (son parça daha kısa olabilir)
        blocks = [items[i:i + block_size] for i in range(0, len(items), block_size)]
        # 4) Blokları (kareleri değil, bütün blokları) karıştır
        rng.shuffle(blocks)

        # 5) Karıştırılmış blok listesinin başından val_ratio kadarını val'e ayır
        n_val_blocks = round(len(blocks) * val_ratio)
        val_blocks, train_blocks = blocks[:n_val_blocks], blocks[n_val_blocks:]

        n_val_imgs = sum(len(b) for b in val_blocks)
        n_train_imgs = sum(len(b) for b in train_blocks)
        print(f"    - {video}: {len(items)} görüntü -> train {n_train_imgs}, val {n_val_imgs} "
              f"({len(train_blocks)}/{len(val_blocks)} blok)")

        for block in train_blocks:
            train_pairs.extend((img, txt) for _, img, txt in block)
        for block in val_blocks:
            val_pairs.extend((img, txt) for _, img, txt in block)

    return train_pairs, val_pairs


def build_merged_dataset(config_path="configs/classes.yaml"):
    """configs/classes.yaml'daki 'sources' listesindeki her batch klasörünü
    (images/ + labels/) okuyup tek bir datasets/merged/ klasöründe
    train/val olarak birleştirir ve YOLO'nun eğitimde kullanacağı
    datasets/merged/data.yaml dosyasını üretir. Yeni bir etiketleme batch'i
    eklendiğinde model fine-tune edilmeden önce bu script yeniden çalıştırılmalı."""
    print("=== VERİ SETİ BİRLEŞTİRME İŞLEMİ BAŞLIYOR ===")

    if not os.path.exists(config_path):
        print(f"HATA: Yapılandırma dosyası bulunamadı -> {config_path}")
        return

    # configs/classes.yaml'ı oku: kaynak klasörler, çıktı yolu, split ayarları, sınıf isimleri
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    sources = config.get("sources", [])
    output_dir = Path(config.get("output_dir", "datasets/merged"))
    val_ratio = config.get("val_ratio", 0.2)
    seed = config.get("random_seed", 42)
    block_size = config.get("block_size", 25)
    names = config.get("names", {})

    # Global random modülü yerine ayrı bir Random nesnesi kullanıyoruz ki bu
    # script başka random çağrısı yapan kodla (ör. aynı process içinde başka
    # bir modül) birbirine karışmasın; sonuç sadece bu 'seed'e bağlı kalsın.
    rng = random.Random(seed)

    # Önceki çalıştırmadan kalan merged klasörünü tamamen sil: eski/stale
    # dosyaların yeni split ile karışmasını (ör. silinmiş bir batch'in
    # kalıntı görüntüleri) engellemek için sıfırdan kuruyoruz.
    if output_dir.exists():
        print(f" -> Eski '{output_dir}' klasörü temizleniyor...")
        shutil.rmtree(output_dir)

    for split in ["train", "val"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    valid_exts = (".jpg", ".jpeg", ".png")
    dataset_pairs = []

    # Her kaynak batch klasöründen, karşılığında YOLO .txt etiketi olan
    # görüntüleri topla (etiketsiz/yetim görüntüler sessizce atlanır).
    for source_dir in sources:
        src_path = Path(source_dir)
        images_dir = src_path / "images"
        labels_dir = src_path / "labels"

        if not images_dir.exists() or not labels_dir.exists():
            print(f"UYARI: Klasör eksik, atlanıyor -> {source_dir}")
            continue

        for img_file in sorted(images_dir.iterdir()):
            if img_file.suffix.lower() in valid_exts:
                txt_file = labels_dir / f"{img_file.stem}.txt"
                if txt_file.exists():
                    dataset_pairs.append((img_file, txt_file))

    print(f" -> Toplam {len(dataset_pairs)} adet geçerli resim-etiket çifti bulundu.")

    if not dataset_pairs:
        print("HATA: Hiç geçerli veri bulunamadı. Lütfen batch klasörlerini kontrol edin!")
        return

    # Rastgele kare bazında değil, video başına ardışık bloklar bazında böl
    # (bkz. split_by_video_blocks docstring'i — veri sızıntısını önlemek için).
    print(f" -> Video bazlı blok split uygulanıyor (blok boyutu: {block_size} kare)...")
    train_pairs, val_pairs = split_by_video_blocks(dataset_pairs, val_ratio, block_size, rng)

    def copy_pairs(pairs, split_name):
        for img_path, txt_path in pairs:
            # Hem resmi hem de txt dosyasını HİÇ DEĞİŞTİRMEDEN kopyala
            shutil.copy2(img_path, output_dir / "images" / split_name / img_path.name)
            shutil.copy2(txt_path, output_dir / "labels" / split_name / txt_path.name)

    print(" -> Train seti kopyalanıyor...")
    copy_pairs(train_pairs, "train")

    print(" -> Val seti kopyalanıyor...")
    copy_pairs(val_pairs, "val")

    # Ultralytics'in beklediği data.yaml: mutlak 'path' + train/val alt klasörleri + sınıf isimleri.
    # Mutlak path kullanılıyor ki train.py hangi dizinden çalıştırılırsa çalıştırılsın
    # doğru merged klasörünü bulsun.
    yolo_data_yaml_path = output_dir / "data.yaml"
    abs_merged_path = output_dir.resolve()

    yolo_yaml_content = {
        "path": str(abs_merged_path),
        "train": "images/train",
        "val": "images/val",
        "names": names
    }

    with open(yolo_data_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yolo_yaml_content, f, allow_unicode=True, sort_keys=False)

    # Bu split'in hangi ayarlarla ve hangi dosyalarla üretildiğini kaydet.
    # Amaç tekrarlanabilirlik/denetlenebilirlik: "val setinde tam olarak
    # hangi görüntüler vardı?" sorusuna ileride kod çalıştırmadan cevap verebilmek.
    split_manifest = {
        "block_size": block_size,
        "val_ratio": val_ratio,
        "random_seed": seed,
        "sources": sources,
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
        "train_files": sorted(p.name for p, _ in train_pairs),
        "val_files": sorted(p.name for p, _ in val_pairs),
    }
    with open(output_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, ensure_ascii=False, indent=2)

    print("\n=== İŞLEM KUSURSUZ TAMAMLANDI! ===")
    print(f" -> Train Verisi: {len(train_pairs)} adet")
    print(f" -> Val Verisi: {len(val_pairs)} adet")
    print(f" -> YOLO Config Dosyası Hazır: '{yolo_data_yaml_path}'")
    print(f" -> Split kaydı (tekrarlanabilirlik için): '{output_dir / 'split_manifest.json'}'")

if __name__ == "__main__":
    build_merged_dataset()