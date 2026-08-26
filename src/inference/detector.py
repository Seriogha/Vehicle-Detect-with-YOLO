# =====================================================================
# detector.py
# ---------------------------------------------------------------------
# Amaç: Eğitilmiş YOLO modelini kullanarak video karelerinde araç
# tespiti + takibi (tracking) yapar. Ham YOLO tahminleri kare kare
# titreyebildiği için, her takip edilen nesnenin son N karedeki sınıf
# geçmişini tutup en sık görülen sınıfı gösteriyoruz -- bu da ekrandaki
# etiketleri stabilize ediyor.
#
# GÜNCELLEME (kutu boyutu): Eskiden kutu koordinatlarına MEDYAN filtresi
# uygulanıyordu ("son 5 karenin ortancasını al"). Bu, tek karelik ani
# büyüme sıçramalarını bastırıyordu ama YENİ bir sorun yarattı: araç
# gerçekten hareket ederken (öteleniyorken), "son 5 karenin ortancası"
# her zaman gerçek konumun biraz GERİSİNDE kalıyor -- kutu araca göre
# hafif geriden takip ediyormuş gibi görünüyordu.
#
# Doğru çözüm iki şeyi ayırmak:
#   - KONUM (kutunun merkezi) HİÇ yumuşatılmıyor artık, ham veriden direkt
#     alınıyor -- bu yüzden artık asla gecikme olmaz.
#   - BOYUT (genişlik/yükseklik) "aykırı değer korumalı" üstel yumuşatma
#     ile hesaplanıyor: bir karedeki boyut değişimi normal aralıktaysa
#     (örn. araç kademeli yaklaşıyorsa) hızlıca kabul edilir; aniden çok
#     büyük bir sıçrama varsa (tek karelik glitch) çok az güvenilir, birkaç
#     kare üst üste aynı şeyi söylemedikçe kalıcı olmaz.
# =====================================================================

from pathlib import Path
import cv2
import numpy as np
import torch
from collections import deque, Counter
from ultralytics import YOLO


class VehicleDetector:
    def __init__(
        self,
        model_path=None,
        conf_thresh=0.40,
        memory_length=15,
        size_normal_band=(0.75, 1.35),
        size_smooth_alpha=0.6,
        size_outlier_alpha=0.15,
    ):
        """
        YOLOv8 nesne tespit ve takip sınıfı: Hafıza oylaması ve dinamik renkler eklendi.

        size_normal_band:   bir karedeki genişlik/yükseklik değişim oranı bu aralıktaysa
                             "normal" sayılır (örn. 0.75-1.35 = %25 küçülme / %35 büyüme).
        size_smooth_alpha:   normal aralıktaki değişimler için ne kadar hızlı adapte olunur
                             (1.0 = hiç yumuşatma yok, direkt ham değeri kullan).
        size_outlier_alpha:  aralık dışı (aykırı) değişimler için ne kadar az güvenilir --
                             düşük tutulursa tek karelik sıçramalar neredeyse hiç etkilemez.
        """
        self.conf_thresh = conf_thresh
        self.memory_length = memory_length
        self.size_normal_band = size_normal_band
        self.size_smooth_alpha = size_smooth_alpha
        self.size_outlier_alpha = size_outlier_alpha

        self.class_history = {}
        self.box_size_history = {}  # track_id -> [smoothed_width, smoothed_height]

        # GÜNCELLEME: CUDA'yı artık örtük (Ultralytics'in "otomatik seçsin"
        # varsayılanına güvenerek) değil, AÇIKÇA tespit edip kullanıyoruz.
        # Terminalde hangi cihazın kullanıldığı net yazıyor -- "kasıyor"
        # diye şüphelendiğinde bir daha tahmin etmene gerek kalmasın.
        self.device = 0 if torch.cuda.is_available() else "cpu"
        if self.device == 0:
            print(f" -> [Detector] CUDA bulundu: {torch.cuda.get_device_name(0)} kullanılacak.")
        else:
            print(" -> [Detector] UYARI: CUDA bulunamadı, CPU kullanılacak (GPU'ya göre çok daha yavaş olabilir).")

        self.model_path = self._resolve_model_path(model_path)

        print(f" -> [Detector] Model yükleniyor: {self.model_path}")
        self.model = YOLO(str(self.model_path))
        self.class_names = self.model.names

        # 1. ÇÖZÜM: Her sınıf için kalıcı ve birbirinden farklı renkler üret
        np.random.seed(42)  # Renklerin her çalıştırmada aynı kalmasını sağlar
        self.colors = np.random.randint(0, 255, size=(len(self.class_names), 3), dtype="uint8")

    def _resolve_model_path(self, model_path):
        if model_path and Path(model_path).exists():
            return Path(model_path)

        # NOT: model_path verilmezse, 'runs' altındaki tüm best.pt dosyaları
        # arasından en son değiştirilen (mtime'a göre en güncel) dosya seçilir.
        # Birden fazla checkpoint olduğunda bu riskli olabilir -- production/demo
        # kullanımında model_path'i açıkça vermen daha güvenli.
        found = list(Path("runs").rglob("best.pt"))
        if found:
            return max(found, key=lambda p: p.stat().st_mtime)

        raise FileNotFoundError("HATA: 'best.pt' bulunamadı! Lütfen eğitimin bittiğinden emin olun.")

    def _smoothed_box(self, track_id, raw_box):
        """KONUM hiç yumuşatılmaz (ham merkez direkt kullanılır, gecikme sıfır).
        BOYUT (genişlik/yükseklik) aykırı-değer-korumalı üstel yumuşatma ile
        hesaplanır -- bkz. dosya başındaki GÜNCELLEME notu."""
        x1, y1, x2, y2 = raw_box
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = x2 - x1
        h = y2 - y1

        if track_id not in self.box_size_history:
            self.box_size_history[track_id] = [float(w), float(h)]
        else:
            sw, sh = self.box_size_history[track_id]
            w_ratio = (w / sw) if sw > 0 else 1.0
            h_ratio = (h / sh) if sh > 0 else 1.0
            lo, hi = self.size_normal_band

            is_outlier = not (lo <= w_ratio <= hi and lo <= h_ratio <= hi)
            alpha = self.size_outlier_alpha if is_outlier else self.size_smooth_alpha

            sw = alpha * w + (1 - alpha) * sw
            sh = alpha * h + (1 - alpha) * sh
            self.box_size_history[track_id] = [sw, sh]

        sw, sh = self.box_size_history[track_id]
        half_w, half_h = sw / 2.0, sh / 2.0
        return (
            int(cx - half_w), int(cy - half_h),
            int(cx + half_w), int(cy + half_h),
        )

    def _track(self, frame):
        """Tek bir karede tracking + hafıza oylamasını çalıştırır, ÇİZİM YAPMAZ.
        Her tespit için bir sözlük döner:
          {"track_id", "cls_id", "cls_id_raw", "cls_name", "box", "conf", "stable"}

        Hiçbir tespit filtrelenmiyor; "stable" alanı sadece ÇİZİM için bir işaret --
        _draw() sadece stable=True olanları çiziyor, sayaç ise hepsini kullanıyor
        (bkz. detect_with_data).

        "cls_id": ekranda gösterilecek, 15 karelik pencereyle stabilize edilmiş sınıf.
        "cls_id_raw": bu karedeki HAM (stabilize edilmemiş) tahmin -- sayaç kendi
        geçmiş oylamasını (line_counter.py: self._cls_votes) bununla besliyor."""
        results = self.model.track(
            source=frame,
            conf=self.conf_thresh,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
            device=self.device,
        )
        result = results[0]

        detections = []
        if result.boxes is None or result.boxes.id is None:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        for box, track_id, cls_id, conf in zip(boxes, track_ids, class_ids, confs):
            track_id = int(track_id)
            cls_id_raw = int(cls_id)

            if track_id not in self.class_history:
                self.class_history[track_id] = deque(maxlen=self.memory_length)
            self.class_history[track_id].append(cls_id_raw)

            stable = len(self.class_history[track_id]) >= 3
            display_cls_id = (
                Counter(self.class_history[track_id]).most_common(1)[0][0]
                if stable else cls_id_raw
            )

            smoothed_box = self._smoothed_box(track_id, tuple(map(int, box)))

            detections.append({
                "track_id": track_id,
                "cls_id": display_cls_id,
                "cls_id_raw": cls_id_raw,
                "cls_name": self.class_names[display_cls_id],
                "box": smoothed_box,
                "conf": float(conf),
                "stable": stable,
            })

        return detections

    def _draw(self, frame, detections, min_label_box_height=28):
        annotated_frame = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det["box"]
            color = [int(c) for c in self.colors[det["cls_id"]]]

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            if (y2 - y1) < min_label_box_height:
                continue

            label = f"{det['cls_name']} {det['conf'] * 100:.0f}%"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            overlay = annotated_frame.copy()
            cv2.rectangle(overlay, (x1, y1 - text_height - 10), (x1 + text_width + 10, y1), color, -1)
            cv2.addWeighted(overlay, 0.8, annotated_frame, 0.2, 0, annotated_frame)

            cv2.putText(annotated_frame, label, (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return annotated_frame

    def detect(self, frame):
        """Sadece çizilmiş kareyi döner, sadece stable=True (burn-in geçmiş)
        tespitler çizilir. dev_preview.py bunu değişiklik yapmadan kullanır."""
        detections = self._track(frame)
        return self._draw(frame, [d for d in detections if d["stable"]])

    def detect_with_data(self, frame, selected_classes=None, draw=True):
        """Hem (isteğe bağlı) çizilmiş kareyi hem de TÜM (ham dahil) tespit
        listesini döner. selected_classes verilirse (bir cls_id kümesi),
        sadece o sınıflar dahil edilir.

        draw=False verilirse ÇİZİM YAPILMAZ, ham kare aynen döner. Bu, bir
        karenin ekrana basılmayacağını VE kaydedilmeyeceğini bildiğin
        durumlarda (örn. "hızlı işle" modunda atlanan kareler) gereksiz
        CPU harcamasını önlemek için var -- kutu çizme + yarı saydam
        etiket zemini, tek başına ucuz bir işlem değil.

        ÖNEMLİ: Dönen 'detections' listesi hem stable=True hem stable=False
        kayıtları içerir -- masaüstü uygulaması bunların TAMAMINI
        line_counter.LineCounter.update()'e vermeli (hızlı geçen araçları
        kaçırmamak için). Çizimde ise sadece stable=True olanlar kullanılır."""
        detections = self._track(frame)
        if selected_classes is not None:
            detections = [d for d in detections if d["cls_id"] in selected_classes]
        if draw:
            annotated_frame = self._draw(frame, [d for d in detections if d["stable"]])
        else:
            annotated_frame = frame
        return annotated_frame, detections
