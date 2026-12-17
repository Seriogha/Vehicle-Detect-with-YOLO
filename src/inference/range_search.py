# =====================================================================
# range_search.py
# ---------------------------------------------------------------------
# Amaç: "1:20 - 8:00 arasında geçen tırları göster" tarzı bir zaman
# aralığı + sınıf sorgusu. Canlı oynatma/sayımdan (video_worker.py)
# TAMAMEN bağımsız çalışır -- kendi VideoCapture'ını açar, ayrı bir
# VehicleDetector örneğiyle çağrılır (bkz. main_window.py:
# self.search_detector) ki canlı oynatmanın ByteTrack takip durumunu
# (persist=True) bozmasın.
#
# ALGORİTMA (sınıf kararlılığı -- "tır" ile "hafriyat_kamyonu" gibi sık
# karışan sınıflar için): detector.py'deki CANLI görünüm gerçek-zamanlı
# olduğu için sadece SON 15 karenin çoğunluk oyuna bakabiliyor. Burada
# böyle bir kısıt YOK -- bir takip kimliğinin (track_id) aralık boyunca
# gördüğü TÜM kareler elimizde. Bu yüzden basit "en çok görülen sınıf"
# yerine GÜVENLE AĞIRLIKLI oylama kullanılıyor: her sınıf için o
# karelerin güven skorları (conf) toplanır, en yüksek toplama sahip
# sınıf kazanır. Tek karelik düşük-güvenli bir yanlış tahmin, çok
# sayıda yüksek-güvenli doğru tahminin toplamını bu şekilde geçemez --
# basit oy sayımından daha gürültüye dayanıklı.
# =====================================================================
import cv2
from collections import defaultdict, Counter
from PySide6.QtCore import QObject, Signal

# detector.py'deki "stable" (ekranda gösterme) eşiğiyle tutarlı: tek
# karelik gürültü/yanlış-pozitif takipler sonuç olarak sayılmasın diye.
MIN_TRACK_FRAMES = 3

# Kopya-takip birleştirme: ByteTrack, bir araç kısa süreliğine
# kadraj dışına çıkınca/örtülünce/güven eşiğinin altına düşünce genellikle
# YENİ bir track_id atıyor -- aynı fiziksel araç sonuç listesinde iki ayrı
# kayıt olarak çıkabiliyor (bu gerçek bir takipçi sınırlaması, tracker
# parametrelerini/re-ID'yi değiştirmek ayrı ve büyük bir iş; burada sadece
# ARAMA SONUÇLARINDAKİ kopyayı gideriyoruz). İki aday, hem ZAMANDA hem
# KONUMDA yakınsa aynı araç sayılıp birleştiriliyor -- bkz. _stitch_candidates.
MAX_GAP_SECONDS = 1.5
MAX_CENTER_JUMP_RATIO = 1.5


def read_frame_at(video_path, frame_idx):
    """Video dosyasından TEK bir kareyi okur (kısa ömürlü, bağımsız bir
    VideoCapture ile) -- hem galeri küçük resimleri hem 'Göster' eylemi
    bunu ortak kullanır. Kare okunamazsa None döner."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    success, frame = cap.read()
    cap.release()
    return frame if success else None


class RangeSearchWorker(QObject):
    """Belirtilen [start_frame, end_frame] aralığını tarayıp, hedef
    sınıfa ait araçların "olay" listesini (ilk/son görülme, en iyi kare,
    güven oranı) üretir. video_worker.VideoWorker ile aynı QObject+QThread
    deseni -- arka planda çalışır, UI donmaz."""

    progress = Signal(int, int)   # (işlenen kare, toplam kare)
    finished = Signal(list)       # bulunan 'event' sözlükleri listesi
    error = Signal(str)

    def __init__(self, video_path, detector, target_cls_ids, start_frame, end_frame):
        """target_cls_ids: bir class_id KÜMESİ -- birden fazla sınıf
        seçilmişse (ör. 'tır' + 'car'), bunlardan HERHANGİ birine uyan
        araçlar tek sonuç listesinde döner (birleşim/VEYA, eşzamanlılık
        DEĞİL -- 'tır ve car aynı anda' ayrı, çok daha karmaşık bir
        analiz olurdu, istenmedi)."""
        super().__init__()
        self.video_path = video_path
        self.detector = detector
        self.target_cls_ids = set(target_cls_ids)
        self.start_frame = start_frame
        self.end_frame = end_frame
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            cap.release()
            self.error.emit("Video açılamadı.")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)

        # track_id -> aralık boyunca görülen her karenin HAFİF kaydı.
        # Tüm kareleri belleğe almıyoruz (uzun aralıklarda çok yer
        # tutar) -- sadece sınıf/güven/kutu bilgisi. Sonuçların en iyi
        # kareleri tarama bittikten sonra _attach_best_frames() ile
        # ayrıca okunur.
        records = defaultdict(list)
        total = max(self.end_frame - self.start_frame, 1)
        frame_idx = self.start_frame

        while self._running and frame_idx <= self.end_frame:
            success, frame = cap.read()
            if not success:
                break

            # draw=False: çizim yapılmıyor, sadece tespit+takip -- tarama
            # onlarca binlerce kare sürebileceğinden gereksiz CPU
            # harcamasını önlüyor (bkz. detector.py: detect_with_data).
            _, detections = self.detector.detect_with_data(frame, selected_classes=None, draw=False)
            for det in detections:
                records[det["track_id"]].append({
                    "frame_idx": frame_idx,
                    "cls_id_raw": det["cls_id_raw"],
                    "conf": det["conf"],
                    "box": det["box"],
                })

            frame_idx += 1
            self.progress.emit(frame_idx - self.start_frame, total)

        cap.release()

        if not self._running:
            self.finished.emit([])
            return

        events = self._build_events(records, fps)
        self._attach_best_frames(events)
        self.finished.emit(events)

    def _attach_best_frames(self, events):
        """Her sonucun en iyi karesini event["best_frame"] olarak ekler.

        Kareler, taramadaki ile AYNI yöntemle okunur: start_frame'e bir kez
        atlanır, sonra sırayla ilerlenir. Bazı video dosyalarında (özellikle
        kamera kayıtlarında) CAP_PROP_POS_FRAMES ile doğrudan bir kareye
        atlamak birkaç kare kayık sonuç verebiliyor; bu durumda
        read_frame_at(best_frame_idx) farklı bir kare döndürür ve kutu
        aracın üzerine denk gelmez. Sırayla okumak, kutunun tespit edildiği
        kareyle birebir aynı kareyi garanti eder. Bu geçişte model
        çalışmadığı için (sadece kod çözme) ek süre kısadır."""
        needed = {e["best_frame_idx"] for e in events}
        if not needed:
            return

        frames = {}
        cap = cv2.VideoCapture(str(self.video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        frame_idx = self.start_frame
        last_needed = max(needed)
        while self._running and frame_idx <= last_needed:
            if frame_idx in needed:
                success, frame = cap.read()
                if not success:
                    break
                frames[frame_idx] = frame
            elif not cap.grab():
                break
            frame_idx += 1
        cap.release()

        for e in events:
            e["best_frame"] = frames.get(e["best_frame_idx"])

    def _score_class(self, recs):
        """Bir takibin HAM karelerindeki güvenle-ağırlıklı oylamayla nihai
        sınıfını ve o sınıfın güven oranını döner."""
        class_scores = Counter()
        for r in recs:
            class_scores[r["cls_id_raw"]] += r["conf"]
        final_cls_id, winning_score = class_scores.most_common(1)[0]
        total_score = sum(class_scores.values())
        confidence_ratio = (winning_score / total_score) if total_score else 0.0
        return final_cls_id, confidence_ratio

    def _is_likely_same_vehicle(self, prev_recs, next_recs, fps):
        """İki takip adayı, muhtemelen ByteTrack'in kimliğini kaybedip
        yeniden verdiği AYNI fiziksel araç mı? Hem zamanda hem konumda
        yakın olmaları gerekiyor (sadece biri yeterli değil -- ör. iki
        FARKLI araç zamanda yakın ama farklı şeritte olabilir)."""
        gap_frames = next_recs[0]["frame_idx"] - prev_recs[-1]["frame_idx"]
        if fps and (gap_frames / fps) > MAX_GAP_SECONDS:
            return False

        x1, y1, x2, y2 = prev_recs[-1]["box"]
        prev_cx, prev_cy = (x1 + x2) / 2, (y1 + y2) / 2
        prev_size = max(x2 - x1, y2 - y1, 1)

        x1, y1, x2, y2 = next_recs[0]["box"]
        next_cx, next_cy = (x1 + x2) / 2, (y1 + y2) / 2

        dist = ((next_cx - prev_cx) ** 2 + (next_cy - prev_cy) ** 2) ** 0.5
        return dist <= MAX_CENTER_JUMP_RATIO * prev_size

    def _stitch_candidates(self, candidates, fps):
        """Zamanda ardışık adayları, aynı araç olma ihtimali yüksekse tek
        ham kayıt listesinde birleştirir (bkz. dosya başındaki "Kopya-takip
        birleştirme" notu). Girdi/çıktı: her biri bir takibin ham `recs` listesi olan
        bir liste, first_frame'e göre sıralı."""
        candidates = sorted(candidates, key=lambda recs: recs[0]["frame_idx"])
        merged = []
        for recs in candidates:
            if merged and self._is_likely_same_vehicle(merged[-1], recs, fps):
                merged[-1] = sorted(merged[-1] + recs, key=lambda r: r["frame_idx"])
            else:
                merged.append(recs)
        return merged

    def _build_events(self, records, fps):
        """Her track_id için güvenle-ağırlıklı oylamayla NİHAİ sınıfı
        belirler; hedef sınıflardan HERHANGİ birine uyan ve minimum kare
        eşiğini geçen adayları, olası kopya-takipleri birleştirdikten
        sonra 'event' listesine çevirir, ilk görülmeye göre sıralı."""
        candidates = []
        for recs in records.values():
            if len(recs) < MIN_TRACK_FRAMES:
                continue
            final_cls_id, _ = self._score_class(recs)
            if final_cls_id not in self.target_cls_ids:
                continue
            candidates.append(recs)

        merged_candidates = self._stitch_candidates(candidates, fps)

        events = []
        for recs in merged_candidates:
            final_cls_id, confidence_ratio = self._score_class(recs)
            best = max(recs, key=lambda r: r["conf"])
            events.append({
                "cls_id": final_cls_id,
                "confidence_ratio": confidence_ratio,
                "first_frame": recs[0]["frame_idx"],
                "last_frame": recs[-1]["frame_idx"],
                "best_frame_idx": best["frame_idx"],
                "best_box": best["box"],
                "best_conf": best["conf"],
            })

        events.sort(key=lambda e: e["first_frame"])
        return events
