# =====================================================================
# video_worker.py
# ---------------------------------------------------------------------
# Amaç: Video işlemeyi (YOLO tahmini + takip + sayım) ARKA PLAN thread'inde
# çalıştırmak için.
#
# GÜNCELLEME (gerçek hız): Eskiden "Hızlı işle" modu bile 10 karede 1'ini
# ekrana basıyordu, ve "Videoyu kaydet" açıkken HER karede çizim yapmaya
# devam ediyordu -- bu da eski CLI scriptindeki (dev_preview.py,
# SHOW_LIVE=False) "hiçbir şey göstermeden sadece yaz" hızına hiç
# yaklaşamıyordu. Artık ayrım net:
#   - needs_display: bu kare EKRANA basılacak mı? (sadece "Canlı izle"
#     modunda True -- "Hızlı işle" modunda HİÇBİR ZAMAN ekrana basılmaz,
#     tıpkı eski SHOW_LIVE=False gibi.)
#   - needs_draw: bu karenin üzerine kutu/etiket ÇİZİLECEK mi? (ekranda
#     gösterilecekse YA DA dosyaya kaydedilecekse gerekli; ikisi de
#     gerekmiyorsa -- örn. hızlı modda sadece sayım yapılıyorsa -- çizim
#     TAMAMEN atlanır, en hızlı hal budur.)
# =====================================================================

import time
from PySide6.QtCore import QObject, Signal, QThread


class VideoWorker(QObject):
    frame_ready = Signal(object, object)   # (islenmis_kare_bgr, sayim_bilgisi_ya_da_None)
    progress = Signal(int, int)             # (mevcut_kare, toplam_kare)
    finished = Signal()

    def __init__(self, detector, counter, cap, writer, selected_classes,
                 total_frames, fast_mode):
        super().__init__()
        self.detector = detector
        self.counter = counter
        self.cap = cap
        self.writer = writer
        self.selected_classes = selected_classes   # PAYLAŞILAN küme
        self.total_frames = total_frames
        self.fast_mode = fast_mode

        self._running = True
        self._paused = False
        self.ui_ready = True

    def stop(self):
        self._running = False

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def run(self):
        frame_idx = 0

        while self._running:
            if self._paused:
                time.sleep(0.05)
                continue

            success, frame = self.cap.read()
            if not success:
                break

            frame_idx += 1

            needs_display = not self.fast_mode
            needs_draw = needs_display or (self.writer is not None)

            annotated, detections = self.detector.detect_with_data(
                frame, selected_classes=self.selected_classes, draw=needs_draw
            )

            if self.counter is not None:
                for det in detections:
                    self.counter.update(det["track_id"], det["cls_id_raw"], det["box"])

            if self.writer is not None:
                self.writer.write(annotated)

            if needs_display and self.ui_ready:
                self.ui_ready = False
                info = None
                if self.counter is not None:
                    info = {"counts": self.counter.get_counts(), "total": self.counter.total()}
                self.frame_ready.emit(annotated, info)

            self.progress.emit(frame_idx, self.total_frames)
            QThread.yieldCurrentThread()

        if self.cap is not None:
            self.cap.release()
        if self.writer is not None:
            self.writer.release()

        self.finished.emit()