# =====================================================================
# video_canvas.py
# ---------------------------------------------------------------------
# Amaç: Video karesini gösteren ve üzerine fareyle sayım çizgisi çizilmesini
# sağlayan özel widget.
#
# GÜNCELLEME:
#  - Henüz video/kare yokken boş, sıkıcı siyah ekran yerine ortalanmış bir
#    "Video seçilmedi" yazısı gösteriliyor.
#  - Kare ölçeklemesi Qt.SmoothTransformation'da kaldı -- bir ara performans
#    için Qt.FastTransformation'a çevrilmişti ama bu, kaliteyi gözle görülür
#    şekilde düşürdü, performansa da anlamlı bir katkısı olmadı (asıl
#    kasma sebebi başka yerdeydi -- bkz. video_worker.py). Geri alındı.
#  - Sol üst köşede küçük bir "durum rozeti" eklendi (set_status_badge /
#    hide_status_badge) -- çizgi çizilip çizilmediğini uzaktaki bir metne
#    bakmadan, videonun üzerinde anında görebilesin diye.
# =====================================================================

from PySide6.QtWidgets import QWidget, QLabel
from PySide6.QtGui import QPainter, QPixmap, QImage, QPen, QColor, QFont
from PySide6.QtCore import Qt, Signal, QPoint


class VideoCanvas(QWidget):
    line_changed = Signal()
    line_blocked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = None
        self._frame_w = None
        self._frame_h = None
        self._drawing_enabled = True
        self._line_start = None
        self._line_end = None
        self._is_drawing = False
        self.setMinimumSize(640, 360)
        self.setCursor(Qt.CrossCursor)

        self.status_badge = QLabel(self)
        self.status_badge.setObjectName("LineStatusBadge")
        self.status_badge.move(14, 14)
        self.status_badge.hide()

        # Alt-orta hizalı "yüzen" kontrol çubuğu (bkz. set_overlay_widget).
        # status_badge sabit köşede kaldığı için resize'da yeniden
        # konumlandırılmasına gerek yok, ama bu widget genişlik/konum
        # olarak canvas boyutuna bağlı -- her resize'da ortalanması gerekiyor.
        self._overlay_widget = None

    def set_overlay_widget(self, widget):
        """Verilen widget'ı canvas'ın alt-orta kısmına "yüzen" bir kontrol
        çubuğu olarak yerleştirir. Kare çizim yoluna (paintEvent/set_frame)
        hiç dokunmaz -- sadece bir çocuk widget'ın konumunu yönetir, tıpkı
        status_badge gibi."""
        self._overlay_widget = widget
        widget.setParent(self)
        widget.raise_()
        self.reposition_overlay()

    def reposition_overlay(self):
        """Yüzen kontrol çubuğunun boyutu (ör. buton metni değiştiğinde)
        veya canvas boyutu değiştiğinde çağrılır, çubuğu alt-orta
        hizasında yeniden konumlandırır."""
        if self._overlay_widget is None:
            return
        widget = self._overlay_widget
        # Çubuk canvas'ın ÇOCUĞU olduğu için, doğal genişliği canvas'tan
        # dar olduğunda Qt onu ebeveyninin sınırında kırpar. Maksimum
        # genişliği canvas'a göre sınırlayıp önce kendi içinde
        # sıkışmasını (buton satırı sarabilir) sağlıyoruz.
        widget.setMaximumWidth(max(self.width() - 24, 1))
        widget.adjustSize()
        x = (self.width() - widget.width()) // 2
        y = self.height() - widget.height() - 18
        widget.move(max(x, 0), max(y, 0))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.reposition_overlay()

    def set_status_badge(self, text, kind="info"):
        """kind: 'info' (turuncu, çizgi bekleniyor) ya da 'ok' (yeşil, çizgi hazır)."""
        self.status_badge.setText(text)
        self.status_badge.setProperty("kind", kind)
        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)
        self.status_badge.adjustSize()
        self.status_badge.show()
        self.status_badge.raise_()

    def hide_status_badge(self):
        self.status_badge.hide()

    def set_frame(self, rgb_frame):
        """numpy (H,W,3) RGB kareyi widget'a çizdirir."""
        h, w, ch = rgb_frame.shape
        self._frame_h, self._frame_w = h, w
        # .copy() önemli: QImage varsayılan olarak numpy belleğine referans tutar,
        # kopyalamazsak bir sonraki kare üzerine yazınca görüntü bozulabilir.
        qimg = QImage(rgb_frame.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def set_drawing_enabled(self, enabled):
        self._drawing_enabled = enabled
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)

    def clear_line(self):
        self._line_start = None
        self._line_end = None
        self._is_drawing = False
        self.update()

    def _current_scale_and_offset(self):
        scaled = self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        offset_x = (self.width() - scaled.width()) // 2
        offset_y = (self.height() - scaled.height()) // 2
        scale = scaled.width() / self._frame_w
        return scale, offset_x, offset_y

    def _widget_to_frame_frac(self, point):
        """Widget pikselini (fare olayından gelen) kareye göre 0..1 ORANA
        çevirir. Çizgiyi widget pikseli yerine bu oranla saklıyoruz --
        canvas yeniden boyutlanınca (pencere resize, sidebar açılıp
        kapanması vb.) video her paintEvent'te yeniden ölçekleniyor; oran
        olarak saklanan bir nokta bu ölçeklemeyle birlikte otomatik
        "kayar", videoya yapışık kalır. Ham widget pikseli saklansaydı
        (eski davranış), canvas boyutu değiştiğinde video kayar ama
        çizgi eski konumunda sabit kalır -- ikisi birbirinden ayrışırdı."""
        scale, offset_x, offset_y = self._current_scale_and_offset()
        fx = (point.x() - offset_x) / scale / self._frame_w
        fy = (point.y() - offset_y) / scale / self._frame_h
        return fx, fy

    def _frame_frac_to_widget(self, frac):
        """_widget_to_frame_frac'ın tersi -- saklı oranı, GÜNCEL scale/
        offset'e göre widget pikseline çevirir (paintEvent her çağrıldığında
        yeniden hesaplanır, bu yüzden her zaman güncel canvas boyutuyla
        tutarlıdır)."""
        scale, offset_x, offset_y = self._current_scale_and_offset()
        fx, fy = frac
        x = offset_x + fx * self._frame_w * scale
        y = offset_y + fy * self._frame_h * scale
        return QPoint(int(x), int(y))

    def get_line_frame_coords(self):
        if self._line_start is None or self._line_end is None or self._pixmap is None:
            return None

        def to_frame(frac):
            fx, fy = frac
            return fx * self._frame_w, fy * self._frame_h

        return to_frame(self._line_start), to_frame(self._line_end)

    def mousePressEvent(self, event):
        if not self._drawing_enabled or self._pixmap is None:
            return
        if self._line_start is not None and self._line_end is not None:
            # Zaten bir çizgi var -- üstüne tıklayıp sessizce değiştirmek
            # yerine önce "Çizgiyi temizle" ile açıkça silinmesini istiyoruz
            # (kullanıcı yanlışlıkla var olan çizgisini kaybetmesin diye).
            self.line_blocked.emit()
            return
        self._is_drawing = True
        self._line_start = self._widget_to_frame_frac(event.position())
        self._line_end = self._line_start
        self.update()

    def mouseMoveEvent(self, event):
        # NOT: burada "çizim devam ediyor mu" sorusunu self._line_start is
        # None ile SORMUYORUZ -- tamamlanmış (start VE end dolu) bir çizgi
        # için de bu False çıkardı. mousePressEvent yeni bir basışı reddetse
        # (line_blocked) bile Qt, o basış-sürükle-bırak jestinin sonraki
        # move/release olaylarını YİNE de bu widget'a yolluyor; sadece
        # self._is_drawing bayrağı GERÇEKTEN yeni bir çizim başladığında
        # True olduğu için var olan bir çizgiyi bu olaylardan koruyor.
        if not self._drawing_enabled or not self._is_drawing:
            return
        self._line_end = self._widget_to_frame_frac(event.position())
        self.update()

    def mouseReleaseEvent(self, event):
        if not self._drawing_enabled or not self._is_drawing:
            return
        self._line_end = self._widget_to_frame_frac(event.position())
        self._is_drawing = False
        self.update()
        self.line_changed.emit()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self._pixmap is not None:
            scaled = self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
        else:
            painter.fillRect(self.rect(), QColor("#0c0d10"))
            painter.setPen(QColor("#4a4b54"))
            font = QFont()
            font.setPointSize(11)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter, "Video seçilmedi")

        if self._line_start is not None and self._line_end is not None and self._pixmap is not None:
            start = self._frame_frac_to_widget(self._line_start)
            end = self._frame_frac_to_widget(self._line_end)
            pen = QPen(QColor("#D85A30"), 3)
            painter.setPen(pen)
            painter.drawLine(start, end)
            painter.setBrush(QColor("#D85A30"))
            painter.drawEllipse(start, 5, 5)
            painter.drawEllipse(end, 5, 5)