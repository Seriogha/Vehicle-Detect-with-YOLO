# =====================================================================
# main_window.py
# ---------------------------------------------------------------------
# Amaç: Masaüstü uygulamasının ana penceresi.
#
# GÜNCELLEME (tek görünüme dönüş): İlk QFluentWidgets turunda pencere
# FluentWindow'un 3 sayfalı ikon-nav-rail yapısına (Video/Ayarlar/
# Sonuçlar) geçirilmişti. Kullanıcı testinde iki sorun çıktı: (1) nav-rail
# fare üzerine gelince genişleyip daralıyor, bu da video canvas'ının
# boyutunu sürekli değiştiriyordu; (2) farklı bir sayfaya geçince video
# tamamen gizleniyordu -- kullanıcı video izlerken aynı anda ayar
# değiştiremiyordu. Bu yüzden FluentWindow/NavigationInterface tamamen
# kaldırıldı, orijinal tek-görünüm yerleşimine (sol: her zaman görünen
# video + sağ: her zaman görünen, kaydırılabilir sidebar) dönüldü.
# QFluentWidgets'ın kendisi (CardWidget, SwitchButton, FluentIcon,
# InfoBar, ProgressBar) KALDI -- sadece sayfa navigasyonu kabuğu gitti,
# bileşen kütüphanesi bundan bağımsız.
#
# DEĞİŞMEYEN: VideoWorker, VehicleDetector, LineCounter, video_utils --
# hiçbiri bu güncellemede değişmedi, performans karakteristiği birebir
# korunuyor.
# =====================================================================

import sys
import json
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import yaml
from PySide6.QtCore import Qt, QThread, QTime, QSize, Signal
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QScrollArea,
)

from qfluentwidgets import (
    FluentIcon, ComboBox, SwitchButton, PushButton, PrimaryPushButton,
    ProgressBar, CardWidget, HeaderCardWidget, BodyLabel, CaptionLabel,
    SubtitleLabel, InfoBar, InfoBarPosition, TimeEdit, ImageLabel,
    FlowLayout, PillPushButton,
)

from src.inference.detector import VehicleDetector
from src.inference.line_counter import LineCounter
from src.inference.range_search import RangeSearchWorker, read_frame_at
from src.app.video_utils import list_videos, get_video_info, get_first_frame
from src.app.desktop.video_canvas import VideoCanvas
from src.app.desktop.stat_cards import StatCardGrid, StatCard
from src.app.desktop.video_worker import VideoWorker

VIDEOS_DIR = PROJECT_ROOT / "data" / "raw_videos"
CLASSES_YAML = PROJECT_ROOT / "configs" / "classes.yaml"
OUTPUT_VIDEOS_DIR = PROJECT_ROOT / "outputs" / "videos"
OUTPUT_SNAPSHOTS_DIR = PROJECT_ROOT / "outputs" / "snapshots"
OUTPUT_COUNTS_DIR = PROJECT_ROOT / "outputs" / "counts"
OUTPUT_SEARCH_DIR = PROJECT_ROOT / "outputs" / "search_results"

DEFAULT_CONF_THRESH = 0.40


def _format_duration(seconds):
    """Saniyeyi kullanıcıya okunur şekilde biçimlendirir -- işlem özeti
    bildiriminde ('İşlenen video: X dk Y sn') kullanılıyor."""
    seconds = int(seconds)
    m, s = divmod(seconds, 60)
    return f"{m} dk {s} sn" if m else f"{s} sn"


def _format_timestamp(frame_idx, fps):
    """Kare indeksini zaman damgasına çevirir -- arama sonuçlarında ve
    sonuca atlarken kullanılıyor (_format_duration'dan farklı olarak bu
    bir NOKTA zamanı, bir SÜRE değil). 1 saati aşan videolarda saat
    bölümü de otomatik ekleniyor (ör. "1:12:15"), kısa videolarda
    gereksiz yere "0:" ile başlamıyor."""
    total_seconds = int(frame_idx / fps) if fps else 0
    h, rem = divmod(total_seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _make_toggle_row(text, checked=True):
    """Etiket + kaydırmalı anahtar içeren bir satır üretir. SwitchButton'ın
    kendi "Açık/Kapalı" metnini bilerek boşaltıyoruz (setOnText/setOffText)
    -- satırın solundaki QLabel zaten sınıf adını gösteriyor, ikinci bir
    metin karmaşa yaratır."""
    row = QWidget()
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 2, 0, 2)
    label = BodyLabel(text)
    h.addWidget(label)
    h.addStretch(1)
    toggle = SwitchButton()
    toggle.setOnText("")
    toggle.setOffText("")
    toggle.setChecked(checked)
    h.addWidget(toggle)
    return row, toggle


class _FloatingControlBar(CardWidget):
    """CardWidget'ın varsayılan paintEvent'i temaya göre yarı saydam beyaz/
    siyah bir yüzey çiziyor ve QSS background-color'ı görmezden geliyor.
    Videonun üzerinde "yüzüyormuş" hissi vermesi için sabit, koyu, yarı
    saydam bir zemin istediğimizden bu üç metodu override ediyoruz --
    CardWidget'ın geri kalan çizim/hover/animasyon mantığına dokunmadan."""

    def _normalBackgroundColor(self):
        return QColor(18, 19, 24, 225)

    def _hoverBackgroundColor(self):
        return QColor(18, 19, 24, 225)

    def _pressedBackgroundColor(self):
        return QColor(18, 19, 24, 225)


class _ClickableImageLabel(ImageLabel):
    """ImageLabel'a tıklanabilirlik ekler -- arama sonucu satırındaki
    küçük resme tıklamak da o sonuca gitsin diye."""
    clicked = Signal()

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        self.clicked.emit()


class _ClickableRow(QWidget):
    """Arama sonucu satırının TAMAMINI tıklanabilir yapar -- ayrı bir
    'Göster' butonu tutmak yerine (dar sidebar'da yer kaplayıp satırın
    340px genişliği aşmasına, dolayısıyla istenmeyen yatay kaydırmaya
    sebep oluyordu), satırın herhangi bir yerine tıklamak yeterli."""
    clicked = Signal()

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        self.clicked.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kavşak araç tespiti ve sayımı")
        self.resize(1320, 820)

        with open(CLASSES_YAML, "r", encoding="utf-8") as f:
            self.class_names = yaml.safe_load(f)["names"]

        self.detector = None
        self.counter = None
        self.cap = None
        self.writer = None
        self.thread = None
        self.worker = None

        # Zaman aralığında arama -- canlı oynatmadan (yukarıdaki detector/
        # thread/worker) TAMAMEN ayrı tutuluyor ki ByteTrack takip
        # durumları birbirine karışmasın (bkz. range_search.py).
        self.search_detector = None
        self.search_thread = None
        self.search_worker = None
        self._is_searching = False
        self.search_events = []
        self.search_current_index = -1
        self.search_result_rows = []

        self.video_path = None
        self.video_info = None
        self._is_running = False
        self._is_paused = False
        self._is_fast_mode = False
        self._stopped_by_user = False
        self._last_annotated_bgr = None
        self._output_video_path = None

        # PAYLAŞILAN küme: hem burada hem worker'da AYNI nesneye referans
        # veriliyor, bu yüzden üzerinde add()/discard() ile mutasyon yapmak
        # (yeni bir küme atamak DEĞİL) worker'a anında yansıyor.
        self.selected_classes = set(self.class_names.keys())

        self._build_ui()
        self._load_video_list()
        self._refresh_line_badge()

    # ------------------------------------------------------------
    # UI kurulumu
    # ------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        root_v = QVBoxLayout(central)
        root_v.setContentsMargins(0, 0, 0, 0)
        root_v.setSpacing(0)

        root_v.addWidget(self._build_header())

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        body_layout.addWidget(self._build_video_panel(), stretch=1)
        self.sidebar_scroll_area = self._build_sidebar()
        body_layout.addWidget(self.sidebar_scroll_area)
        root_v.addWidget(body, stretch=1)

        self.setCentralWidget(central)

    def _build_header(self):
        header = QWidget()
        header.setFixedHeight(56)
        h = QHBoxLayout(header)
        h.setContentsMargins(24, 0, 24, 0)

        title = SubtitleLabel("Kavşak araç tespiti ve sayımı")
        h.addWidget(title)
        h.addStretch(1)

        return header

    # ------------------------------------------------------------
    # Sol panel: video canvas + yüzen kontrol çubuğu + ilerleme
    # ------------------------------------------------------------
    def _build_video_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 8, 20, 20)
        layout.setSpacing(10)

        self.canvas = VideoCanvas()
        self.canvas.line_changed.connect(self._on_line_changed)
        self.canvas.line_blocked.connect(self._on_line_blocked)
        layout.addWidget(self.canvas, stretch=1)

        self.progress_bar = ProgressBar()
        layout.addWidget(self.progress_bar)

        self.progress_caption = CaptionLabel("")
        self.progress_caption.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.progress_caption)

        self._build_floating_controls()
        return panel

    def _build_floating_controls(self):
        """Başlat/Duraklat + Durdur + durum yazısını içeren, videonun
        alt-orta kısmında yüzen kontrol çubuğu. video_canvas.py'deki
        set_overlay_widget/reposition_overlay ile konumlandırılıyor --
        canvas'ın kare çizim yoluna hiç dokunmuyor."""
        self.control_bar = _FloatingControlBar()
        self.control_bar.setBorderRadius(14)

        bar_layout = QVBoxLayout(self.control_bar)
        bar_layout.setContentsMargins(18, 12, 18, 12)
        bar_layout.setSpacing(8)

        self.status_caption = CaptionLabel("Video seçilmedi")
        self.status_caption.setAlignment(Qt.AlignCenter)
        self.status_caption.setWordWrap(True)
        bar_layout.addWidget(self.status_caption)

        buttons_row = QHBoxLayout()
        buttons_row.setSpacing(10)

        self.start_button = PrimaryPushButton(FluentIcon.PLAY, "Başlat")
        # Sabit minimum genişlik: Qt, setText() sonrası layout boyutunu bir
        # sonraki event-loop turuna kadar yeniden hesaplamıyor. Metin
        # "Başlat"/"Duraklat"/"Devam et" arasında değişince (bkz. _pause/
        # _resume/_on_worker_finished) reposition_overlay() hemen ardından
        # çağrıldığı için ESKİ (dar) boyutla hesaplanıp yeni metni/ikonu
        # kırpıyordu. En uzun etiketi rahatça karşılayan sabit bir minimum
        # genişlik vererek boyutun hiç değişmesine gerek bırakmıyoruz.
        self.start_button.setMinimumWidth(150)
        self.start_button.clicked.connect(self._on_start_pause)
        buttons_row.addWidget(self.start_button)

        self.stop_button = PushButton(FluentIcon.CLOSE, "Durdur")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self._on_stop)
        buttons_row.addWidget(self.stop_button)

        bar_layout.addLayout(buttons_row)

        self.canvas.set_overlay_widget(self.control_bar)

    # ------------------------------------------------------------
    # Sağ panel: kaydırılabilir sidebar (Video/Sınıflar, Sayım, Mod, Sonuçlar)
    # ------------------------------------------------------------
    def _build_sidebar(self):
        sidebar_content = QWidget()
        side_layout = QVBoxLayout(sidebar_content)
        side_layout.setContentsMargins(16, 20, 16, 20)
        side_layout.setSpacing(14)

        # --- Video ve sınıflar ---
        video_card = HeaderCardWidget("Video ve sınıflar")
        video_content = QWidget()
        vc_layout = QVBoxLayout(video_content)
        vc_layout.setContentsMargins(0, 0, 0, 0)
        vc_layout.setSpacing(10)

        self.video_combo = ComboBox()
        self.video_combo.currentTextChanged.connect(self._on_video_selected)
        vc_layout.addWidget(self.video_combo)

        self.class_checks = {}
        for cls_id, cls_name in self.class_names.items():
            row, toggle = _make_toggle_row(cls_name, checked=True)
            toggle.checkedChanged.connect(self._on_class_toggle)
            self.class_checks[cls_id] = toggle
            vc_layout.addWidget(row)

        video_card.viewLayout.addWidget(video_content)
        side_layout.addWidget(video_card)

        # --- Sayım ---
        count_card = HeaderCardWidget("Sayım")
        count_content = QWidget()
        cc_layout = QVBoxLayout(count_content)
        cc_layout.setContentsMargins(0, 0, 0, 0)
        cc_layout.setSpacing(10)

        row, self.count_toggle = _make_toggle_row("Sayım yap (çizgi gerektirir)", checked=True)
        self.count_toggle.checkedChanged.connect(self._on_count_toggle)
        cc_layout.addWidget(row)

        self.clear_line_button = PushButton(FluentIcon.BROOM, "Çizgiyi temizle")
        self.clear_line_button.clicked.connect(self._on_clear_line)
        cc_layout.addWidget(self.clear_line_button)

        count_card.viewLayout.addWidget(count_content)
        side_layout.addWidget(count_card)

        # --- Zaman aralığında ara ---
        search_card = HeaderCardWidget("Zaman aralığında ara")
        search_content = QWidget()
        se_layout = QVBoxLayout(search_content)
        se_layout.setContentsMargins(0, 0, 0, 0)
        se_layout.setSpacing(10)

        # Çoklu sınıf seçimi: qfluentwidgets'ta hazır çoklu-seçim ComboBox
        # yok, bu yüzden her sınıf için işaretlenebilir küçük bir "çip"
        # (checkable PushButton), FlowLayout ile satıra sığdıkça alta
        # kayan bir ızgarada gösteriliyor -- VEYA semantiğini ("birden
        # fazlasına aynı anda basılabilir") görsel olarak da anlatıyor.
        chips_widget = QWidget()
        chips_layout = FlowLayout(chips_widget, needAni=False)
        chips_layout.setContentsMargins(0, 0, 0, 0)
        chips_layout.setHorizontalSpacing(6)
        chips_layout.setVerticalSpacing(6)
        # PillPushButton: qfluentwidgets'ın "hap" biçimli toggle butonu --
        # işaretliyken tema vurgu rengiyle DOLU çiziliyor, düz PushButton'ın
        # checked hâlinin aksine seçili/seçili-değil farkı bir bakışta net.
        self.search_class_chips = {}
        for cls_id, cls_name in self.class_names.items():
            chip = PillPushButton(cls_name)
            chip.setChecked(cls_id == next(iter(self.class_names)))
            chip.toggled.connect(self._on_search_chip_toggled)
            chips_layout.addWidget(chip)
            self.search_class_chips[cls_id] = chip
        se_layout.addWidget(chips_widget)

        # TimeEdit (Compact değil): alanın içine tıklayıp doğrudan klavyeden
        # rakam yazılabiliyor (mm/ss bölümleri arasında ok tuşu/Tab ile
        # gezilir) -- CompactTimeEdit'te bunun yerine odaklanınca bir
        # flyout açılıp sadece yukarı/aşağı ok butonlarıyla tek tek
        # artırıp azaltmak zorunda kalıyordunuz, yazarak girmek yoktu.
        # setTimeRange (aşağıda _on_video_selected'de) hem klavyeden hem
        # oklardan girilen değeri video süresiyle otomatik sınırlıyor.
        #
        # NOT (genişlik): TimeEdit tek başına ~151px (yukarı/aşağı butonlarıyla)
        # -- iki tanesi YAN YANA 340px'lik sidebar'a asla sığmıyordu, tüm
        # sidebar'ı sağa taşırıyordu. Bu yüzden alt alta (dikey) diziliyor;
        # her biri tek başına rahatça sığıyor.
        se_layout.addWidget(CaptionLabel("Başlangıç"))
        self.search_start_time = TimeEdit()
        self.search_start_time.setDisplayFormat("mm:ss")
        se_layout.addWidget(self.search_start_time)

        se_layout.addWidget(CaptionLabel("Bitiş"))
        self.search_end_time = TimeEdit()
        self.search_end_time.setDisplayFormat("mm:ss")
        se_layout.addWidget(self.search_end_time)

        self.search_button = PrimaryPushButton(FluentIcon.SEARCH, "Ara")
        self.search_button.clicked.connect(self._on_range_search_start)
        se_layout.addWidget(self.search_button)

        self.search_progress_bar = ProgressBar()
        self.search_progress_bar.hide()
        se_layout.addWidget(self.search_progress_bar)

        self.search_caption = CaptionLabel("Bir sınıf ve zaman aralığı seçip ara.")
        self.search_caption.setWordWrap(True)
        se_layout.addWidget(self.search_caption)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(8)
        self.search_prev_button = PushButton(FluentIcon.LEFT_ARROW, "Önceki")
        self.search_prev_button.setEnabled(False)
        self.search_prev_button.clicked.connect(self._on_search_prev)
        nav_row.addWidget(self.search_prev_button)
        self.search_position_label = CaptionLabel("")
        self.search_position_label.setAlignment(Qt.AlignCenter)
        nav_row.addWidget(self.search_position_label)
        self.search_next_button = PushButton(FluentIcon.RIGHT_ARROW, "Sonraki")
        self.search_next_button.setEnabled(False)
        self.search_next_button.clicked.connect(self._on_search_next)
        nav_row.addWidget(self.search_next_button)
        se_layout.addLayout(nav_row)

        self.search_export_button = PushButton(FluentIcon.SAVE_AS, "Sonuçları dışa aktar")
        self.search_export_button.setEnabled(False)
        self.search_export_button.clicked.connect(self._on_search_export)
        se_layout.addWidget(self.search_export_button)

        self.search_results_container = QWidget()
        self.search_results_layout = QVBoxLayout(self.search_results_container)
        self.search_results_layout.setContentsMargins(0, 4, 0, 0)
        self.search_results_layout.setSpacing(8)
        se_layout.addWidget(self.search_results_container)

        search_card.viewLayout.addWidget(search_content)
        side_layout.addWidget(search_card)

        # --- İşlem modu ---
        mode_card = HeaderCardWidget("İşlem modu")
        mode_content = QWidget()
        mc_layout = QVBoxLayout(mode_content)
        mc_layout.setContentsMargins(0, 0, 0, 0)
        mc_layout.setSpacing(10)

        self.mode_combo = ComboBox()
        self.mode_combo.addItems(["Canlı izle", "Hızlı işle (arka planda)"])
        self.mode_combo.currentIndexChanged.connect(self._on_mode_combo_changed)
        mc_layout.addWidget(self.mode_combo)

        self.mode_caption = CaptionLabel()
        self.mode_caption.setWordWrap(True)
        mc_layout.addWidget(self.mode_caption)
        self._on_mode_combo_changed(0)

        row, self.save_toggle = _make_toggle_row("Videoyu kaydet", checked=True)
        mc_layout.addWidget(row)

        mode_card.viewLayout.addWidget(mode_content)
        side_layout.addWidget(mode_card)

        # --- Sonuçlar ---
        results_card = HeaderCardWidget("Sonuçlar")
        results_content = QWidget()
        rc_layout = QVBoxLayout(results_content)
        rc_layout.setContentsMargins(0, 0, 0, 0)
        rc_layout.setSpacing(10)

        util_row = QHBoxLayout()
        util_row.setSpacing(10)
        self.snapshot_button = PushButton(FluentIcon.CAMERA, "Anlık görüntü")
        self.snapshot_button.clicked.connect(self._on_snapshot)
        util_row.addWidget(self.snapshot_button)

        self.export_button = PushButton(FluentIcon.SAVE_AS, "Dışa aktar")
        self.export_button.clicked.connect(self._on_export)
        util_row.addWidget(self.export_button)
        rc_layout.addLayout(util_row)

        self.stats_section = QWidget()
        stats_layout = QVBoxLayout(self.stats_section)
        stats_layout.setContentsMargins(0, 6, 0, 0)
        stats_layout.setSpacing(10)

        self.total_card = StatCard("toplam geçiş")
        stats_layout.addWidget(self.total_card)

        self.stat_grid = StatCardGrid(list(self.class_names.values()))
        stats_layout.addWidget(self.stat_grid)
        rc_layout.addWidget(self.stats_section)

        results_card.viewLayout.addWidget(results_content)
        side_layout.addWidget(results_card)

        side_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(sidebar_content)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(340)
        # Sidebar SADECE dikey kaysın -- arama sonuçları eklenince (bkz.
        # _make_result_row) satır içeriği yanlışlıkla 340px'i aşarsa yatay
        # bir kaydırma çubuğu daha belirmesin diye kalıcı olarak kapatıldı.
        # (Asıl düzeltme satırların GENİŞLİĞE SIĞMASI -- bkz. _make_result_row
        # yorumu -- bu sadece ek bir güvence.)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("border: none; background: transparent;")
        return scroll

    # ------------------------------------------------------------
    # Video listesi / ilk kare
    # ------------------------------------------------------------
    def _load_video_list(self):
        videos = list_videos(VIDEOS_DIR)
        if not videos:
            self.status_caption.setText(f"'{VIDEOS_DIR}' içinde video bulunamadı.")
            return
        self.video_combo.addItems(videos)
        self.video_combo.setCurrentIndex(0)  # açılışta ilk video otomatik seçilsin

    def _on_video_selected(self, name):
        if not name:
            return
        self.video_path = VIDEOS_DIR / name
        self.video_info = get_video_info(self.video_path)
        first_frame = get_first_frame(self.video_path)
        if first_frame is not None:
            self.canvas.clear_line()
            self.canvas.set_frame(first_frame)
        self.progress_bar.setRange(0, self.video_info["total_frames"] if self.video_info else 0)
        self.progress_bar.setValue(0)
        self.progress_caption.setText("")

        if self.video_info and self.video_info["fps"]:
            total_seconds = int(self.video_info["total_frames"] / self.video_info["fps"])
        else:
            total_seconds = 0
        max_time = QTime(0, 0, 0).addSecs(max(total_seconds, 1))
        # "mm:ss" formatında saat bölümü hiç GÖSTERİLMİYOR ve kullanıcı
        # tarafından ok/klavye ile ERİŞİLEMİYOR (59:59'un üzerine
        # çıkılamıyor) -- video 1 saatten uzunsa (ör. 1:52:00) formatı
        # "hh:mm:ss"ye çeviriyoruz ki saat girilebilsin. Kısa videolarda
        # gereksiz yere üçüncü bir alan göstermemek için sadece
        # gerektiğinde ekleniyor.
        time_format = "hh:mm:ss" if total_seconds >= 3600 else "mm:ss"
        self.search_start_time.setDisplayFormat(time_format)
        self.search_end_time.setDisplayFormat(time_format)
        self.search_start_time.setTimeRange(QTime(0, 0, 0), max_time)
        self.search_start_time.setTime(QTime(0, 0, 0))
        self.search_end_time.setTimeRange(QTime(0, 0, 0), max_time)
        self.search_end_time.setTime(max_time)
        self._clear_search_results()
        self.search_caption.setText("Bir sınıf ve zaman aralığı seçip ara.")

        self._refresh_line_badge()

    def _on_mode_combo_changed(self, index):
        if index == 1:
            self.mode_caption.setText(
                "Önizleme kapalı, mümkün olan en hızlı şekilde işlenir -- eski terminal "
                "scriptindeki 'SHOW_LIVE=False' ile aynı mantık."
            )
        else:
            self.mode_caption.setText("Her kare gerçek zamanlı ekranda gösterilir.")

    def _on_class_toggle(self):
        # Küme yeniden ATANMIYOR, üzerinde mutasyon yapılıyor -- worker
        # thread'i AYNI nesneye bakıyor, değişikliği anında görür.
        for cid, toggle in self.class_checks.items():
            if toggle.isChecked():
                self.selected_classes.add(cid)
            else:
                self.selected_classes.discard(cid)

    def _on_search_chip_toggled(self, checked):
        # En az bir sınıf her zaman işaretli kalmalı -- kullanıcı
        # sonuncuyu da kapatmaya çalışırsa geri işaretleniyor.
        if checked:
            return
        if not any(chip.isChecked() for chip in self.search_class_chips.values()):
            self.sender().setChecked(True)

    def _on_count_toggle(self):
        self.stats_section.setVisible(self.count_toggle.isChecked())
        self._refresh_line_badge()

    def _on_clear_line(self):
        if self._is_running:
            return
        self.canvas.clear_line()
        self._refresh_line_badge()

    def _on_line_changed(self):
        self._refresh_line_badge()

    def _on_line_blocked(self):
        self._notify(
            "warning", "Çizgi zaten var",
            "Yeni çizgi çizmeden önce 'Çizgiyi temizle'ye bas.",
        )

    def _refresh_line_badge(self):
        """Videonun üzerindeki küçük durum rozetini günceller."""
        if self._is_running:
            return
        if not self.count_toggle.isChecked():
            self.canvas.hide_status_badge()
            return
        if self.canvas.get_line_frame_coords() is not None:
            self.canvas.set_status_badge("Çizgi hazır", kind="ok")
        else:
            self.canvas.set_status_badge("Çizgi çizilmedi -- kareye tıklayıp sürükle", kind="info")

    def _notify(self, kind, title, content):
        """Geçici (birkaç saniyelik) bildirim -- video seçilmedi, çizgi
        çizilmedi gibi kullanıcı hatalarını artık sürekli bir status
        label yerine InfoBar toast'ı olarak gösteriyoruz."""
        factory = InfoBar.warning if kind == "warning" else InfoBar.error
        factory(
            title=title, content=content, orient=Qt.Horizontal, isClosable=True,
            duration=3500, position=InfoBarPosition.TOP, parent=self,
        )

    # ------------------------------------------------------------
    # Başlat / Duraklat / Devam et / Durdur
    # ------------------------------------------------------------
    def _on_start_pause(self):
        if not self._is_running:
            self._begin_session()
        elif not self._is_paused:
            self._pause()
        else:
            self._resume()

    def _begin_session(self):
        if self._is_searching:
            self._notify(
                "warning", "Arama sürüyor",
                "Oynatmayı başlatmadan önce zaman aralığı aramasının bitmesini bekle.",
            )
            return
        if self.video_path is None:
            self._notify("warning", "Video seçilmedi", "Önce bir video seç.")
            return

        line = None
        if self.count_toggle.isChecked():
            line = self.canvas.get_line_frame_coords()
            if line is None:
                self._notify(
                    "warning", "Çizgi eksik",
                    "Sayım açıkken önce çizgi çizmelisin (ya da sayımı kapat).",
                )
                return

        if self.detector is None:
            self.status_caption.setText("Model yükleniyor...")
            # QApplication.processEvents() olmadan bu yazı hiç ekrana
            # çizilmiyor -- Qt, bir sonraki event loop turuna dönmeden
            # repaint yapmıyor, ve hemen altındaki VehicleDetector(...)
            # çağrısı ana thread'i BLOKE ediyor (ilk açılışta birkaç
            # saniye sürebilir). Bu satır, bloke etmeden önce UI'a bir
            # kare çizdirmeye zorluyor ki kullanıcı "donmadı, model
            # yükleniyor" olduğunu görsün.
            QApplication.processEvents()
            self.detector = VehicleDetector(conf_thresh=DEFAULT_CONF_THRESH)

        self.counter = LineCounter(line[0], line[1], self.class_names) if line else None

        self.canvas.set_drawing_enabled(False)
        self.canvas.hide_status_badge()
        self.clear_line_button.setEnabled(False)
        self.mode_combo.setEnabled(False)
        self.count_toggle.setEnabled(False)
        self.video_combo.setEnabled(False)
        self.search_button.setEnabled(False)

        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            self._notify(
                "error", "Video açılamadı",
                f"'{self.video_path.name}' okunamadı -- dosya bozuk ya da desteklenmeyen bir formatta olabilir.",
            )
            self.canvas.set_drawing_enabled(True)
            self.clear_line_button.setEnabled(True)
            self.mode_combo.setEnabled(True)
            self.count_toggle.setEnabled(True)
            self.video_combo.setEnabled(True)
            self.search_button.setEnabled(True)
            return

        self.writer = None
        self._output_video_path = None
        if self.save_toggle.isChecked():
            OUTPUT_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
            output_path = OUTPUT_VIDEOS_DIR / f"detected_{self.video_path.name}"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(
                str(output_path), fourcc, self.video_info["fps"],
                (self.video_info["width"], self.video_info["height"]),
            )
            self._output_video_path = output_path

        self._is_fast_mode = self.mode_combo.currentIndex() == 1
        self._is_running = True
        self._is_paused = False
        self._stopped_by_user = False

        self.progress_bar.setRange(0, self.video_info["total_frames"])
        self.progress_bar.setValue(0)

        self.thread = QThread()
        self.worker = VideoWorker(
            detector=self.detector,
            counter=self.counter,
            cap=self.cap,
            writer=self.writer,
            selected_classes=self.selected_classes,
            total_frames=self.video_info["total_frames"],
            fast_mode=self._is_fast_mode,
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_worker_finished)
        self.thread.start()

        self.stop_button.setEnabled(True)
        self.start_button.setText("Duraklat")
        self.start_button.setIcon(FluentIcon.PAUSE)
        self.status_caption.setText(
            "Hızlı işleniyor (arka planda)..." if self._is_fast_mode else "İzleniyor..."
        )
        self.canvas.reposition_overlay()

    def _pause(self):
        self._is_paused = True
        if self.worker is not None:
            self.worker.pause()
        self.start_button.setText("Devam et")
        self.start_button.setIcon(FluentIcon.PLAY)
        self.status_caption.setText("Duraklatıldı.")
        self.canvas.reposition_overlay()

    def _resume(self):
        self._is_paused = False
        if self.worker is not None:
            self.worker.resume()
        self.start_button.setText("Duraklat")
        self.start_button.setIcon(FluentIcon.PAUSE)
        self.status_caption.setText(
            "Hızlı işleniyor (arka planda)..." if self._is_fast_mode else "İzleniyor..."
        )
        self.canvas.reposition_overlay()

    def _on_stop(self):
        self._stopped_by_user = True
        if self.worker is not None:
            self.worker.stop()

    def _on_worker_finished(self):
        # State sıfırlanmadan ÖNCE özet bilgisini çıkar: kaç kare işlendi
        # (= işlenen video içeriğinin süresi, gerçek işleme süresi değil --
        # hızlı modda bu ikisi farklıdır, kullanıcıya videonun kendi
        # süresini söylemek istiyoruz).
        processed_frames = self.progress_bar.value()
        fps = self.video_info["fps"] if self.video_info else 0
        duration_text = _format_duration(processed_frames / fps) if fps else None
        output_path = self._output_video_path

        self.thread.quit()
        self.thread.wait()
        self.thread = None
        self.worker = None
        self.cap = None
        self.writer = None

        self._is_running = False
        self._is_paused = False
        self.canvas.set_drawing_enabled(True)
        self.clear_line_button.setEnabled(True)
        self.mode_combo.setEnabled(True)
        self.count_toggle.setEnabled(True)
        self.video_combo.setEnabled(True)
        self.search_button.setEnabled(True)
        self.start_button.setText("Başlat")
        self.start_button.setIcon(FluentIcon.PLAY)
        self.stop_button.setEnabled(False)
        self.canvas.reposition_overlay()

        if self._stopped_by_user:
            self.status_caption.setText("Durduruldu.")
        else:
            self.status_caption.setText("Video tamamlandı.")
        self._refresh_line_badge()

        if duration_text is not None and processed_frames > 0:
            content = f"İşlenen video: {duration_text}"
            if output_path is not None:
                content += f" -- kaydedildi: {output_path.name}"
            InfoBar.success(
                title="Durduruldu" if self._stopped_by_user else "Tamamlandı",
                content=content, orient=Qt.Horizontal, isClosable=True,
                duration=4500, position=InfoBarPosition.TOP, parent=self,
            )

    # ------------------------------------------------------------
    # Worker'dan gelen sinyaller (bu metotlar ANA thread'de çalışır)
    # ------------------------------------------------------------
    def _on_frame_ready(self, annotated_bgr, info):
        self._last_annotated_bgr = annotated_bgr
        rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        self.canvas.set_frame(rgb)
        if info is not None:
            self.stat_grid.update_counts(info["counts"])
            self.total_card.set_value(info["total"])

        # Geri basınç: bu kareyi tamamen işledik, worker'a "hazırım" de.
        if self.worker is not None:
            self.worker.ui_ready = True

    def _on_progress(self, frame_idx, total_frames):
        self.progress_bar.setValue(frame_idx)
        self.progress_caption.setText(f"{frame_idx} / {total_frames} kare")

    # ------------------------------------------------------------
    # Anlık görüntü / dışa aktarma
    # ------------------------------------------------------------
    def _on_snapshot(self):
        if self._last_annotated_bgr is None:
            self._notify("warning", "Kare yok", "Kaydedilecek bir kare yok, önce başlat.")
            return
        OUTPUT_SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = OUTPUT_SNAPSHOTS_DIR / f"snapshot_{ts}.png"
        cv2.imwrite(str(out_path), self._last_annotated_bgr)
        InfoBar.success(
            title="Kaydedildi", content=f"Anlık görüntü: {out_path.name}",
            orient=Qt.Horizontal, isClosable=True, duration=3000,
            position=InfoBarPosition.TOP, parent=self,
        )

    def _on_export(self):
        if self.counter is None:
            self._notify("warning", "Sayım yok", "Dışa aktarılacak bir sayım yok.")
            return
        OUTPUT_COUNTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = {
            "video": self.video_path.name if self.video_path else None,
            "timestamp": ts,
            "counts": self.counter.get_counts(),
            "total": self.counter.total(),
        }
        out_path = OUTPUT_COUNTS_DIR / f"counts_{ts}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        InfoBar.success(
            title="Dışa aktarıldı", content=f"Sonuçlar: {out_path.name}",
            orient=Qt.Horizontal, isClosable=True, duration=3000,
            position=InfoBarPosition.TOP, parent=self,
        )

    # ------------------------------------------------------------
    # Zaman aralığında arama
    # ------------------------------------------------------------
    def _on_range_search_start(self):
        if self.video_path is None:
            self._notify("warning", "Video seçilmedi", "Önce bir video seç.")
            return
        if self._is_running:
            self._notify(
                "warning", "Oynatma sürüyor",
                "Arama başlatmadan önce canlı oynatmayı durdur.",
            )
            return
        if self._is_searching:
            return

        start_t = self.search_start_time.time()
        end_t = self.search_end_time.time()
        # NOT: .hour() burada her zaman okunuyor -- format "mm:ss" olsa bile
        # (video 1 saatten kısaysa) QTime'ın saat bölümü hep var, sadece
        # gösterilmiyor; bu durumda değeri zaten 0 olur, zararsız.
        start_sec = start_t.hour() * 3600 + start_t.minute() * 60 + start_t.second()
        end_sec = end_t.hour() * 3600 + end_t.minute() * 60 + end_t.second()
        if end_sec <= start_sec:
            self._notify("warning", "Geçersiz aralık", "Bitiş zamanı başlangıçtan sonra olmalı.")
            return

        fps = self.video_info["fps"]
        start_frame = int(start_sec * fps)
        end_frame = min(int(end_sec * fps), self.video_info["total_frames"] - 1)
        target_cls_ids = {cid for cid, chip in self.search_class_chips.items() if chip.isChecked()}
        if not target_cls_ids:
            self._notify("warning", "Sınıf seçilmedi", "En az bir sınıf işaretlemelisin.")
            return

        if self.search_detector is None:
            self.search_caption.setText("Arama modeli yükleniyor...")
            QApplication.processEvents()  # bkz. _begin_session'daki aynı not
            self.search_detector = VehicleDetector(conf_thresh=DEFAULT_CONF_THRESH)

        self._clear_search_results()
        self._is_searching = True
        self.search_button.setEnabled(False)
        self.start_button.setEnabled(False)
        # Arama sürerken video değiştirilirse self.video_path değişir ama
        # arka plandaki RangeSearchWorker hâlâ ESKİ videoyu tarıyor olur --
        # sonuçlar bittiğinde "Göster" yanlış videodan kare okumaya
        # çalışırdı. Video seçiciyi de kilitleyip bu uyuşmazlığı engelliyoruz.
        self.video_combo.setEnabled(False)
        self.search_progress_bar.setRange(0, max(end_frame - start_frame, 1))
        self.search_progress_bar.setValue(0)
        self.search_progress_bar.show()
        self.search_caption.setText("Taranıyor...")

        self.search_thread = QThread()
        self.search_worker = RangeSearchWorker(
            video_path=self.video_path, detector=self.search_detector,
            target_cls_ids=target_cls_ids, start_frame=start_frame, end_frame=end_frame,
        )
        self.search_worker.moveToThread(self.search_thread)
        self.search_thread.started.connect(self.search_worker.run)
        self.search_worker.progress.connect(self._on_range_search_progress)
        self.search_worker.finished.connect(self._on_range_search_finished)
        self.search_worker.error.connect(self._on_range_search_error)
        self.search_thread.start()

    def _on_range_search_progress(self, done, total):
        self.search_progress_bar.setValue(done)

    def _finish_search_ui(self):
        self.search_thread.quit()
        self.search_thread.wait()
        self.search_thread = None
        self.search_worker = None
        self._is_searching = False
        self.search_button.setEnabled(True)
        self.start_button.setEnabled(True)
        self.video_combo.setEnabled(True)
        self.search_progress_bar.hide()

    def _on_range_search_error(self, message):
        self._finish_search_ui()
        self._notify("error", "Arama başarısız", message)

    def _on_range_search_finished(self, events):
        self._finish_search_ui()
        self.search_events = events
        selected_names = [
            self.class_names[cid] for cid, chip in self.search_class_chips.items() if chip.isChecked()
        ]
        classes_text = " / ".join(selected_names)

        if not events:
            self.search_caption.setText(f"Bu aralıkta '{classes_text}' bulunamadı.")
            self._notify("warning", "Sonuç yok", f"Seçilen aralıkta '{classes_text}' tespit edilemedi.")
            return

        self.search_caption.setText(f"{len(events)} sonuç bulundu ({classes_text}).")
        self._populate_search_results(events)
        self.search_prev_button.setEnabled(len(events) > 1)
        self.search_next_button.setEnabled(len(events) > 1)
        self.search_export_button.setEnabled(True)
        self._show_search_result_at(0)
        # Kullanıcı elle aşağı inmek zorunda kalmasın diye sidebar otomatik
        # olarak sonuç listesine kayar.
        self.sidebar_scroll_area.ensureWidgetVisible(self.search_results_container)

    def _clear_search_results(self):
        while self.search_results_layout.count():
            item = self.search_results_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.search_result_rows = []
        self.search_events = []
        self.search_current_index = -1
        self.search_prev_button.setEnabled(False)
        self.search_next_button.setEnabled(False)
        self.search_export_button.setEnabled(False)
        self.search_position_label.setText("")

    def _populate_search_results(self, events):
        fps = self.video_info["fps"]
        self.search_result_rows = []
        for idx, event in enumerate(events):
            row = self._make_result_row(event, idx, fps)
            self.search_results_layout.addWidget(row)
            self.search_result_rows.append(row)

    def _make_result_row(self, event, idx, fps):
        # NOT (yatay kaydırma bugu): sidebar sabit 340px genişlikte
        # (bkz. _build_sidebar). Önceki sürümde küçük resim (72px) + metin
        # + ayrı bir "Göster" butonu yan yana bu genişliği aşıyor, sidebar'a
        # istenmeyen bir yatay kaydırma çubuğu ekliyordu. Düzeltme: "Göster"
        # butonu tamamen kaldırıldı (satırın TAMAMI zaten tıklanabilir --
        # bkz. _ClickableRow/_ClickableImageLabel), küçük resim küçültüldü,
        # metin etiketleri setWordWrap(True) ile -- uzun sınıf adı +
        # zaman aralığı yan yana sığmazsa yatay taşmak yerine ikinci
        # satıra kayıyor.
        row = _ClickableRow()
        row.setAttribute(Qt.WA_StyledBackground, True)
        row.setStyleSheet("border-radius: 8px;")
        row.setCursor(Qt.PointingHandCursor)
        row.clicked.connect(lambda i=idx: self._show_search_result_at(i))
        h = QHBoxLayout(row)
        h.setContentsMargins(6, 6, 6, 6)
        h.setSpacing(8)

        thumb = _ClickableImageLabel()
        thumb.setFixedSize(56, 42)
        thumb.setBorderRadius(6, 6, 6, 6)
        thumb.setCursor(Qt.PointingHandCursor)
        crop = self._crop_thumbnail(event)
        if crop is not None:
            thumb.setImage(crop)
            thumb.setScaledSize(QSize(56, 42))
        thumb.clicked.connect(lambda i=idx: self._show_search_result_at(i))
        h.addWidget(thumb)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        cls_name = self.class_names.get(event["cls_id"], str(event["cls_id"]))
        time_label = BodyLabel(
            f"{cls_name} · {_format_timestamp(event['first_frame'], fps)} - "
            f"{_format_timestamp(event['last_frame'], fps)}"
        )
        time_label.setWordWrap(True)
        conf_label = CaptionLabel(f"%{event['confidence_ratio'] * 100:.0f} güven")
        conf_label.setWordWrap(True)
        text_col.addWidget(time_label)
        text_col.addWidget(conf_label)
        h.addLayout(text_col, stretch=1)

        return row

    def _crop_thumbnail(self, event):
        """Sonuç satırındaki küçük resim için en iyi karedeki kutuyu, biraz
        pay bırakarak kırpar -- tam kareyi değil, sadece aracın kendisini
        gösteren bir 'fotoğraf' hissi versin diye."""
        frame = read_frame_at(self.video_path, event["best_frame_idx"])
        if frame is None:
            return None
        x1, y1, x2, y2 = event["best_box"]
        h, w = frame.shape[:2]
        margin = 12
        x1, y1 = max(x1 - margin, 0), max(y1 - margin, 0)
        x2, y2 = min(x2 + margin, w), min(y2 + margin, h)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        ch_h, ch_w, ch = rgb.shape
        qimg = QImage(rgb.data, ch_w, ch_h, ch * ch_w, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    def _on_search_export(self):
        if not self.search_events:
            self._notify("warning", "Sonuç yok", "Dışa aktarılacak bir arama sonucu yok.")
            return
        fps = self.video_info["fps"]
        OUTPUT_SEARCH_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = {
            "video": self.video_path.name if self.video_path else None,
            "timestamp": ts,
            "results": [
                {
                    "class_name": self.class_names.get(e["cls_id"], str(e["cls_id"])),
                    "start": _format_timestamp(e["first_frame"], fps),
                    "end": _format_timestamp(e["last_frame"], fps),
                    "confidence_ratio": round(e["confidence_ratio"], 3),
                }
                for e in self.search_events
            ],
        }
        out_path = OUTPUT_SEARCH_DIR / f"search_{ts}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        InfoBar.success(
            title="Dışa aktarıldı", content=f"Arama sonuçları: {out_path.name}",
            orient=Qt.Horizontal, isClosable=True, duration=3000,
            position=InfoBarPosition.TOP, parent=self,
        )

    def _on_search_prev(self):
        self._show_search_result_at(self.search_current_index - 1)

    def _on_search_next(self):
        self._show_search_result_at(self.search_current_index + 1)

    def _show_search_result_at(self, idx):
        if not self.search_events:
            return
        idx = max(0, min(idx, len(self.search_events) - 1))
        self.search_current_index = idx
        self.search_position_label.setText(f"{idx + 1} / {len(self.search_events)}")
        for i, row in enumerate(self.search_result_rows):
            active = i == idx
            row.setStyleSheet(
                "background-color: rgba(29, 158, 117, 60); border-radius: 8px;"
                if active else "border-radius: 8px;"
            )
        self._show_search_result(self.search_events[idx])

    def _show_search_result(self, event):
        """Bulunan bir aracın en iyi karesini, aynı görsel stille (renk/
        etiket) kutusu çizili olarak canvas'ta gösterir -- video ile
        aynı çizim kodunu (detector._draw) kullanır, tekrar yazılmaz."""
        frame = read_frame_at(self.video_path, event["best_frame_idx"])
        if frame is None:
            self._notify("error", "Kare okunamadı", "Video dosyasından bu kare okunamadı.")
            return
        cls_name = self.class_names.get(event["cls_id"], str(event["cls_id"]))
        fake_detection = [{
            "box": event["best_box"], "cls_id": event["cls_id"],
            "cls_name": cls_name, "conf": event["best_conf"],
        }]
        annotated = self.search_detector._draw(frame, fake_detection)
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        self.canvas.set_frame(rgb)
        fps = self.video_info["fps"]
        self.status_caption.setText(
            f"Arama sonucu: {cls_name} @ {_format_timestamp(event['best_frame_idx'], fps)}"
        )

    def closeEvent(self, event):
        if self.worker is not None:
            self.worker.stop()
        if self.thread is not None:
            self.thread.quit()
            self.thread.wait()
        if self.search_worker is not None:
            self.search_worker.stop()
        if self.search_thread is not None:
            self.search_thread.quit()
            self.search_thread.wait()
        event.accept()
