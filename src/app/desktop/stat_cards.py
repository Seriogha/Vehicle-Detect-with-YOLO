# =====================================================================
# stat_cards.py
# ---------------------------------------------------------------------
# Amaç: Her araç sınıfı için "kaç tanesi çizgiyi geçti" sayısını modern,
# kart görünümünde gösteren widget'lar (QFluentWidgets CardWidget tabanlı).
#
# GÜNCELLEME: Her kartın sol kenarındaki renk şeridi, detector.py'nin
# video üzerinde çizdiği kutu rengiyle AYNI deterministik paletten
# atanıyor (bkz. _class_colors) -- kullanıcı "araba" kartındaki rengi
# videodaki araba kutusunun rengiyle bir bakışta eşleştirebilsin diye.
# =====================================================================

import numpy as np
from PySide6.QtWidgets import QFrame, QVBoxLayout, QHBoxLayout, QWidget, QGridLayout
from qfluentwidgets import CardWidget, StrongBodyLabel, CaptionLabel


def _class_colors(count):
    """detector.py'deki `np.random.seed(42); np.random.randint(0, 255,
    size=(N, 3))` ile AYNI deterministik renk dizisini üretir. Mantık
    burada bağımsızca tekrarlanıyor (detector.py'ye/model yüklemeye
    bağımlılık yaratmadan kartlar kurulabilsin diye), ama aynı tohum +
    aynı sıra (sınıf id sırası) kullanıldığı için sonuç birebir aynı."""
    rng = np.random.RandomState(42)
    colors = rng.randint(0, 255, size=(count, 3))
    return ["#%02x%02x%02x" % tuple(int(c) for c in row) for row in colors]


class StatCard(CardWidget):
    def __init__(self, label_text, color="#1d9e75", parent=None):
        super().__init__(parent)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        self.swatch = QFrame()
        self.swatch.setFixedSize(6, 30)
        self.swatch.setStyleSheet(f"background-color: {color}; border-radius: 3px;")
        layout.addWidget(self.swatch)

        text_col = QVBoxLayout()
        text_col.setSpacing(0)
        self.value_label = StrongBodyLabel("0")
        self.name_label = CaptionLabel(label_text)
        text_col.addWidget(self.value_label)
        text_col.addWidget(self.name_label)

        layout.addLayout(text_col)
        layout.addStretch(1)

    def set_value(self, value):
        self.value_label.setText(str(value))


class StatCardGrid(QWidget):
    """Sınıf isimlerine göre kart oluşturup 2 sütunluk grid'e yerleştirir,
    sayıları tek bir update_counts() çağrısıyla toplu günceller.

    class_names: sınıf id sırasına göre (0, 1, 2, ...) sıralı isim listesi
    -- bu sıra, kart renklerinin detector.py'deki kutu renkleriyle
    eşleşmesi için önemlidir (bkz. _class_colors)."""

    def __init__(self, class_names, parent=None):
        super().__init__(parent)
        self._cards = {}
        colors = _class_colors(len(class_names))

        grid = QGridLayout(self)
        grid.setSpacing(10)
        grid.setContentsMargins(0, 0, 0, 0)

        for i, name in enumerate(class_names):
            card = StatCard(name, color=colors[i])
            self._cards[name] = card
            grid.addWidget(card, i // 2, i % 2)

    def update_counts(self, counts: dict):
        for name, card in self._cards.items():
            card.set_value(counts.get(name, 0))
