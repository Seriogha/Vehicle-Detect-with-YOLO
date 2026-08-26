# =====================================================================
# main.py
# ---------------------------------------------------------------------
# Amaç: Masaüstü uygulamasının giriş noktası. QApplication'ı başlatır,
# QFluentWidgets'ın koyu temasını + vurgu rengini uygular, ana pencereyi
# açar.
#
# GÜNCELLEME: Elle yazılmış styles.qss + app.setStyle("Fusion") kaldırıldı.
# QFluentWidgets kendi tema/render motorunu (Fluent Design) kullanıyor --
# tüm widget'lar zaten native Qt çiziminde, sadece stil kaynağı değişti.
#
# Çalıştırma (proje kökünden, venv aktifken):
#   python -m src.app.desktop.main
#
# Kurulum:
#   pip install PySide6 PySide6-Fluent-Widgets
# =====================================================================

import sys
from PySide6.QtWidgets import QApplication
from qfluentwidgets import setTheme, Theme, setThemeColor

from src.app.desktop.main_window import MainWindow


def main():
    app = QApplication(sys.argv)

    setTheme(Theme.DARK)
    setThemeColor("#1d9e75")  # eski tasarımdaki yeşil vurgu rengiyle tutarlı

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
