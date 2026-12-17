# =====================================================================
# main.py
# ---------------------------------------------------------------------
# Amaç: Masaüstü uygulamasının giriş noktası. QApplication'ı başlatır,
# QFluentWidgets'ın koyu temasını + vurgu rengini uygular, ana pencereyi
# açar.
#
# Görünüm tamamen QFluentWidgets'ın tema/render motoruyla (Fluent Design)
# sağlanır; ayrı bir .qss stil dosyası kullanılmaz.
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
