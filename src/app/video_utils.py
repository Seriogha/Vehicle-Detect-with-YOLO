# =====================================================================
# video_utils.py
# ---------------------------------------------------------------------
# Amaç: Streamlit arayüzünün ihtiyaç duyduğu video yardımcı fonksiyonları.
# Video listeleme, ilk kareyi (çizgi çizmek için arka plan resmi olarak)
# çıkarma ve temel video bilgilerini (fps, boyut, toplam kare) okuma.
# =====================================================================

from pathlib import Path
import cv2


def list_videos(videos_dir="data/raw_videos"):
    """Verilen klasördeki tüm .mp4 dosyalarının adlarını alfabetik döner."""
    videos_path = Path(videos_dir)
    if not videos_path.exists():
        return []
    return sorted(p.name for p in videos_path.iterdir() if p.suffix.lower() == ".mp4")


def get_video_info(video_path):
    """Video hakkında temel bilgileri döner: genişlik, yükseklik, fps, toplam kare.
    Video açılamazsa None döner."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": fps if fps and fps > 0 else 30.0,
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


def get_first_frame(video_path):
    """Videonun ilk karesini RGB (numpy array) olarak döner -- çizgi çizme
    ekranında arka plan resmi olarak kullanılır. Okunamazsa None döner.

    NOT: OpenCV kareleri BGR sırasıyla okur ama Streamlit/PIL RGB bekler,
    bu yüzden burada renk kanalları çeviriliyor."""
    cap = cv2.VideoCapture(str(video_path))
    success, frame = cap.read()
    cap.release()

    if not success:
        return None

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)