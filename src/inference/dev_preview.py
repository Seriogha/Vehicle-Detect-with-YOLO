from pathlib import Path
import cv2
from src.inference.detector import VehicleDetector

# =====================================================================
# AYARLAR
# SHOW_LIVE = True  -> Ekranda canlı izle (q ile erken çıkabilirsin)
# SHOW_LIVE = False -> Pencere açma, tüm videoyu arka planda kaydet
# =====================================================================
SHOW_LIVE = True


def center_window(window_name, window_width, window_height):
    """OpenCV penceresini ekranın ortasına konumlandırır (sadece görsel
    rahatlık için; algılama/kayıt sonucunu etkilemez)."""
    screen_width = 1920
    screen_height = 1080

    try:
        # Windows'ta gerçek ekran çözünürlüğünü al; başka bir OS'ta veya
        # bu API kullanılamıyorsa yukarıdaki varsayılan (1920x1080) kalır.
        import ctypes
        screen_width = ctypes.windll.user32.GetSystemMetrics(0)
        screen_height = ctypes.windll.user32.GetSystemMetrics(1)
    except Exception:
        pass

    x_pos = max((screen_width - window_width) // 2, 0)
    y_pos = max((screen_height - window_height) // 2, 0)
    cv2.moveWindow(window_name, x_pos, y_pos)


def main():
    # 1. Video Yolu — test etmek istediğin videoyu değiştirmek için burayı güncelle
    video_path = Path("data/raw_videos/highway1.mp4")

    if not video_path.exists():
        print(f"HATA: '{video_path}' bulunamadı! Lütfen video adını kontrol edin.")
        return

    # 2. Temiz Çıktı Klasörü ve Üzerine Yazma (Overwrite) Kontrolü
    # Çıktı her zaman "detected_<orijinal_video_adı>" olarak kaydedilir; aynı
    # videoyu tekrar işlersen eski kayıt otomatik silinip yenisiyle değiştirilir.
    output_dir = Path("outputs/videos")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"detected_{video_path.name}"

    if output_path.exists():
        print(f" -> Eski kayıt algılandı, üzerine yazılacak: '{output_path.name}'")
        try:
            output_path.unlink()
        except Exception:
            pass

    # 3. Dedektörü ve Videoyu Başlat
    # conf_thresh burada auto_label.py'dekinden (0.25) daha yüksek (0.40):
    # amaç insan kontrolü için bol tahmin değil, gerçek kullanımda az yanlış pozitif.
    detector = VehicleDetector(conf_thresh=0.40)
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Hata: Video dosyası açılamadı!")
        return

    # 4. Video Özellikleri ve VideoWriter Kurulumu
    # Çıktı videosu, girdiyle aynı çözünürlük/fps'te ve aynı anda (kare kare) yazılır.
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps == 0:
        fps = 30  # bazı video/codec kombinasyonlarında OpenCV fps'i okuyamayabilir; makul bir varsayılan

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    # 5. Canlı İzleme Penceresi Ayarları (Sadece SHOW_LIVE = True ise çalışır)
    pencere_adi = f"YOLOv8 Canli Tespit - {video_path.name}"
    if SHOW_LIVE:
        cv2.namedWindow(pencere_adi, cv2.WINDOW_NORMAL)
        window_width = 1280
        window_height = 720
        cv2.resizeWindow(pencere_adi, window_width, window_height)
        center_window(pencere_adi, window_width, window_height)
        print(" -> [CANLI MOD] Video ekranda oynatılıyor ve kaydediliyor. Çıkmak için 'q' tuşuna basın.")
    else:
        print(f" -> [ARKA PLAN MODU] Ekransız hızlı render başladı! Toplam Kare: {total_frames}")

    # 6. Ana İşleme Döngüsü — video bitene kadar kare kare oku, tespit et, yaz
    processed_frames = 0
    while True:
        success, frame = cap.read()
        if not success:
            print("\n -> Video tamamlandı.")
            break

        processed_frames += 1

        # Modelden çizilmiş kareyi al (detector.py: tespit + takip + kutu çizimi)
        islenmis_frame = detector.detect(frame)
        # İşlenmiş kareyi her koşulda (canlı izlense de izlenmese de) çıktı dosyasına yaz
        writer.write(islenmis_frame)

        # Mod kontrolü: Ekranda göster mi, yoksa terminalde ilerleme mi bas?
        if SHOW_LIVE:
            cv2.imshow(pencere_adi, islenmis_frame)
            # waitKey(25): ~25ms bekle (görüntüleme için gerekli) ve 'q' tuşuna basıldı mı kontrol et
            if cv2.waitKey(25) & 0xFF == ord('q'):
                print(" -> Kullanıcı tarafından erken çıkış yapıldı.")
                break
        else:
            # Her 50 karede bir terminale yüzde bilgisini yaz (Ekransız hızda)
            if processed_frames % 50 == 0 or processed_frames == total_frames:
                yuzde = int((processed_frames / total_frames) * 100) if total_frames > 0 else 0
                print(f" -> İşleniyor: [{processed_frames}/{total_frames}] (%{yuzde})", end="\r")

    # 7. Kaynakları Kapat (dosya tutamaçlarını serbest bırak, pencereyi kapat)
    cap.release()
    writer.release()
    if SHOW_LIVE:
        cv2.destroyAllWindows()
        
    print(f"\n=== İŞLEM TAMAMLANDI ===")
    print(f" -> Kaydedilen Çıktı: '{output_path.resolve()}'")


if __name__ == "__main__":
    main()