# =====================================================================
# YARDIMCI SCRIPT (pipeline'ın parçası değil, sadece etiketleme sırasında
# elle çalıştırılır): Label Studio tarayıcıda çalıştığı için, yerel
# diskteki görüntüleri gösterebilmesi adına onları bir HTTP sunucu
# üzerinden servis etmek gerekiyor. Bu script datasets/batch_002_cimento/images
# klasörünü 8081 portunda CORS izinli olarak yayınlar; convert_to_ls.py'nin
# ürettiği JSON'daki "image" alanları bu sunucudan servis edilen dosyalara
# işaret eder. Label Studio ile etiketleme yapılırken bu script açık kalmalı.
# =====================================================================
import os
from http.server import HTTPServer, SimpleHTTPRequestHandler

class CORSRequestHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # Tarayıcıya "Her yerden gelen isteklere izin ver" diyoruz (CORS kilidini açar).
        # Label Studio genelde farklı bir portta/origin'de çalıştığından
        # bu olmadan tarayıcı görüntü isteklerini engeller.
        self.send_header('Access-Control-Allow-Origin', '*')
        super().end_headers()

os.chdir('datasets/batch_002_cimento/images')
print("CORS destekli sunucu 8081 portunda çalışıyor. Label Studio resimlere bu adresten erişebilir.")

# Sonsuz döngüde istekleri dinler; durdurmak için terminalde Ctrl+C gerekir.
HTTPServer(('localhost', 8081), CORSRequestHandler).serve_forever()