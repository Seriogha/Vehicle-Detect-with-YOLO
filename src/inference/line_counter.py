# =====================================================================
# line_counter.py
# ---------------------------------------------------------------------
# Amaç: Kullanıcının arayüzde çizdiği çizgiyi geçen araçları sınıf bazında
# sayar. detector.py'nin ürettiği HAM tracking verisini kullanır.
#
# GÜNCELLEME (4 sayma hatası düzeltildi):
#  1. Çizgi artık gerçek bir SEGMENT olarak sınırlanıyor -- eskiden
#     matematiksel olarak sonsuz bir doğru gibi davranıyordu, segmentin
#     dışındaki hayali kesişimler de sayılıyordu.
#  2. Sınıf ataması artık geçiş anına kadar GÖRÜLEN TÜM karelerin
#     çoğunluğuna göre belirleniyor (self._cls_votes) -- eskiden ekran
#     gösterimi için kullanılan 15 karelik kayan pencere kullanılıyordu,
#     bu da geçiş anında henüz kararsızken yanlış sınıfa kilitlenebiliyordu.
#  3. update() artık detector'ın HAM (burn-in filtresinden geçmemiş)
#     tespitleriyle de çağrılabiliyor -- hızlı geçen araçlar artık
#     kaçırılmıyor (bkz. detector.py: detect_with_data artık hem
#     "stable" hem ham tespitleri birlikte döner).
#  4. Çizginin etrafına küçük bir "ölü bölge" (deadzone) eklendi --
#     çizgi üzerinde duran/titreyen bir araç artık yanlışlıkla
#     sayılmıyor.
# =====================================================================

from collections import defaultdict, Counter


class LineCounter:
    def __init__(self, point1, point2, class_names, deadzone_px=6, segment_margin=0.15):
        """
        point1, point2:  çizginin iki ucu, orijinal video piksel koordinatı.
        class_names:     {id: isim} sözlüğü (configs/classes.yaml'dan).
        deadzone_px:     çizgiye bu kadar piksel mesafede olan tespitler
                          "taraf değiştirdi" sayılmaz -- titremeyi engeller.
        segment_margin:  segmentin uçlarının biraz dışını da tolere eder
                          (0.15 = uzunluğun %15'i kadar taşma kabul edilir),
                          çizgiyi piksel hassasiyetinde çizmen gerekmesin diye.
        """
        self.x1, self.y1 = point1
        self.x2, self.y2 = point2
        self.class_names = class_names
        self.deadzone_px = deadzone_px
        self.segment_margin = segment_margin

        self._dx = self.x2 - self.x1
        self._dy = self.y2 - self.y1
        self._len2 = self._dx ** 2 + self._dy ** 2 or 1e-6  # sıfıra bölmeyi önle

        self._last_side = {}
        self._counted_ids = set()
        # Her track_id için, o ana kadar görülen HAM sınıfların tam sayımı.
        # Sadece son N kare değil, ID'nin başından beri gördüğü her şey.
        self._cls_votes = defaultdict(Counter)

        self.counts = defaultdict(int)

    def _signed_distance(self, x, y):
        """Noktanın çizgiye göre işaretli mesafesi. İşaret = hangi taraf,
        mutlak değer = çizgiye ne kadar yakın (deadzone kontrolü için)."""
        return self._dx * (y - self.y1) - self._dy * (x - self.x1)

    def _projection_t(self, x, y):
        """Noktanın çizgi SEGMENTİ üzerine izdüşümü: 0 = başlangıç ucu,
        1 = bitiş ucu. Segmentin dışına taşan geçişleri filtrelemek için."""
        return ((x - self.x1) * self._dx + (y - self.y1) * self._dy) / self._len2

    def update(self, track_id, cls_id, box_xyxy):
        """Her karede, o karede görünen HER (ham) tespit için çağrılır.
        box_xyxy: (x1, y1, x2, y2) piksel koordinatı."""
        cx = (box_xyxy[0] + box_xyxy[2]) / 2.0
        cy = (box_xyxy[1] + box_xyxy[3]) / 2.0

        # Bu karede görülen ham sınıfı oy olarak kaydet -- geçiş anında
        # kullanılacak "en çok görülen sınıf" hesabı buradan besleniyor.
        self._cls_votes[track_id][cls_id] += 1

        dist = self._signed_distance(cx, cy)

        # Çizgiye çok yakınsa (deadzone içindeyse) taraf bilgisini GÜNCELLEME --
        # titreyen tespitlerin sahte geçiş saymasını böyle engelliyoruz.
        if abs(dist) < self.deadzone_px:
            return

        current_side = 1 if dist > 0 else -1
        previous_side = self._last_side.get(track_id)
        self._last_side[track_id] = current_side

        # İlk kez görüyorsak ya da taraf değişmediyse henüz "geçiş" yok.
        if previous_side is None or current_side == previous_side:
            return
        if track_id in self._counted_ids:
            return

        # Kesişim noktası çizgi SEGMENTİNİN gerçekten üzerinde/yakınında mı?
        # (segment_margin toleransıyla) -- değilse bu, çizginin hayali
        # uzantısında bir yerde olmuş demektir, saymıyoruz.
        t = self._projection_t(cx, cy)
        if t < -self.segment_margin or t > 1 + self.segment_margin:
            return

        self._counted_ids.add(track_id)
        # Geçiş anına kadar biriken TÜM oylardan en sık görüleni kullan --
        # tek bir karenin (belki hatalı) tahminine değil, aracın o güne
        # kadarki tüm geçmişine güveniyoruz.
        final_cls_id = self._cls_votes[track_id].most_common(1)[0][0]
        class_name = self.class_names.get(final_cls_id, str(final_cls_id))
        self.counts[class_name] += 1

    def get_counts(self):
        """{sınıf_adı: sayı} sözlüğünü döner. Hiç geçmeyen sınıflar da 0
        olarak dahil edilir, arayüzde eksik görünmesinler diye."""
        return {name: self.counts.get(name, 0) for name in self.class_names.values()}

    def total(self):
        return sum(self.counts.values())