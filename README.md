# DJI Neo 1 — Akıllı Uçuş Rehberi ve Otonom Takip Komuta Merkezi (`neo_autonomy`)

**DJI Neo 1** dronunu **MacBook Air M4** (Apple Silicon `mps`) ve **Nothing Phone 3** üzerinden otonom araç takibine (Mod A: önden/arkadan takip) geçiren, sahadaki kullanıcıyı adım adım sesli ve görsel olarak yönlendiren masaüstü komuta merkezidir.

> **Önemli Not:** İlk çalıştırmada `ultralytics` kütüphanesi `yolov8n.pt` model ağırlığını (~6 MB) internetten otomatik olarak indirecektir. İlk açılışı internet bağlantısı varken yapın; sonrasında sahada tamamen çevrimdışı çalışır.

---

## 1. MacBook Air M4 Kurulumu (Homebrew + Python)

MacBook Air M4 üzerinde Terminal'i açın ve aşağıdaki komutları sırayla çalıştırın:

```bash
# 1. Sistem bağımlılıklarını (scrcpy ve adb) kurun
brew install scrcpy android-platform-tools

# 2. Proje klasörüne girin
cd neo_autonomy

# 3. Python sanal ortamı oluşturun ve etkinleştirin
python3 -m venv venv
source venv/bin/activate

# 4. Gerekli Python paketlerini yükleyin
pip install --upgrade pip
pip install -r requirements.txt

# 5. Uygulamayı başlatın
python main.py
```

---

## 2. Nothing Phone 3 Hazırlığı

1. **Ayarlar → Telefon Hakkında** bölümüne girin ve **Derleme Numarası** üzerine 7 kez dokunarak *Geliştirici Seçenekleri*'ni açın.
2. **Ayarlar → Sistem → Geliştirici Seçenekleri** altında:
   - **USB Hata Ayıklama (USB Debugging)** seçeneğini açın.
   - **Uyanık Kal (Stay Awake)** seçeneğini açın (şarjdayken ekran kapanmaz).
3. Telefonu USB-C kablosu ile MacBook'a bağlayın ve ekranda çıkan **"USB Hata Ayıklamaya İzin Ver"** penceresinde *"Bu bilgisayardan her zaman izin ver"* kutusunu işaretleyip **İzin Ver**'e dokunun.

---

## 3. Saha Kullanım Akışı (4 Adımlı Sihirbaz)

1. **Adım 1 — Donanım Bağlantısı:** Nothing Phone 3'ü USB-C ile, Sony DualSense kontrolcüsünü Bluetooth veya USB ile MacBook'a bağlayın. Her iki rozet yeşil olduğunda sistem otomatik Adım 2'ye geçer. *(Telefon bağlı değilken Follow veya Circle modunu test etmek için üst çubuktaki **Demo Modu (Video / Görsel Aç)** butonundan `.mp4/.mov` video veya `.jpg/.png` görsel seçebilirsiniz.)*
2. **Adım 2 — Sağ Joystick Kalibrasyonu:** Telefonu yatay tutarak **DJI Fly** uygulamasını açın. Sol video ekranında sağ alt köşede görünen kesikli **Hayalet Joystick** rehberinin içindeki sanal sağ joystick merkezine bir kez tıklayın.
3. **Adım 3 — Kalkış ve Hedef Kilidi:** DualSense ile dronu 3-4 metre yüksekliğe kaldırın, ardından ekranda takip edilecek arabanın üzerine tıklayın.
4. **Adım 4 — Otonom Takip:** `SPACE` tuşuna basın veya **OTONOM TAKİBİ BAŞLAT** butonuna tıklayın.
   - **Acil Müdahale (0 ms):** DualSense analog çubuklarından herhangi birine dokunduğunuz anda otonom sistem kesilir ve kontrol tamamen size geçer.
   - **Acil Hover:** `ESC` tuşuna veya alttaki kırmızı **ACİL DURDUR / HAVADA SABİT KAL** butonuna basın.
