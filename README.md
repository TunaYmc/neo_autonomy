# DJI Neo 1 — Akıllı Uçuş Rehberi ve Otonom Takip Komuta Merkezi (`neo_autonomy`)

**DJI Neo 1** dronunu **macOS (Apple Silicon `mps`)** veya **Windows 10/11 (`cuda` / `cpu`)** üzerinden **Nothing Phone 3** ve **Sony DualSense** ile otonom araç takibine (`FOLLOW`, `CIRCLE` ve `MANUAL` modları) geçiren masaüstü komuta merkezidir.

> **Önemli Not:** İlk çalıştırmada `ultralytics` kütüphanesi `yolov8n.pt` model ağırlığını (~6 MB) internetten otomatik olarak indirecektir. İlk açılışı internet bağlantısı varken yapın; sonrasında sahada tamamen çevrimdışı çalışır.

---

## 1. macOS (Apple Silicon) Kurulumu

Terminal'i açın ve aşağıdaki komutları çalıştırın:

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

## 2. Windows 10 / 11 (PowerShell) Kurulumu

PowerShell'i açın ve aşağıdaki komutları çalıştırın:

```powershell
# 1. Sistem bağımlılıklarını (scrcpy + adb dahil) kurun
winget install Genymobile.scrcpy
# (Alternatif olarak scrcpy klasörünü indirip içindeki adb.exe ve scrcpy.exe yolunu PATH'e ekleyin)

# 2. Proje klasörüne girin
cd neo_autonomy

# 3. Python sanal ortamı oluşturun ve etkinleştirin
python -m venv venv
.\venv\Scripts\Activate.ps1

# 4. Gerekli Python paketlerini yükleyin
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Uygulamayı başlatın
python main.py
```

*(NVIDIA GPU'lu Windows sistemlerde CUDA hızlandırması için `torch` paketinin CUDA uyumlu sürümünü kurabilirsiniz; aksi halde sistem otomatik `CPU` ile devam eder.)*

---

## 3. Nothing Phone 3 Hazırlığı

1. **Ayarlar → Telefon Hakkında** bölümüne girin ve **Derleme Numarası** üzerine 7 kez dokunarak *Geliştirici Seçenekleri*'ni açın.
2. **Ayarlar → Sistem → Geliştirici Seçenekleri** altında:
   - **USB Hata Ayıklama (USB Debugging)** seçeneğini açın.
   - **Uyanık Kal (Stay Awake)** seçeneğini açın (şarjdayken ekran kapanmaz).
3. Telefonu USB-C kablosu ile bilgisayara bağlayın ve ekranda çıkan **"USB Hata Ayıklamaya İzin Ver"** penceresinde *"Bu bilgisayardan her zaman izin ver"* kutusunu işaretleyip **İzin Ver**'e dokunun.

---

## 4. Saha Kullanım Akışı

1. **Adım 1 — Bağlantı:** Nothing Phone 3'ü USB-C ile, DualSense'i Bluetooth veya USB ile bağlayın. *(Telefon bağlı değilken test için üst çubuktaki **Demo Video (.mp4)** butonunu kullanabilirsiniz.)*
2. **Adım 2 — Kalibrasyon:** Video üzerinde Sol/Sağ sanal joystick merkezlerine tıklayın ve fare tekerleği (veya sağ paneldeki `-/+` butonları) ile daire çapını (`40px - 220px`) DJI Fly joystickleriyle eşleyin. Kalibrasyon `calibration_profile.json` dosyasına kaydedilir.
3. **Adım 3 — Hedef Kilidi:** DualSense ile dronu 3-4 metre yüksekliğe kaldırın, ardından ekranda takip edilecek arabanın üzerine tıklayın.
4. **Adım 4 — Otonom Takip (`Follow` / `Circle`):** `SPACE` tuşuna basın. DualSense çubuklarına dokunduğunuz anda kontrol 0 ms gecikmeyle size geçer; `ESC` acil hover tetikler.
