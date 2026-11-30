# DJI Neo — Otonom Takip Komuta Merkezi (`neo_autonomy`)

**DJI Neo** dronunu **macOS**, **Windows** veya **Linux** üzerinden, **DJI Fly** uygulaması kurulu ve **USB Hata Ayıklama (USB Debugging)** açık **herhangi bir Android telefon** ile otonom takibe (`FOLLOW`, `CIRCLE`, `MANUAL` modları) geçiren 60 FPS masaüstü komuta merkezidir. Kontrol ve acil müdahale için **Sony DualSense**, standart gamepad veya **klavye/fare** kullanılabilir.

> **Not:** İlk çalıştırmada `ultralytics` kütüphanesi `yolov8n.pt` model ağırlığını (~6 MB) otomatik indirir. İlk açılışı internet bağlantısı varken yapmanız yeterlidir; sonrasında tamamen çevrimdışı çalışır.

---

## Teknoloji Yığını ve Mimari

| Bileşen | Dosya / Modül | Sorumluluk |
|---|---|---|
| **Arayüz & 60 Hz Döngü** | `PySide6` ([main_window.py](ui/main_window.py), [video_canvas.py](ui/video_canvas.py)) | `16 ms` `PreciseTimer`, `Format_BGR888` zero-copy video çizimi, Bento kontrol paneli ve HUD |
| **Asenkron Ekran Yakalama** | `scrcpy` + `CaptureWorker` ([scrcpy_manager.py](core/scrcpy_manager.py)) | 60 FPS canlı `scrcpy` akışını arka plan thread'inde yakalar (UI thread'ini bloklamaz) |
| **Görüntü Takibi** | `YOLOv8n` + `ByteTrack` + `PyTorch` (`MPS`/`CUDA`/`CPU`) ([vision_tracker.py](core/vision_tracker.py)) | `InferenceWorker` üzerinde nesne tespiti, 2D Kalman + üstel hız tahminli *Target Coasting*, HSV + CSRT görsel Re-ID |
| **Uçuş Kontrolcüsü** | `PDController` ([pd_controller.py](core/pd_controller.py)) | `dt` tabanlı PD kontrol, *Cubic Expo*, *Slew-Rate Limiter*, *Yaw-Pitch Decoupling* ve `CIRCLE` yörünge rampası |
| **Dokunmatik Enjeksiyon** | `ADBBridge` ([adb_bridge.py](core/adb_bridge.py)) | `scrcpy-server` kontrol soketi üzerinden 2 parmak (Sol + Sağ sanal joystick) dokunma iletimi |
| **Gamepad & Güvenlik** | `DualSenseGuard`, `HealthGuard` ([dualsense_guard.py](core/dualsense_guard.py), [health_guard.py](core/health_guard.py)) | Sağ çubuk anlık override, Üçgen tuşu ile olay kaydı, kare donması ve yönelim denetimi |
| **Adli Kara Kutu** | `BlackBoxRecorder` ([blackbox.py](core/blackbox.py)) | Lock-free `SimpleQueue`, 2 sn toplu `telemetry.csv`, 10 sn RAM ring-buffer (`incidents/`), `session_meta.json` ve `flight_report.md` |

---

## İlk Kurulum

### 1. Sistem Bağımlılıkları (`scrcpy` ve `adb`)
- **macOS (Homebrew):**
  ```bash
  brew install scrcpy android-platform-tools
  ```
- **Windows (PowerShell):**
  ```powershell
  winget install Genymobile.scrcpy
  ```
- **Linux (Ubuntu / Debian):**
  ```bash
  sudo apt install scrcpy android-tools-adb
  ```

### 2. Python Ortamı
```bash
git clone https://github.com/TunaYmc/neo_autonomy.git
cd neo_autonomy
python3 -m venv venv
```

- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  pip install --upgrade pip && pip install -r requirements.txt
  ```
- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  ```

*(NVIDIA GPU'lu Windows/Linux sistemlerde CUDA hızlandırması için `torch`'un CUDA uyumlu sürümünü kurabilirsiniz; Apple Silicon'da `MPS` otomatik seçilir.)*

---

## Günlük Çalıştırma Rehberi

Kurulumu tamamladıktan sonra her kullanımda yalnızca şu adımları izleyin:

1. Android telefonunuzda **USB Hata Ayıklama**'yı açık tutun, USB kablosuyla bilgisayara bağlayın ve **DJI Fly** uygulamasını açın. *(Telefon olmadan test için arayüzdeki **Demo Video** butonunu kullanabilirsiniz.)*
2. Sanal ortamı aktif edip uygulamayı başlatın:
   - **macOS / Linux:**
     ```bash
     cd neo_autonomy && source venv/bin/activate && python main.py
     ```
   - **Windows (PowerShell):**
     ```powershell
     cd neo_autonomy; .\venv\Scripts\Activate.ps1; python main.py
     ```

### Kısayollar ve Kontroller
- **Kalibrasyon:** Ekrandaki Sol/Sağ sanal joystick merkezlerine tıklayın ve çapı DJI Fly joystickleriyle eşleyin (`calibration_profile.json` otomatik kaydedilir).
- **Hedef Seçimi:** Görüntüde takip edilecek nesneye tıklayın veya kutu çizin.
- **`SPACE`:** Otonom takibi başlatır / durdurur.
- **`ESC`:** Acil hover (tüm sanal dokunmaları bırakır).
- **Gamepad / DualSense:** Sağ çubuğa dokunduğunuz anda kontrol `MANUAL` moda geçer; **Üçgen** tuşu son 10 sn + sonraki 2 sn HUD görüntüsünü `logs/flight_*/incidents/` altına kaydeder.

---

## Testleri Çalıştırma

```bash
python3 -m unittest discover -s tests -v
```
