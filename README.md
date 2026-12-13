# DJI Neo — Otonom Takip Komuta Merkezi (`neo_autonomy`)

**DJI Neo** dronunu **macOS**, **Windows** veya **Linux** üzerinden, **DJI Fly** uygulaması kurulu ve **USB Hata Ayıklama (USB Debugging)** açık **herhangi bir Android telefon** ile otonom takibe (`FOLLOW`, `CIRCLE`, `MANUAL` modları) geçiren 60 FPS yerel Web Ground Control & 60 FPS Uçuş Simülatörü komuta merkezidir. Kontrol ve acil müdahale için **Sony DualSense** veya standart gamepad kullanılabilir.

> **Not:** İlk çalıştırmada `ultralytics` kütüphanesi `yolov8n.pt` model ağırlığını (~6 MB) otomatik indirir. İlk açılışı internet bağlantısı varken yapmanız yeterlidir; sonrasında tamamen çevrimdışı çalışır.

---

## Teknoloji Yığını ve Mimari

| Bileşen | Dosya / Modül | Sorumluluk |
|---|---|---|
| **Web Arayüzü & Simülatör** | `web/` ([index.html](web/index.html), [main.js](web/js/main.js), [flightEngine.js](web/js/flightEngine.js)) | Apple Liquid Glass GCS, 2D Canvas HUD, 60 FPS yerel uçuş simülatörü ve çevrimdışı Kara Kutu inceleme |
| **Sunucu & 60 Hz Motor** | `FastAPI` + `FlightEngine` ([web_main.py](web_main.py), [flight_engine.py](engine/flight_engine.py), [app.py](server/app.py)) | 60 Hz ana döngü, 30 Hz WebSocket telemetri, MJPEG önizleme ve güvenli oturum/token yönetimi |
| **Asenkron Ekran Yakalama** | `scrcpy` + `CaptureWorker` ([scrcpy_manager.py](core/scrcpy_manager.py), [frame_source.py](engine/frame_source.py)) | Doğrudan H.264 (`scrcpy-server` + PyAV) veya pencere yakalama yedeğiyle 60 FPS canlı akış |
| **Görüntü Takibi** | `YOLOv8n` + `ByteTrack` + `PyTorch` (`MPS`/`CUDA`/`CPU`) ([vision_tracker.py](core/vision_tracker.py)) | `InferenceWorker` üzerinde nesne tespiti, 2D Kalman + üstel hız tahminli *Target Coasting*, HSV + CSRT görsel Re-ID |
| **Uçuş Kontrolcüsü** | `PDController` ([pd_controller.py](core/pd_controller.py)) | `dt` tabanlı PD kontrol, *Cubic Expo*, asimetrik *Slew-Rate Limiter*, *Deadzone* telafisi ve `CIRCLE` yörünge kontrolü |
| **Dokunmatik Enjeksiyon** | `ADBBridge` ([adb_bridge.py](core/adb_bridge.py)) | `scrcpy-server` kontrol soketi üzerinden 2 parmak (Sol + Sağ sanal joystick) nötr ankrajlı dokunma iletimi |
| **Gamepad & Güvenlik** | `DualSenseGuard`, `HealthGuard`, `RTHController` ([dualsense_guard.py](core/dualsense_guard.py), [health_guard.py](core/health_guard.py), [rth_controller.py](core/rth_controller.py)) | Sağ çubuk anlık override, Üçgen tuşu ile olay kaydı, Hibrit RTH ve acil hover korumaları |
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

## Günlük Çalıştırma (`web_main.py`)

Kurulumu tamamladıktan sonra her kullanımda yalnızca şu adımları izleyin:

1. Android telefonunuzda **USB Hata Ayıklama**'yı açık tutun, USB kablosuyla bilgisayara bağlayın ve **DJI Fly** uygulamasını açın. *(Telefon olmadan test için arayüzdeki **60 FPS Simülatör** modunu veya **Demo Video** yüklemeyi kullanabilirsiniz.)*
2. Sanal ortamı aktif edip uygulamayı başlatın:
   - **macOS / Linux:**
     ```bash
     cd neo_autonomy && source venv/bin/activate && python web_main.py
     ```
   - **Windows (PowerShell):**
     ```powershell
     cd neo_autonomy; .\venv\Scripts\Activate.ps1; python web_main.py
     ```
   - Varsayılan olarak yerel kontrol URL'si sistem varsayılan tarayıcınızda yeni sekmede (`webbrowser.open(..., new=2)`) açılır (`--browser default`).
   - İsteğe bağlı Chrome/Edge uygulama penceresi modu: `python web_main.py --browser app`.
   - Tarayıcı açmadan yalnızca sunucuyu başlatmak için: `python web_main.py --no-browser`.
   - Varsayılan video kaynağı `--source direct` (pencere açmadan `scrcpy-server` ham H.264 + PyAV ile doğrudan akış; başarısız olursa otomatik olarak `WindowCaptureSource` yedeğine düşer).
   - İsteğe bağlı pencere yakalama modu: `python web_main.py --source window`.

Simülatörde FOLLOW/CIRCLE için sentetik hedef ölçümleri, canlı sistemde kullanılan Python PD kontrolcüsünün ayrı bir örneğine gönderilir (yaklaşık 20 Hz); görüntü ve hareket modeli tarayıcıda çalışır. Simülasyon gerçek YOLO tespiti, RTH, ADB veya dron fiziğinin birebir testi değildir. Fiziksel kumanda kullanıldığında simülasyon modunda uygulamanın canlı dokunma komutları kilitlenir; canlı moda dönmeden önce kumanda çubuklarını ortalayın. Gerçek cihaz güvenliğini uçuşsuz testlerle ayrıca doğrulayın.

---

## Güvenlik Modeli ve Kısayollar
- Sunucu **yalnızca `127.0.0.1`** üzerinde rastgele boş bir porta bağlanır (LAN/telefon erişimi kapalıdır).
- Her açılışta tek seferlik `secrets.token_urlsafe(32)` token üretilir, doğrulandıktan sonra `HttpOnly; SameSite=strict` çereze alınır ve adres çubuğundan temizlenir (`302`).
- WebSocket (`/ws`) `Origin` ve `Host` doğrulaması, sıkı CSP (`default-src 'self'`, inline script yok) ve **tek kontrolcü** kuralı uygulanır (ikinci sekme salt-okunurdur).
- **Kapanma & Kopma Koruması:** Kontrolcü sekmeden 1,5 sn mesaj (`ping` dahil) gelmezse otonom takip otomatik durdurulur (`HOVER`); 2,5 sn içinde yeniden bağlanma olmazsa sunucu temiz şekilde kapanır.
- **Kısayollar:** `Space` (Takip Başlat/Durdur), `Escape` (her koşulda anında Acil Durdur / Hover), `G` (Kara Kutu yer imi), `R` (Hibrit RTH Başlat/İptal). **Gerçek acil durdurma her zaman DualSense Daire tuşudur** (tarayıcı odak kaybederse klavye çalışmaz).

---

## Sahne Görünümü (`Canlı | Hibrit | Sahne`)

Tarayıcıda çalışan, kontrol/uçuş mantığına dokunmayan üç boyutlu düşük poligonlu görüntüleme katmanıdır.

- **Modlar & `V` Kısayolu:** Üst çubuktaki **Canlı | Hibrit | Sahne** seçicisi veya `V` tuşu (metin/sayı/seçim kutusuna yazarken ve `Ctrl`/`Alt`/`Meta` ile tetiklenmez) modlar arasında geçiş yapar:
  - **Canlı:** Mevcut kamera + 2B HUD görünümüdür; 3B Sahne render döngüsü (`rAF`) tamamen durur.
  - **Hibrit:** Gerçek kamera perspektifiyle hizalanmış 3B modelleri karartılmış video üzerine bindirir (**Video Opaklığı** `0–100%` ile ayarlanır).
  - **Sahne:** Koyu zemin, ufuk sisi, beyaz dron modeli ve sanal takip kamerası (**Yakın / Orta / Uzak**) gösterir; MJPEG akışı kapatılarak sunucu kodlama yükü düşürülür.
- **Kamera, Kırpma & HUD Dışlama Bölgeleri:**
  - Sağ paneldeki **Sahne Görünümü (3B)** bölümünden **Kamera Yüksekliği** (`2 m / 4 m / 8 m` ön ayarları veya serbest giriş), **Kamera Eğimi**, **Odak (px)**, opsiyonel **Radyal Düzeltme (`k1`)**, **Senkron Ofseti (ms)**, **Kalite (`Düşük / Orta / Yüksek`)** ve **Zemin Izgarası** ayarlanabilir; tüm kozmetik tercihler tarayıcı `localStorage` içinde saklanır.
  - **Kırpma Dikdörtgeni (`0..1`):** Telefon ekranındaki siyah bantları/arayüzü dışlamak için projeksiyon alanı kırpılabilir ve video üzerinde kılavuzla önizlenebilir.
  - **HUD Maskesi Çiz:** DJI Fly simge/butonlarının üzerine düşen yanlış tespitleri yalnızca Sahne Görünümünde gizler (takip/kontrol hattını etkilemez).
  - **Hedef Seçimi & Kalibrasyon:** `Sahne` modunda tıklama devre dışıdır; hedef seçmek veya kalibrasyon yapmak için `V` ile `Canlı` veya `Hibrit` moda geçin.
- **Model Değiştirme (`manifest.json`):** `web/assets/sceneview/manifest.json` düzenlenerek sınıflar GLB veya ilkel şekillere yönlendirilebilir; yüklenemeyen modeller otomatik ilkel şekle düşer.
- **Çevre Algısı Altyapısı (Çıkarılabilir):** `engine/scene_context/` ve `web/js/sceneview/sceneContext.js` yalnızca opsiyonel sağlayıcı arayüzüdür (`NullProvider`); klasör/dosya silinse bile uygulama ve testler çalışmaya devam eder.
- **Bilinen Sınırlar:** Konum tahmini yaklaşıktır (`Tahmini görünüm`); dron yüksekliği ve eğimi telemetriyle bilinmediği için mesafeler kayabilir, yön (heading) zemin hızından tahmin edilir, DJI Neo `117.6°` geniş açısı kenarlarda radyal bozulma yaratabilir ve tespitler MJPEG görüntüsüne göre kısa gecikme gösterebilir.

---

## Testleri Çalıştırma

```bash
python3 -m unittest discover -s tests -v
```
- Çevrimdışı tarayıcı öz-test sayfası: uygulama açıkken `/static/selftest.html`.

---

## Sorun Giderme
- **Port / başlangıç hatası:** `web_main.py` otomatik boş port seçer; 15 sn içinde `/health` yanıt vermezse net hata verip kapanır.
- **Token / 401 hatası:** Tarayıcıyı ilk açılan URL dışından manuel açtıysanız eski çerez geçersizdir; `web_main.py`'yi yeniden başlatın.
- **Kilit dosyası (`.neo_autonomy.lock`):** Ölü sürece ait eski kilit otomatik temizlenir; çalışan bir `web_main.py` varsa onu kapatmadan yenisi açılmaz.
- **Doğrudan akışta kare gelmiyor:** `--source direct` başarısız olursa otomatik pencere yakalamaya düşer; elle zorlamak için `python web_main.py --source window` kullanın.
- **Modeller hazırlanıyor uyarısı:** İlk açılışta `yolov8n.pt` / `yolov8n-pose.pt` indirilirken/yüklenirken **Takibi Başlat** kilitlidir; yükleme bitince otomatik açılır.
