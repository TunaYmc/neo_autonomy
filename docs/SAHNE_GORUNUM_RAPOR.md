# Sahne Görünümü (`Canlı | Hibrit | Sahne`) — Nihai Durum ve Teknik Rapor

> **Özet:** `neo_autonomy` PC sürümü (`Windows` ve `macOS`) web arayüzüne kontrol/uçuş mantığına dokunmayan, `SCENE_VIEW_ENABLED` sabitiyle tek noktadan kapatılabilen, çıkarılabilir **Çevre Algısı** altyapısına sahip üç boyutlu **Sahne Görünümü** görüntüleme katmanı eklendi.

---

## 1. Tamamlanan Fazlar ve Özellikler

### Faz 0 — Keşif ve Tasarım
- `car.glb` (`19,326` üçgen, `skins=0`, `anims=0`) ve `person.glb` (`19,602` üçgen, `skins=0`, `anims=0`) doğrulandı (`web/assets/models/`).
- DJI Neo resmi kamera bilgisi doğrulandı (`117.6°` diyagonal FOV, `14 mm` eşdeğeri odak, 1/2" sensör; simülatör sabiti `FOCAL_PX = 816`, `GIMBAL_PITCH_RAD = -0.34`).
- `server/video.py` (`/video`) kodlayıcısının istemci yokken (`_clients <= 0`) uyuyarak sıfır `cv2.imencode` CPU harcadığı doğrulandı.
- Tasarım dokümanı ([docs/SAHNE_GORUNUM_TASARIM.md](file:///home/tuna/neo_autonomy/docs/SAHNE_GORUNUM_TASARIM.md)) ve ölçüm betiği ([tools/measure_scene_perf.py](file:///home/tuna/neo_autonomy/tools/measure_scene_perf.py)) oluşturuldu.

### Faz 1 — Sahne Çekirdeği & Çevre Algısı Altyapısı
- **`web/js/sceneview/`:**
  - `math.js`: `cropRect` (`0..1`) tabanlı pinhole izdüşüm, opsiyonel `k1` radyal düzeltme (varsayılan `0`), sınıf yükseklik çapraz kontrolü (`confidence`), ufuk/ters ışın güvenli geri dönüşü, `NaN`/negatif/sıfır alan koruması, `hudExclusionZones` filtresi ve `1,5 sn` MJPEG ısınma yardımcısı.
  - `tracker.js`: `track_id >= 0` kimlik eşleştirme + `-1` yakınlık eşleştirme, `ByteTrack` / `predict` ID değişimlerinde (`< 1.8 m`) **mekânsal klonlanma önleme**, `lockedBox` ile simülatör kilitli hedef eşleştirme, EMA + hız yumuşatma, `8 m` ışınlanma koruması, `1,5 sn` solma toleransı, `>= 0.45 m/s` histerezisli yön tahmini ve maks. `40` nesne sınırı.
  - `assets.js` + `web/assets/sceneview/manifest.json`: Kod değiştirmeden model/ölçek/ofset/renk tanımlama, `Simulator3D` ile paylaşılan GLB önbelleği, tek tip gri materyal, yüklenemeyen modellerde otomatik ilkel şekle (*primitive*) düşüş.
  - `renderer.js`: `InstancedMesh` havuzları, siyah zemin + ufuk sisi, beyaz 3B dron modeli (canlı Pitch/Roll/Yaw eğimi ve dönen 4 rotor), `inspectorOpen` açıkken `camera.setViewOffset` ile dronun açık alanın tam yatay ortasına hizalanması, seçili (`isLocked`) hedef için parlak `#3B9BFF` mavi vurgu + zemin halkası + dikey işaretçi, mesafeyle opaklık azaltma, `low` (30 FPS) / `medium` / `high` kalite ön ayarları, `Canlı` modda ve `document.hidden` iken rAF durdurma + `dispose()`.
  - `sceneContext.js`: İleride eklenecek `scene_context` WS olayı için çıkarılabilir boş iskelet.
  - `index.js`: `SCENE_VIEW_ENABLED` sabiti ve dinamik import girişi.
- **`engine/scene_context/`:**
  - `SceneContextProvider` arayüzü, `NullProvider`, JSON tabanlı kayıt defteri (`config.json`), WS olay boyutu sınırı (`<= 20 KB`), ardışık gecikme/hata eşiklerinde otomatik kapanma koruması (`SceneContextGuard`) ve modül silinse bile uygulamanın çalışmasını kanıtlayan testler ([tests/test_scene_context.py](file:///home/tuna/neo_autonomy/tests/test_scene_context.py)).

### Faz 2 & Faz 3 — Görünüm Arayüzü ve Görsel Cila
- Üst çubuk seçicisi: **`Canlı | Hibrit | Sahne`** + **`V`** kısayolu (`INPUT`/`TEXTAREA`/`SELECT` içinde, tekrarda ve `Ctrl`/`Alt`/`Meta` ile tetiklenmez).
- **Hibrit Mod:** Karartılmış canlı/simülasyon görüntüsü üzerinde perspektif hizalı 3B modeller (`Video Opaklığı` `0–100%` siyah örtü katmanı; ağır CSS filtre yok).
- **Sahne Modu:** MJPEG akışı kapatılır (`#mjpeg-stream-img` boşaltılır), çıkışta `1,5 sn` ısınma penceresiyle yeniden bağlanır; 2B hedef kutuları gizlenir, kalibrasyon/hedef tıklamaları devre dışı bırakılıp uyarı gösterilir.
- **Ayarlar & Güvenlik:** Tüm tercihler `localStorage` (`neo_autonomy_scene_view_v1`) içinde tutulur (`AppConfig` ve `engine/settings_schema.py` değişmedi). Kalıcı **`Tahmini görünüm`** ibaresi, **2 m / 4 m / 8 m** yükseklik ön ayarları, **Kırpma Dikdörtgeni** kılavuzu, **HUD Maskesi Çiz** düzenleyicisi ve **Simülasyon dünya verisi** seçeneği eklendi. Tüm güvenlik öğeleri `z-index: 24` ile sahnenin üstünde ve tıklanabilir kaldı.

### Faz 4 — Dokümantasyon
- [README.md](file:///home/tuna/neo_autonomy/README.md#L94-L110) içine **Sahne Görünümü** kullanım, `V` tuşu, kırpma/maskeleme, `manifest.json`, çıkarılabilirlik ve bilinen sınırlar bölümü eklendi.

---

## 2. Değişen ve Eklenen Dosyalar (Kanca Listesi)

| Dosya | Rol / Kanca |
| :--- | :--- |
| `web/js/sceneview/*` & `web/assets/sceneview/manifest.json` | Sahne Görünümü çekirdeği, matematik, takip, varlık yükleyici, Three.js renderer ve Çevre Algısı iskeleti |
| `engine/scene_context/{__init__,provider}.py`, `config.json` | Çıkarılabilir Çevre Algısı sağlayıcı arayüzü ve koruma mantığı |
| `web/index.html` (`L28-35`, `L92-97`, `L530-575`) | `#hybrid-video-dimmer`, `#scene-view-canvas`, `#scene-estimate-badge`, `#view-mode-segment`, `#scene-view-panel` |
| `web/css/styles.css` (`L1501-1588`) | Katman `z-index` ve `pointer-events: none` kuralları, güvenlik öğeleri `z-index: 24` |
| `web/js/canvasHud.js` (`L75-225`) | `hideBoxesInHud`, `suppressWaitingBackdrop`, `cropGuideVisible` / `hudZoneDraft` |
| `web/js/main.js` (`L16-2960`) | `localStorage`, dinamik `import('./sceneview/index.js')`, `V` tuşu, `mjpegImg` aç/kapa, `lockedBox`/dron telemetrisi |
| `web/selftest.js` (`L16-290`) | Saf JS `sceneview` birim testleri (tur hatası, kırpma, HUD maskesi, klon önleme, `lockedBox`, ısınma) |
| `tests/test_scene_context.py` | `NullProvider`, kayıt defteri, `SceneContextGuard`, 20 KB WS yük sınırı ve çıkarılabilirlik testi |
| `docs/SAHNE_GORUNUM_TASARIM.md`, `tools/measure_scene_perf.py`, `README.md` | Teknik tasarım, ölçüm betiği ve kullanıcı dokümantasyonu |

---

## 3. Doğrulama ve Ölçüm Sonuçları

- **Korunan Dosyalar (`git diff --stat -- ui main.py requirements.txt tests/test_core.py`):** **Boş** (hiçbir değişiklik yok).
- **CSP Kontrolü:** **CSP_CLEAN_OK** (sıfır harici URL, sıfır inline script/eval).
- **JS Sözdizimi (`node --check`):** **0 hata**.
- **Python Testleri:**
  - `tests.test_core` + `tests.test_engine` + `tests.test_scene_context`: **138/138 OK** (`4.459s`).
  - `tests.test_server`: **11/11 OK** (`6.917s`).
- **Node ESM Çekirdek Doğrulaması:**
  - `projectWorldToScreen` → `projectBboxToGround` tur hatası: `roundTripErrX: 0.0000`, `roundTripErrZ: 0.0000`.
  - `ByteTrack` ID değişiminde (`id:1 → id:4`) klon oluşmadığı ve `lockedBox` eşleşmesi doğrulandı (`SCENE_POLISH_OK`).
- **`PreviewEncoder` Regresyon & CPU Ölçümü:**

| Mod | İstemci (`/video`) | `preview_fps` | `encode_ms` | Not |
| :--- | :--- | :--- | :--- | :--- |
| `Sahne` | `0` | `0.0` | `0.00 ms` | Kodlayıcı thread uyur (`cv2.imencode` CPU = 0) |
| `Canlı` | `1` | `45.4` | `0.75 ms` | Mevcut Canlı akış korunur |

### Windows & macOS Canlı Ölçüm Tablosu (Kullanıcı Ortamı)
> Linux test ortamında GPU/donanım akışı bulunmadığından Windows ve macOS canlı değerleri sahada aşağıdaki komutlarla doldurulur:
> 1. Sunucu çalışırken: `python tools/measure_scene_perf.py --url <http://127.0.0.1:PORT> --cookie "session=..."`
> 2. Tarayıcı konsolunda: `window.__neoScenePerf()` (`Canlı`, `Hibrit`, `Sahne` için `fpsSmooth` ve `sceneDrawCalls`)

| Platform | Mod | Tarayıcı FPS (`fpsSmooth`) | `sceneDrawCalls` | Sunucu CPU (`%`) | Not |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Windows | `Canlı / Hibrit / Sahne` | *sahada ölçülecek* | *sahada ölçülecek* | *sahada ölçülecek* | `measure_scene_perf.py` |
| macOS | `Canlı / Hibrit / Sahne` | *sahada ölçülecek* | *sahada ölçülecek* | *sahada ölçülecek* | `measure_scene_perf.py` |

---

## 4. Bilinen Sınırlar
1. **Yaklaşık Konum:** Dron yüksekliği ve anlık pitch/roll telemetriyle gelmediği için yükseklik değişimlerinde mesafe tahmini kayabilir (`Tahmini görünüm` ibaresi ve `2 m / 4 m / 8 m` ön ayarları sunulur).
2. **Geniş Açı Lens:** DJI Neo `117.6°` geniş açılı lensi kenarlarda bozulma üretebilir (`k1` parametresi opsiyoneldir, varsayılan `0`).
3. **Yön (Heading):** 2B kutudan doğrudan bilinmez; zemin hızı `>= 0.45 m/s` iken histerezis ile tahmin edilir.
4. **Senkron Gecikmesi:** Tespitler video karesine göre kısa gecikme gösterebilir (`syncOffsetMs` ile ayarlanabilir).
5. **Çevre Algısı (Yol/Bina/Ağaç):** Yalnızca altyapı (`NullProvider`) hazırdır; gerçek segmentasyon modeli ayrı bir sonraki aşamada eklenecektir.
