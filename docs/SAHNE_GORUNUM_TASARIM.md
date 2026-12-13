# Sahne Görünümü — Teknik Tasarım Dokümanı

> **Kapsam ve İlkeler:** Bu doküman, `neo_autonomy` PC sürümü (`Windows` ve `macOS`) web arayüzüne eklenen **Sahne Görünümü** (`Canlı | Hibrit | Sahne`) görüntüleme katmanını ve ileride eklenecek opsiyonel **Çevre Algısı (deneysel)** modülünün altyapısını tanımlar. Kontrol, PD, takip, ADB, DualSense, watchdog, acil durdurma, HOVER, RTH ve `AppConfig` / `engine/settings_schema.py` **kesinlikle değiştirilmez**.

---

## 1. Keşif ve Doğrulama Bulguları (Faz 0)

| Bileşen | Doğrulanan Gerçek Durum |
| :--- | :--- |
| `ui/`, `main.py`, `neo_autonomy_pi/` | Bu depoda mevcut değil (`git diff -- ui main.py` boş). |
| `web/vendor/three/` | `three.module.min.js`, `GLTFLoader.js`, `SkeletonUtils.js` mevcut ve `Simulator3D` tarafından kullanılıyor. |
| `web/assets/models/car.glb` | `meshes=1`, `tris=19,326`, **`skins=0`**, **`anims=0`**, `mats=1` (CC0 1.0). İskeletsiz olduğu için `InstancedMesh` / paylaşılan geometri destekler. |
| `web/assets/models/person.glb` | `meshes=1`, `tris=19,602`, **`skins=0`**, **`anims=0`**, `mats=1` (CC0 1.0). İskeletsiz olduğu için `InstancedMesh` / paylaşılan geometri destekler. |
| DJI Neo Kamera Özelliği | Resmi DJI teknik verisi: **117.6° diyagonal FOV** (~14 mm eşdeğeri odak, 1/2" sensör). Simülatör sabiti: `FOCAL_PX = 816`, `GIMBAL_PITCH_RAD = -0.34`, `VIEWPORT_HEIGHT = 576`. |
| `server/video.py` (`/video`) | `self._clients <= 0` iken kodlayıcı `self._wake_event.wait(timeout=0.2)` üzerinde uyur; sıfır `cv2.resize` / `cv2.imencode` CPU harcar. |
| WS Telemetri & Tespitler | `snap.detections` (`[{track_id, cls_id, label, conf, bbox:[x1,y1,x2,y2]}]`), `snap.frame_w/h`, `snap.frame_seq`, `snap.frame_age_ms` mevcut (`track_id` `-1` olabilir). |
| İstemci MJPEG Durumu | `state.mjpegImg` (`#mjpeg-stream-img`) `onload`/`onerror` ile `state.mjpegReady` bayrağını günceller; ayrı bir istemci "bayat" alarm bandı yok, yalnızca `mjpegReady === false` iken bekleme arka planı çizilir. |

---

## 2. Mimari ve Veri Akışı

```
[WS snap.detections / simYoloDetections]
        │
        ▼ (YALNIZCA görüntüleme katmanı; motor/kontrol hattı değişmez)
┌──────────────────────────────────────────────────────────┐
│ web/js/sceneview/                                        │
│  ├── index.js        (SCENE_VIEW_ENABLED, dinamik yükleme)│
│  ├── math.js         (cropRect, pinhole + k1, zemin ışını)│
│  ├── tracker.js      (EMA + hız, -1 eşleme, teleport, 1.5s)│
│  ├── assets.js       (manifest.json + GLB önbellek + fallback)│
│  ├── sceneContext.js (Çevre Algısı WS/çokgen iskeleti)    │
│  └── renderer.js     (Three.js sahne, InstancedMesh, fog) │
└──────────────────────────────────────────────────────────┘
        │
        ▼
  <canvas id="scene-view-canvas">  (pointer-events: none; z-index güvenlik öğelerinin altında)
```

---

## 3. Projeksiyon Matematiği ve Kamera Modeli (`math.js`)

### 3.1 Kamera Görüntüsü Dikdörtgeni (`cropRect`)
Gelen telefon karesi `(0, 0, W, H)` DJI Fly arayüzü veya siyah mektup kutusu (*letterbox*) içerebilir. Tüm projeksiyon normalize edilmiş `cropRect = { x, y, w, h }` (`[0..1]`, varsayılan `{ x: 0, y: 0, w: 1, h: 1 }`) üzerinde hesaplanır:
- Etkin görüntü alanı: `cx0 = x * W`, `cy0 = y * H`, `cw = w * W`, `ch = h * H`
- Asal nokta (*principal point*): `px0 = cx0 + cw * 0.5`, `py0 = cy0 + ch * 0.5`
- Odak uzaklığı (*px*): `f = focalPx * (ch / 576)` (varsayılan `focalPx = 816`, kullanıcı kaydırıcıyla ayarlayabilir; isteğe bağlı Neo geniş açı radyal düzeltmesi `k1 = 0.0` varsayılan kapalı).

### 3.2 Piksel → Zemin Düzlemi (`y = 0`) Kesişimi
Her tespitin alt-orta noktası `(u, v) = ((x1 + x2) / 2, y2)`:
1. Normalize kamera koordinatı: `nx = (u - px0) / f`, `ny = (v - py0) / f`.
2. Opsiyonel radyal düzeltme (`k1 !== 0`): `r2 = nx*nx + ny*ny`, `scale = 1 / (1 + k1 * r2)`, `nx *= scale`, `ny *= scale`.
3. Kamera ileri ekseni yere `pitchRad` (varsayılan `GIMBAL_PITCH_RAD = -0.34 rad`, aşağı eğik) ile bakar. Dünya ileri `Z+`, sağ `X+`, yukarı `Y+` olmak üzere kamera ışını:
   - `dirX = nx`
   - `dirY = -ny * cos(pitch) + sin(pitch)`
   - `dirZ = ny * sin(pitch) + cos(pitch)`
   *(Not: `pitch < 0` iken merkez ışın `dirY = sin(pitch) < 0` aşağı bakar.)*
4. Zemin (`Y = 0`) kesişimi (`camHeight > 0`):
   - `dirY < -0.02` ise `t = -camHeight / dirY`, `x = dirX * t`, `z = dirZ * t` (maks. `120 m` ile sınırlanır).
   - **Ufuk / Ters Işın Geri Dönüşü (`dirY >= -0.02`):** Sonsuz/NaN/negatif mesafe **asla** üretilmez. Sınıf bazlı ön yükseklik `H_prior` (`insan ~1.70 m`, `araç ~1.55 m`) kullanılarak `z_est = clamp((H_prior * f) / max(8, bboxH), 2, 95)` ile güvenli mesafe hesaplanır.
5. **Sınıf Boyut Çapraz Kontrolü:** Zemin mesafesi `z` üzerinden beklenen piksel yüksekliği `h_exp = (H_prior * f) / max(1, z)` ile `bboxH` karşılaştırılır (`ratio = max(h_exp/bboxH, bboxH/h_exp)`). `ratio > 1.85` ise güvenilirlik skoru düşürülür (konum EMA alfa küçültülür, nesne yarı-saydam çizilir).

### 3.3 Bilinen Sınırlamalar (Dokümante Edilecek)
- **Tahmini Görünüm:** Dron yüksekliği ve anlık pitch/roll telemetriyle gelmediği için yükselme/alçalma ve hızlanmada mesafeler kayabilir (`2 m / 4 m / 8 m` hızlı yükseklik ön ayarları ve kalıcı **"Tahmini görünüm"** ibaresi ile yönetilir).
- **Lens Bozulması:** DJI Neo `117.6°` geniş açılı olduğundan kenarlarda radyal bozulma vardır (`k1` parametresi opsiyoneldir, varsayılan `0`).
- **Yön (Heading):** 2B kutudan doğrudan bilinmez; zemin hızı `>= 0.45 m/s` olduğunda histerezis ile güncellenir, altında son yön korunur.
- **Gecikme / Senkron:** Tespitler inference + ağ gecikmesi nedeniyle videodan eski olabilir; Hibrit modda ayarlanabilir `syncOffsetMs` (varsayılan `0 ms`, hız tabanlı kısa ileri tahmin ile) sunulur.

---

## 4. HUD Dışlama Bölgeleri ve Gelecek Segmentasyon Maskelemesi

- Kullanıcı `cropRect` koordinat uzayında (0..1) dikdörtgen listesi `hudExclusionZones: [{ x, y, w, h }]` tanımlayabilir (`localStorage`).
- **Görüntüleme Filtresi:** Kutunun merkezi bu bölgelerden birinin içindeyse veya örtüşme oranı (`intersectionArea / boxArea`) `>= 0.45` ise **Sahne Görünümünde** gizlenir. Takip/PD/motor hattı etkilenmez.
- **Gelecek Çevre Algısı Maskelemesi:** İleride `SceneContextProvider` girişine gönderilecek karede aynı dikdörtgenler nötr gri (`#808080`) ile boyanarak DJI Fly UI öğelerinin yol/bina olarak segmentlenmesi engellenecektir.

---

## 5. Varlık Yönetimi (`web/assets/sceneview/manifest.json`)

| Alan | Açıklama |
| :--- | :--- |
| `source` | `"glb:/static/assets/models/car.glb"` veya `"primitive:bicycle"` |
| `scale` | Normalize yükseklik çarpanı |
| `yawOffset` | Model yön düzeltmesi (radyan) |
| `yOffset` | Zemin yüksekliği düzeltmesi (m) |
| `color` | Tek tip gri ton hex (`#8E949E` vb.) |
| `priorHeightM` | Sınıf ön yüksekliği (m) |

Yüklenemeyen GLB → o sınıf için otomatik olarak ilkel şekle (*primitive*) düşer, konsola ve arayüze küçük bir uyarı yazar; sahne çökmez.

---

## 6. Çevre Algısı Altyapısı (`engine/scene_context/` ve `sceneContext.js`)

- **Soyut Arayüz:** `SceneContextProvider.process(frame, ts) -> SceneContext`
- **Varsayılan Sağlayıcı:** `NullProvider` (hiçbir iş yapmaz, boş `SceneContext` döndürür).
- **Kayıt Defteri:** `register_provider(name, cls)` / `get_provider(name)` ile `engine/scene_context/config.json` içindeki ada göre tembel yükleme.
- **WS Olayı:** İleride `{"t": "scene_context", "ts": ..., "polygons": [...]}` düşük sıklıkta (≤5 Hz, ≤20 KB) olay olarak gönderilecek; istemcide `sceneContext.js` şu an yok-sayan/boş iskelet kancası sağlar.
- **Otomatik Kapanma Koruması:** Saf mantık sınıfı `SceneContextGuard` — ardışık gecikme > eşik veya bellek/hata aşımında modülü otomatik devre dışı bırakır (birim testli).
- **Çıkarılabilirlik:** `engine/scene_context/` ve `web/js/sceneview/sceneContext.js` tamamen silinse bile uygulama ve tüm testler hatasız çalışır.

---

## 7. Kanca Listesi (Planlanan Minimum Değişiklikler)

- `web/index.html`: `#scene-view-canvas`, görünüm seçici (`Canlı | Hibrit | Sahne`), Hibrit opaklık, `Tahmini görünüm` ibaresi, Sahne ayar çekmecesi/bölümü.
- `web/css/styles.css`: `#scene-view-canvas` (`pointer-events: none`), güvenlik öğeleri `z-index` koruması, Hibrit video karartma/gri katmanı.
- `web/js/main.js`: `SCENE_VIEW_ENABLED` dinamik import, `V` tuşu, `mjpegImg` bağla/kes, tıklama koruması, `simYoloDetections` / `liveDetections` besleme, `selftest.js` entegrasyonu.
- `web/selftest.js`: Saf `sceneview` matematik, takip, maskeleme, manifest ve `SCENE_VIEW_ENABLED=false` testleri.
