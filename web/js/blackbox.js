// ============================================================================
// DJI Neo Autonomy — Blackbox Circular Telemetry Buffer & Forensic Reports
// ============================================================================

export const MAX_BLACKBOX_FRAMES = 18000;

export class BlackboxBuffer {
  constructor() {
    /** @type {Array<Record<string, any>>} */
    this.frames = [];
  }

  push(frame) {
    this.frames.push(frame);
    // Batch-trim to avoid O(n) shift() on every 60 Hz frame once full
    if (this.frames.length > MAX_BLACKBOX_FRAMES + 512) {
      this.frames = this.frames.slice(this.frames.length - MAX_BLACKBOX_FRAMES);
    }
  }

  getFrames() {
    return this.frames;
  }

  clear() {
    this.frames = [];
  }

  addBookmarkToLatest(note = 'Kullanıcı İşareti') {
    if (this.frames.length === 0) return null;
    const latest = this.frames[this.frames.length - 1];
    latest.bookmark = true;
    latest.bookmark_note = note;
    return latest;
  }
}

export function summarizeBlackbox(frames) {
  if (!frames || frames.length === 0) {
    return {
      totalFrames: 0,
      activeTrackingFrames: 0,
      totalDurationSec: 0,
      effectiveFps: 0,
      dtP50Ms: 0,
      dtP99Ms: 0,
      avgCmdJerk: 0,
      maxCmdJerk: 0,
      avgCenteringDevPct: 0,
      lockedCenteringDevPct: 0,
      maxCenteringDevPct: 0,
      avgErrDistPct: 0,
      maxErrDistPct: 0,
      modeBreakdown: {},
      peakJerkEvent: null,
      peakErrXEvent: null,
      kalmanCoastFrames: 0,
      lostFrames: 0,
      environments: {},
      profiles: {},
      scenarios: {},
      windModes: {},
      detectors: {},
      bookmarks: [],
    };
  }

  const startMs = frames[0].timestamp_ms;
  const endMs = frames[frames.length - 1].timestamp_ms;
  const totalDurationSec = Math.max(0, (endMs - startMs) / 1000);

  let sumJerk = 0;
  let maxJerk = 0;
  let sumAbsErrX = 0;
  let sumLockedErrX = 0;
  let sumAbsErrDist = 0;
  let maxAbsErrDist = 0;
  let lockedFrames = 0;
  let maxAbsErrX = 0;
  let activeTrackingFrames = 0;
  let kalmanCoastFrames = 0;
  let lostFrames = 0;
  const dtList = [];
  const modeStats = {};
  const environments = {};
  const profiles = {};
  const scenarios = {};
  const windModes = {};
  const detectors = {};
  let peakJerkEvent = null;
  let peakErrXEvent = null;
  const bookmarks = [];

  const bumpTag = (map, val) => {
    const k = val ? String(val) : 'unknown';
    map[k] = (map[k] || 0) + 1;
  };

  for (const f of frames) {
    bumpTag(environments, f.environment);
    bumpTag(profiles, f.profile);
    bumpTag(scenarios, f.scenario);
    bumpTag(windModes, f.wind_mode);
    bumpTag(detectors, f.detector);
    if (Number.isFinite(f.dt_ms) && f.dt_ms > 0) dtList.push(f.dt_ms);
    const relSec = Number(((f.timestamp_ms - startMs) / 1000).toFixed(2));
    if (f.cmd_jerk > maxJerk) {
      maxJerk = f.cmd_jerk;
      peakJerkEvent = {
        value: maxJerk,
        relSec,
        flight_mode: f.flight_mode,
        track_state: f.track_state,
        errXPct: Math.abs(f.err_x) * 100,
        errDistPct: Math.abs(f.err_dist) * 100,
      };
    }

    if (f.track_state === 'LOCKED' || f.track_state === 'KALMAN_COAST') {
      sumJerk += f.cmd_jerk;
      const ax = Math.abs(f.err_x);
      const ad = Math.abs(f.err_dist);
      sumAbsErrX += ax;
      sumAbsErrDist += ad;
      if (ax > maxAbsErrX) {
        maxAbsErrX = ax;
        peakErrXEvent = {
          valuePct: ax * 100,
          relSec,
          flight_mode: f.flight_mode,
          track_state: f.track_state,
        };
      }
      if (ad > maxAbsErrDist) maxAbsErrDist = ad;
      activeTrackingFrames++;
      if (f.track_state === 'LOCKED') {
        sumLockedErrX += ax;
        lockedFrames++;
      }
      const m = f.flight_mode || 'Unknown';
      if (!modeStats[m]) {
        modeStats[m] = { frames: 0, sumErrX: 0, sumErrDist: 0, sumJerk: 0 };
      }
      modeStats[m].frames++;
      modeStats[m].sumErrX += ax;
      modeStats[m].sumErrDist += ad;
      modeStats[m].sumJerk += f.cmd_jerk;
    }
    if (f.track_state === 'KALMAN_COAST') kalmanCoastFrames++;
    if (f.track_state === 'LOST') lostFrames++;

    if (f.bookmark) {
      bookmarks.push({
        timestamp_ms: f.timestamp_ms,
        relSec,
        note: f.bookmark_note || 'Kullanıcı İşareti',
        track_state: f.track_state,
        flight_mode: f.flight_mode,
      });
    }
  }

  dtList.sort((a, b) => a - b);
  const dtP50Ms = dtList.length > 0 ? dtList[Math.floor(dtList.length * 0.5)] : 0;
  const dtP99Ms = dtList.length > 0 ? dtList[Math.min(dtList.length - 1, Math.floor(dtList.length * 0.99))] : 0;
  const effectiveFps = totalDurationSec > 0 ? frames.length / totalDurationSec : 0;

  const modeBreakdown = {};
  for (const [m, st] of Object.entries(modeStats)) {
    modeBreakdown[m] = {
      frames: st.frames,
      avgErrXPct: (st.sumErrX / st.frames) * 100,
      avgErrDistPct: (st.sumErrDist / st.frames) * 100,
      avgJerk: st.sumJerk / st.frames,
    };
  }

  const jerkDenom = activeTrackingFrames > 0 ? activeTrackingFrames : frames.length;
  return {
    totalFrames: frames.length,
    activeTrackingFrames,
    totalDurationSec,
    effectiveFps,
    dtP50Ms,
    dtP99Ms,
    avgCmdJerk: sumJerk / jerkDenom,
    maxCmdJerk: maxJerk,
    avgCenteringDevPct: activeTrackingFrames > 0 ? (sumAbsErrX / activeTrackingFrames) * 100 : 0,
    lockedCenteringDevPct: lockedFrames > 0 ? (sumLockedErrX / lockedFrames) * 100 : 0,
    maxCenteringDevPct: maxAbsErrX * 100,
    avgErrDistPct: activeTrackingFrames > 0 ? (sumAbsErrDist / activeTrackingFrames) * 100 : 0,
    maxErrDistPct: maxAbsErrDist * 100,
    modeBreakdown,
    peakJerkEvent,
    peakErrXEvent,
    kalmanCoastFrames,
    lostFrames,
    environments,
    profiles,
    scenarios,
    windModes,
    detectors,
    bookmarks,
  };
}

export function generateTelemetryCsv(frames) {
  const headers = [
    'timestamp_ms',
    'dt_ms',
    'flight_mode',
    'track_state',
    'err_x',
    'err_dist',
    'post_slew_yaw',
    'post_slew_pitch',
    'post_slew_roll',
    'cmd_jerk',
    'adb_left_x',
    'adb_left_y',
    'adb_right_x',
    'adb_right_y',
    'bookmark',
    'environment',
    'profile',
    'scenario',
    'wind_mode',
    'detector',
  ];

  const cleanCsv = (v) => String(v || 'unknown').replace(/,/g, ';');

  const rows = frames.map((f) =>
    [
      Math.round(f.timestamp_ms),
      f.dt_ms.toFixed(2),
      f.flight_mode,
      f.track_state,
      f.err_x.toFixed(5),
      f.err_dist.toFixed(5),
      f.post_slew_yaw.toFixed(4),
      f.post_slew_pitch.toFixed(4),
      f.post_slew_roll.toFixed(4),
      f.cmd_jerk.toFixed(4),
      Math.round(f.adb_left_x),
      Math.round(f.adb_left_y),
      Math.round(f.adb_right_x),
      Math.round(f.adb_right_y),
      f.bookmark ? 1 : 0,
      cleanCsv(f.environment),
      cleanCsv(f.profile),
      cleanCsv(f.scenario),
      cleanCsv(f.wind_mode),
      cleanCsv(f.detector),
    ].join(','),
  );

  return [headers.join(','), ...rows].join('\n');
}

export function generateFlightReportMarkdown(frames) {
  const summary = summarizeBlackbox(frames);
  const nowIso = new Date().toISOString();

  const jerkHealth =
    summary.avgCmdJerk < 0.25
      ? 'NOMİNAL (< 0.25 — Slew-rate limitleyici akıcı)'
      : 'YÜKSEK (>= 0.25 — Agresif manevra veya ani yön değişimi)';

  const centeringHealth =
    summary.avgCenteringDevPct < 8
      ? 'MÜKEMMEL (< %8 merkez sapma)'
      : summary.avgCenteringDevPct < 16
        ? 'KABUL EDİLEBİLİR (%8–%16 sapma)'
        : 'SAPMA YÜKSEK (> %16 — PD kazancı veya hız profili gözden geçirilmeli)';

  const bookmarkLines =
    summary.bookmarks.length > 0
      ? summary.bookmarks
          .map(
            (b, idx) =>
              `- **#${idx + 1}** \`+${b.relSec.toFixed(2)}s\` | Mod: \`${b.flight_mode}\` | Durum: \`${b.track_state}\` — ${b.note}`,
          )
          .join('\n')
      : '- Kayıtlı kullanıcı işareti bulunmuyor.';

  const modeRows = Object.entries(summary.modeBreakdown || {});
  const modeSection =
    modeRows.length > 0
      ? `\n## 1.1 Mod Bazlı Performans\n\n| Mod | Kare | Ort. Merkez (\`err_x\`) | Ort. Mesafe (\`err_dist\`) | Ort. Jerk |\n| :--- | :--- | :--- | :--- | :--- |\n${modeRows
          .map(
            ([m, st]) =>
              `| \`${m}\` | \`${st.frames}\` | \`%${st.avgErrXPct.toFixed(2)}\` | \`%${st.avgErrDistPct.toFixed(2)}\` | \`${st.avgJerk.toFixed(4)}\` |`,
          )
          .join('\n')}\n`
      : '';

  const notes = [];
  if (summary.maxCmdJerk > 0.25) {
    const pj = summary.peakJerkEvent;
    const where = pj
      ? ` (\`+${pj.relSec.toFixed(2)}s\` · Mod: \`${pj.flight_mode}\` · Durum: \`${pj.track_state}\`)`
      : '';
    notes.push(`- **Sarsıntı Uyarısı:** Maksimum \`cmd_jerk\` (\`${summary.maxCmdJerk.toFixed(4)}\`)${where} 0.25 eşiği üzerinde.`);
  } else {
    notes.push(`- **Akıcı Komutlar:** Maksimum \`cmd_jerk\` (\`${summary.maxCmdJerk.toFixed(4)}\`) nominal (< 0.25).`);
  }
  if (summary.avgCenteringDevPct >= 12) {
    notes.push(`- **Merkez Sapma Uyarısı:** Ortalama merkez sapması \`%${summary.avgCenteringDevPct.toFixed(2)}\` (Maks: \`%${(summary.maxCenteringDevPct || 0).toFixed(1)}\`).`);
  } else {
    const px = summary.peakErrXEvent;
    const pWhere = px ? ` (\`+${px.relSec.toFixed(2)}s\` · \`${px.flight_mode}\`)` : '';
    notes.push(`- **Merkez Kilidi Sağlıklı:** Ortalama merkez sapması \`%${summary.avgCenteringDevPct.toFixed(2)}\` (Maks: \`%${(summary.maxCenteringDevPct || 0).toFixed(1)}\`${pWhere}).`);
  }
  if ((summary.avgErrDistPct || 0) >= 12) {
    notes.push(`- **Mesafe Sapma Uyarısı:** Ortalama mesafe hatası \`%${(summary.avgErrDistPct || 0).toFixed(2)}\` (Maks: \`%${(summary.maxErrDistPct || 0).toFixed(1)}\`).`);
  }
  if (summary.lostFrames > 0 || summary.kalmanCoastFrames > 0) {
    notes.push(`- **Takip Sürekliliği:** \`${summary.kalmanCoastFrames}\` kare Kalman kestirimi, \`${summary.lostFrames}\` kare hedef kaybı (\`LOST\`) kaydedildi.`);
  }

  const distHealth =
    (summary.avgErrDistPct || 0) < 8
      ? 'MÜKEMMEL (< %8 mesafe sapma)'
      : (summary.avgErrDistPct || 0) < 16
        ? 'KABUL EDİLEBİLİR (%8–%16 sapma)'
        : 'SAPMA YÜKSEK (> %16 — Pitch kazancı gözden geçirilmeli)';

  const formatTagCounts = (map) => {
    const entries = Object.entries(map || {});
    if (entries.length === 0) return '`-`';
    return entries.map(([k, v]) => `\`${k}\` (${v})`).join(', ');
  };

  return `# Uçuş Adli Raporu — DJI Neo Autonomy

- **Rapor Oluşturma Zamanı:** ${nowIso}
- **Toplam Kayıtlı Kare:** ${summary.totalFrames} (Aktif Takip: ${summary.activeTrackingFrames || 0} · Ort. ${(summary.effectiveFps || 0).toFixed(1)} FPS)
- **Toplam Uçuş / Simülasyon Süresi:** ${summary.totalDurationSec.toFixed(2)} sn
- **Döngü Gecikmesi (\`dt_ms\`):** P50 \`${(summary.dtP50Ms || 0).toFixed(1)} ms\` · P99 \`${(summary.dtP99Ms || 0).toFixed(1)} ms\`

## 0. Deney ve Ortam Özeti

| Alan | Değer |
| :--- | :--- |
| Ortam (\`environment\`) | ${formatTagCounts(summary.environments)} |
| Pilot Profili (\`profile\`) | ${formatTagCounts(summary.profiles)} |
| Senaryo (\`scenario\`) | ${formatTagCounts(summary.scenarios)} |
| Rüzgar (\`wind_mode\`) | ${formatTagCounts(summary.windModes)} |
| Algılayıcı (\`detector\`) | ${formatTagCounts(summary.detectors)} |

## 1. Yönetici Özeti

| Metrik | Değer | Değerlendirme |
| :--- | :--- | :--- |
| Ortalama Komut Sarsıntısı (\`cmd_jerk\`) | \`${summary.avgCmdJerk.toFixed(4)}\` (Maks: \`${summary.maxCmdJerk.toFixed(4)}\`) | ${jerkHealth} |
| Ortalama Merkezleme (\`err_x\`) | \`%${summary.avgCenteringDevPct.toFixed(2)}\` (Kilitli: \`%${(summary.lockedCenteringDevPct || 0).toFixed(2)}\` · Maks: \`%${(summary.maxCenteringDevPct || 0).toFixed(1)}\`) | ${centeringHealth} |
| Ortalama Mesafe Hatası (\`err_dist\`) | \`%${(summary.avgErrDistPct || 0).toFixed(2)}\` (Maks: \`%${(summary.maxErrDistPct || 0).toFixed(1)}\`) | ${distHealth} |
| \`KALMAN_COAST\` Kare Sayısı | \`${summary.kalmanCoastFrames}\` | Engel arkası kestirim süresi |
| \`LOST\` Kare Sayısı | \`${summary.lostFrames}\` | Hedef kaybı yaşanan kareler |
${modeSection}
## 2. İşaretli Zaman Damgaları (Kara Kutu İşaretleri)

${bookmarkLines}

## 3. Kontrol Döngüsü ve Kararlılık Notları

${notes.join('\n')}
`;
}

export function downsampleFrames(frames, maxPts = 240) {
  if (!frames || frames.length <= maxPts) return frames || [];
  const step = frames.length / maxPts;
  const sampled = [];
  for (let i = 0; i < maxPts; i++) {
    sampled.push(frames[Math.min(frames.length - 1, Math.floor(i * step))]);
  }
  return sampled;
}

export function renderTelemetrySvgChart(container, frames, hoverReadoutEl) {
  container.innerHTML = '';
  if (frames.length < 2) {
    container.innerHTML =
      '<div class="empty-chart-hint">Grafik için yeterli telemetri karesi birikmesi bekleniyor...</div>';
    if (hoverReadoutEl) hoverReadoutEl.textContent = '';
    return;
  }

  const sampled = downsampleFrames(frames, 240);
  const width = 860;
  const height = 210;
  const padL = 40;
  const padR = 14;
  const padT = 12;
  const padB = 22;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const startMs = sampled[0].timestamp_ms;

  const toX = (i) => padL + (i / Math.max(1, sampled.length - 1)) * plotW;
  const toY = (v) => padT + ((1 - Math.max(-1, Math.min(1, v))) / 2) * plotH;

  const pathFor = (fn) =>
    sampled
      .map((f, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(fn(f)).toFixed(1)}`)
      .join(' ');

  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.style.width = '100%';
  svg.style.height = '210px';
  svg.style.display = 'block';

  [-1, -0.5, 0, 0.5, 1].forEach((tick) => {
    const y = toY(tick);
    const line = document.createElementNS(ns, 'line');
    line.setAttribute('x1', String(padL));
    line.setAttribute('y1', String(y));
    line.setAttribute('x2', String(width - padR));
    line.setAttribute('y2', String(y));
    line.setAttribute('stroke', tick === 0 ? 'rgba(255,255,255,0.28)' : 'rgba(255,255,255,0.08)');
    if (tick !== 0) line.setAttribute('stroke-dasharray', '4 4');
    svg.appendChild(line);

    const text = document.createElementNS(ns, 'text');
    text.setAttribute('x', String(padL - 6));
    text.setAttribute('y', String(y + 4));
    text.setAttribute('text-anchor', 'end');
    text.setAttribute('fill', 'rgba(235,235,245,0.55)');
    text.setAttribute('font-size', '10');
    text.setAttribute('font-family', 'ui-monospace, monospace');
    text.textContent = tick.toFixed(1);
    svg.appendChild(text);
  });

  const series = [
    { fn: (f) => f.err_x, color: '#5AC8FA' },
    { fn: (f) => f.post_slew_yaw, color: '#30D158' },
    { fn: (f) => f.post_slew_roll, color: '#0A84FF' },
    { fn: (f) => f.post_slew_pitch, color: '#FFD60A' },
  ];

  for (const s of series) {
    const p = document.createElementNS(ns, 'path');
    p.setAttribute('d', pathFor(s.fn));
    p.setAttribute('fill', 'none');
    p.setAttribute('stroke', s.color);
    p.setAttribute('stroke-width', '1.8');
    svg.appendChild(p);
  }

  sampled.forEach((f, i) => {
    if (f.bookmark) {
      const bmLine = document.createElementNS(ns, 'line');
      bmLine.setAttribute('x1', String(toX(i)));
      bmLine.setAttribute('y1', String(padT));
      bmLine.setAttribute('x2', String(toX(i)));
      bmLine.setAttribute('y2', String(height - padB));
      bmLine.setAttribute('stroke', '#BF5AF2');
      bmLine.setAttribute('stroke-width', '1.5');
      bmLine.setAttribute('stroke-dasharray', '3 3');
      svg.appendChild(bmLine);
    }
  });

  const cursor = document.createElementNS(ns, 'line');
  cursor.setAttribute('y1', String(padT));
  cursor.setAttribute('y2', String(height - padB));
  cursor.setAttribute('stroke', 'rgba(255,255,255,0.55)');
  cursor.setAttribute('stroke-width', '1');
  cursor.style.display = 'none';
  svg.appendChild(cursor);

  svg.addEventListener('mousemove', (e) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width - padL;
    const norm = Math.max(0, Math.min(1, relX / plotW));
    const idx = Math.round(norm * (sampled.length - 1));
    const f = sampled[idx];
    cursor.setAttribute('x1', String(toX(idx)));
    cursor.setAttribute('x2', String(toX(idx)));
    cursor.style.display = 'block';
    if (hoverReadoutEl && f) {
      const relSec = ((f.timestamp_ms - startMs) / 1000).toFixed(2);
      hoverReadoutEl.textContent = `t: +${relSec}s · err_x: ${f.err_x.toFixed(3)} · Yaw: ${f.post_slew_yaw.toFixed(3)} · Roll: ${f.post_slew_roll.toFixed(3)} · Pitch: ${f.post_slew_pitch.toFixed(3)} · ${f.track_state}`;
    }
  });

  svg.addEventListener('mouseleave', () => {
    cursor.style.display = 'none';
    if (hoverReadoutEl) hoverReadoutEl.textContent = '';
  });

  container.appendChild(svg);
}
