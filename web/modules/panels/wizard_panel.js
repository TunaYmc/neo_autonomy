/** Right control panel: status dots, alert, stepper, mode/profile/orbit/sliders, joystick calibration, estop. */

import { setClassIfChanged, setDisabledIfChanged, setTextIfChanged } from "../util/dom.js";
import { formatDistanceLabel, formatSigned } from "../util/format.js";
import { isRingOutOfBounds } from "../util/geom.js";

export class WizardPanel {
  constructor(store, ws) {
    this._store = store;
    this._ws = ws;
    this._lastAlertKey = "";
    this._debounceTimers = new Map();

    // Status dots & alert
    this._dotPhone = document.getElementById("dotPhone");
    this._dotDs = document.getElementById("dotDs");
    this._dotLand = document.getElementById("dotLand");
    this._dotGpu = document.getElementById("dotGpu");
    this._dotDual = document.getElementById("dotDual");
    this._lblGpu = document.getElementById("lblGpu");
    this._lblDual = document.getElementById("lblDual");
    this._alertBox = document.getElementById("alertBox");
    this._alertTitle = document.getElementById("alertTitle");
    this._alertMsg = document.getElementById("alertMsg");
    this._dsTelemetry = document.getElementById("dsTelemetry");
    this._estopLatchNote = document.getElementById("estopLatchNote");

    // Stepper & main actions
    this._pills = [1, 2, 3, 4].map((n) => document.getElementById(`stepPill${n}`));
    this._stepText = document.getElementById("stepText");
    this._btnRecalib = document.getElementById("btnRecalib");
    this._btnTrack = document.getElementById("btnTrack");
    this._btnBookmark = document.getElementById("btnBookmark");
    this._btnEstop = document.getElementById("btnEstop");

    // Mode, orbit, profile, sliders
    this._modeBtns = Array.from(document.querySelectorAll("[data-mode]"));
    this._orbitBox = document.getElementById("orbitBox");
    this._btnOrbitLeft = document.getElementById("btnOrbitLeft");
    this._btnOrbitRight = document.getElementById("btnOrbitRight");
    this._rngOrbitSpeed = document.getElementById("rngOrbitSpeed");
    this._lblOrbitSpeed = document.getElementById("lblOrbitSpeed");
    this._profileBtns = Array.from(document.querySelectorAll("[data-profile]"));
    this._profileDesc = document.getElementById("profileDesc");
    this._rngDist = document.getElementById("rngDist");
    this._lblDist = document.getElementById("lblDist");
    this._rngSpeed = document.getElementById("rngSpeed");
    this._lblSpeed = document.getElementById("lblSpeed");
    this._speedClampNote = document.getElementById("speedClampNote");

    // Calibration
    this._btnCalLeft = document.getElementById("btnCalLeft");
    this._btnCalRight = document.getElementById("btnCalRight");
    this._leftCalHint = document.getElementById("leftCalHint");
    this._numRadLeft = document.getElementById("numRadLeft");
    this._numRadRight = document.getElementById("numRadRight");
    this._btnLeftMinus = document.getElementById("btnLeftMinus");
    this._btnLeftPlus = document.getElementById("btnLeftPlus");
    this._btnRightMinus = document.getElementById("btnRightMinus");
    this._btnRightPlus = document.getElementById("btnRightPlus");
    this._leftRingWarn = document.getElementById("leftRingWarn");
    this._rightRingWarn = document.getElementById("rightRingWarn");
    this._radClampNote = document.getElementById("radClampNote");

    this._wire();
  }

  _debounced(key, delayMs, fn) {
    clearTimeout(this._debounceTimers.get(key));
    this._debounceTimers.set(key, setTimeout(fn, delayMs));
  }

  _wire() {
    this._btnRecalib.addEventListener("click", () => {
      this._btnRecalib.blur();
      this._ws.sendCommand("recalibrate", {});
    });
    this._btnTrack.addEventListener("click", () => {
      this._btnTrack.blur();
      this._ws.sendCommand("toggle_tracking", {});
    });
    this._btnBookmark.addEventListener("click", () => {
      this._btnBookmark.blur();
      this._ws.sendCommand("blackbox_bookmark", {});
    });
    this._btnEstop.addEventListener("click", () => {
      this._btnEstop.blur();
      this._ws.sendCommand("emergency_stop", {});
    });

    for (const btn of this._modeBtns) {
      btn.addEventListener("click", () => {
        btn.blur();
        this._ws.sendCommand("set_flight_mode", { mode: btn.dataset.mode });
      });
    }
    for (const btn of this._profileBtns) {
      btn.addEventListener("click", () => {
        btn.blur();
        this._ws.sendCommand("set_flight_profile", { profile: btn.dataset.profile });
      });
    }

    this._btnOrbitLeft.addEventListener("click", () => {
      this._btnOrbitLeft.blur();
      const sp = parseFloat(this._rngOrbitSpeed.value) || 0.25;
      this._ws.sendCommand("set_orbit_params", { direction: -1, speed_pct: sp });
    });
    this._btnOrbitRight.addEventListener("click", () => {
      this._btnOrbitRight.blur();
      const sp = parseFloat(this._rngOrbitSpeed.value) || 0.25;
      this._ws.sendCommand("set_orbit_params", { direction: 1, speed_pct: sp });
    });
    const sendOrbitSpeed = () => {
      const s = this._store.state;
      const dir = s && s.orbit ? s.orbit.direction : 1;
      const sp = parseFloat(this._rngOrbitSpeed.value) || 0.25;
      setTextIfChanged(this._lblOrbitSpeed, `%${Math.round(sp * 100)}`);
      this._ws.sendCommand("set_orbit_params", { direction: dir, speed_pct: sp });
    };
    this._rngOrbitSpeed.addEventListener("input", () => this._debounced("orbit", 80, sendOrbitSpeed));
    this._rngOrbitSpeed.addEventListener("change", () => {
      this._rngOrbitSpeed.blur();
      sendOrbitSpeed();
    });

    const sendDist = () => {
      const v = parseInt(this._rngDist.value, 10) || 0;
      setTextIfChanged(this._lblDist, formatDistanceLabel(v));
      this._ws.sendCommand("set_follow_distance", { offset: v });
    };
    this._rngDist.addEventListener("input", () => this._debounced("dist", 80, sendDist));
    this._rngDist.addEventListener("change", () => {
      this._rngDist.blur();
      sendDist();
    });

    const sendSpeed = () => {
      const pct = parseInt(this._rngSpeed.value, 10) || 50;
      setTextIfChanged(this._lblSpeed, `%${pct}`);
      this._ws.sendCommand("set_max_speed", { pct }, (ack) => {
        if (ack && ack.d && ack.d.clamped) {
          this._rngSpeed.value = String(ack.d.pct);
          setTextIfChanged(this._lblSpeed, `%${ack.d.pct}`);
          this._speedClampNote.hidden = false;
          setTimeout(() => { this._speedClampNote.hidden = true; }, 2500);
        }
      });
    };
    this._rngSpeed.addEventListener("input", () => this._debounced("speed", 80, sendSpeed));
    this._rngSpeed.addEventListener("change", () => {
      this._rngSpeed.blur();
      sendSpeed();
    });

    this._btnCalLeft.addEventListener("click", () => {
      this._btnCalLeft.blur();
      const cur = this._store.state && this._store.state.calibrating_side;
      this._ws.sendCommand("calibrate_side", { side: cur === "LEFT" ? "" : "LEFT" });
    });
    this._btnCalRight.addEventListener("click", () => {
      this._btnCalRight.blur();
      const cur = this._store.state && this._store.state.calibrating_side;
      this._ws.sendCommand("calibrate_side", { side: cur === "RIGHT" ? "" : "RIGHT" });
    });

    const sendRadius = (side, val) => {
      this._ws.sendCommand("set_joystick_radius", { side, radius_px: val }, (ack) => {
        if (ack && ack.d && ack.d.clamped) {
          setTextIfChanged(this._radClampNote, `Yarıçap sınıra (${ack.d.radius_px} px) sıkıştırıldı.`);
          this._radClampNote.hidden = false;
          setTimeout(() => { this._radClampNote.hidden = true; }, 2500);
        }
      });
    };
    this._numRadLeft.addEventListener("change", () => {
      this._numRadLeft.blur();
      sendRadius("LEFT", parseInt(this._numRadLeft.value, 10) || 85);
    });
    this._numRadRight.addEventListener("change", () => {
      this._numRadRight.blur();
      sendRadius("RIGHT", parseInt(this._numRadRight.value, 10) || 85);
    });
    this._btnLeftMinus.addEventListener("click", () => {
      this._btnLeftMinus.blur();
      const cur = (this._store.state && this._store.state.joystick.left.radius_px) || 85;
      sendRadius("LEFT", cur - 4);
    });
    this._btnLeftPlus.addEventListener("click", () => {
      this._btnLeftPlus.blur();
      const cur = (this._store.state && this._store.state.joystick.left.radius_px) || 85;
      sendRadius("LEFT", cur + 4);
    });
    this._btnRightMinus.addEventListener("click", () => {
      this._btnRightMinus.blur();
      const cur = (this._store.state && this._store.state.joystick.right.radius_px) || 85;
      sendRadius("RIGHT", cur - 4);
    });
    this._btnRightPlus.addEventListener("click", () => {
      this._btnRightPlus.blur();
      const cur = (this._store.state && this._store.state.joystick.right.radius_px) || 85;
      sendRadius("RIGHT", cur + 4);
    });
  }

  render(store) {
    const s = store.state;
    if (!s) return;

    // Status dots
    setClassIfChanged(this._dotPhone, `dot ${s.status.phone_ok || s.demo_mode ? "dot-ok" : "dot-err"}`);
    setClassIfChanged(this._dotDs, `dot ${s.status.ds_ok ? "dot-ok" : "dot-muted"}`);
    setClassIfChanged(this._dotLand, `dot ${s.status.landscape_ok ? "dot-ok" : "dot-warn"}`);
    setClassIfChanged(this._dotGpu, `dot ${s.models_ready ? "dot-ok" : "dot-warn"}`);
    setTextIfChanged(this._lblGpu, s.status.compute_device || "CPU");
    const dualAllowed = s.demo_mode || s.status.dual_touch;
    setClassIfChanged(this._dotDual, `dot ${dualAllowed ? "dot-ok" : "dot-muted"}`);
    setTextIfChanged(this._lblDual, dualAllowed ? "Çift Joy." : "Tek Joy.");

    // Single-line alert (only update/animate if changed)
    const activeAlert = store.toast && (Date.now() - store.toast.ts) < 3500 ? store.toast : s.alert;
    const alertKey = `${activeAlert.severity}|${activeAlert.title}|${activeAlert.instruction}`;
    if (alertKey !== this._lastAlertKey) {
      this._lastAlertKey = alertKey;
      setClassIfChanged(this._alertBox, `alert-box alert-${activeAlert.severity || "info"}`);
      setTextIfChanged(this._alertTitle, activeAlert.title || "");
      setTextIfChanged(this._alertMsg, activeAlert.instruction || "");
    }

    // DualSense telemetry
    const ds = s.dualsense;
    setTextIfChanged(
      this._dsTelemetry,
      `DS4/DS5: L(${formatSigned(ds.lx)}, ${formatSigned(ds.ly)}) R(${formatSigned(ds.rx)}, ${formatSigned(ds.ry)})`
    );

    // Stepper
    this._pills.forEach((pill, idx) => {
      const n = idx + 1;
      let cls = "step-pill";
      if (n < s.step) cls += " step-done";
      else if (n === s.step) cls += " step-active";
      setClassIfChanged(pill, cls);
    });
    setTextIfChanged(this._stepText, s.step_text);

    setDisabledIfChanged(this._btnRecalib, s.step < 2);
    const canTrack = s.step === 4 && s.flight_mode !== "MANUAL" && s.models_ready;
    setDisabledIfChanged(this._btnTrack, !canTrack && !s.tracking_active);
    setTextIfChanged(this._btnTrack, s.tracking_active ? "Takibi Durdur" : "Takibi Başlat");
    setClassIfChanged(this._btnTrack, s.tracking_active ? "btn btn-tracking" : "btn btn-primary");

    setDisabledIfChanged(this._btnBookmark, !s.blackbox.active);

    // Estop label + latch
    const escKey = (s.keys && s.keys.emergency_stop) || "Escape";
    setTextIfChanged(this._btnEstop, `Acil Durdur / Hover (${escKey})`);
    this._estopLatchNote.hidden = !s.estop_latched;

    // Modes & Circle orbit
    for (const btn of this._modeBtns) {
      const active = btn.dataset.mode === s.flight_mode;
      setClassIfChanged(btn, active ? "seg-btn seg-active" : "seg-btn");
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
    this._orbitBox.hidden = s.flight_mode !== "CIRCLE";
    const dirLeft = s.orbit.direction === -1;
    setClassIfChanged(this._btnOrbitLeft, dirLeft ? "seg-btn seg-active" : "seg-btn");
    this._btnOrbitLeft.setAttribute("aria-pressed", dirLeft ? "true" : "false");
    setClassIfChanged(this._btnOrbitRight, !dirLeft ? "seg-btn seg-active" : "seg-btn");
    this._btnOrbitRight.setAttribute("aria-pressed", !dirLeft ? "true" : "false");
    if (document.activeElement !== this._rngOrbitSpeed) {
      this._rngOrbitSpeed.value = String(s.orbit.speed_pct);
      setTextIfChanged(this._lblOrbitSpeed, `%${Math.round(s.orbit.speed_pct * 100)}`);
    }

    // Profile & sliders
    for (const btn of this._profileBtns) {
      const active = btn.dataset.profile === s.flight_profile;
      setClassIfChanged(btn, active ? "seg-btn seg-active" : "seg-btn");
    }
    setTextIfChanged(this._profileDesc, s.flight_profile_desc);
    if (document.activeElement !== this._rngDist) {
      this._rngDist.value = String(s.follow_distance);
      setTextIfChanged(this._lblDist, formatDistanceLabel(s.follow_distance));
    }
    if (document.activeElement !== this._rngSpeed) {
      this._rngSpeed.value = String(s.max_speed);
      setTextIfChanged(this._lblSpeed, `%${s.max_speed}`);
    }

    // Joystick calibration
    const leftEnabled = Boolean(s.joystick.left.enabled);
    setDisabledIfChanged(this._btnCalLeft, !leftEnabled);
    setDisabledIfChanged(this._numRadLeft, !leftEnabled);
    setDisabledIfChanged(this._btnLeftMinus, !leftEnabled);
    setDisabledIfChanged(this._btnLeftPlus, !leftEnabled);
    this._leftCalHint.hidden = leftEnabled;

    setClassIfChanged(
      this._btnCalLeft,
      s.calibrating_side === "LEFT" ? "btn btn-accent" : "btn"
    );
    setClassIfChanged(
      this._btnCalRight,
      s.calibrating_side === "RIGHT" ? "btn btn-accent" : "btn"
    );

    if (document.activeElement !== this._numRadLeft) {
      this._numRadLeft.value = String(s.joystick.left.radius_px);
    }
    if (document.activeElement !== this._numRadRight) {
      this._numRadRight.value = String(s.joystick.right.radius_px);
    }

    this._leftRingWarn.hidden = !(
      leftEnabled &&
      isRingOutOfBounds(s.joystick.left.center, s.joystick.left.radius_px, s.frame_w, s.frame_h)
    );
    this._rightRingWarn.hidden = !isRingOutOfBounds(
      s.joystick.right.center,
      s.joystick.right.radius_px,
      s.frame_w,
      s.frame_h
    );
  }
}
