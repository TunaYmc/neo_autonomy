/** Central client-side reactive store for state snapshots, link status, and drafts. */

export class Store {
  constructor() {
    this.state = null;
    this.connStatus = "reconnecting"; // connected | reconnecting | disconnected
    this.rttMs = 0;
    this.versionMismatch = false;
    this.roiDraft = null; // { x1, y1, x2, y2 } in canvas CSS px
    this.toast = null; // { severity, title, instruction, ts }
    this.settingsOpen = false;
    this.diagOpen = false;
    this._subs = new Set();
  }

  subscribe(fn) {
    this._subs.add(fn);
    return () => this._subs.delete(fn);
  }

  _notify() {
    for (const fn of this._subs) {
      fn(this);
    }
  }

  setStateSnapshot(snap) {
    this.state = snap;
    this._notify();
  }

  setConnStatus(status, rttMs) {
    this.connStatus = status;
    if (rttMs > 0) this.rttMs = rttMs;
    this._notify();
  }

  setVersionMismatch() {
    this.versionMismatch = true;
    this._notify();
  }

  setRoiDraft(draft) {
    this.roiDraft = draft;
  }

  setToast(severity, title, instruction) {
    this.toast = { severity, title, instruction, ts: Date.now() };
    this._notify();
  }

  setSettingsOpen(open) {
    this.settingsOpen = Boolean(open);
    this._notify();
  }

  setDiagOpen(open) {
    this.diagOpen = Boolean(open);
    this._notify();
  }
}
