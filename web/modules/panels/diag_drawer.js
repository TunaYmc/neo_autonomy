/** Hidden-by-default diagnostics drawer polling /api/diag. */

import { setTextIfChanged } from "../util/dom.js";

export class DiagDrawer {
  constructor(store) {
    this._store = store;
    this._drawer = document.getElementById("diagDrawer");
    this._pre = document.getElementById("diagJson");
    this._btnClose = document.getElementById("btnDiagClose");
    this._timer = null;

    this._btnClose.addEventListener("click", () => this.toggle(false));
  }

  toggle(forceOpen = null) {
    const next = forceOpen === null ? this._drawer.hidden : Boolean(forceOpen);
    this._drawer.hidden = !next;
    this._store.setDiagOpen(next);
    clearInterval(this._timer);
    if (next) {
      this._poll();
      this._timer = setInterval(() => this._poll(), 1000);
    }
  }

  async _poll() {
    try {
      const res = await fetch("/api/diag");
      if (!res.ok) return;
      const d = await res.json();
      setTextIfChanged(this._pre, JSON.stringify(d, null, 2));
    } catch (_e) {}
  }
}
