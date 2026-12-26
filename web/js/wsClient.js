// ============================================================================
// DJI Neo Autonomy — WebSocket 30 Hz Client (neo_autonomy server/app.py sync)
// ============================================================================

const EXPECTED_SCHEMA_VERSION = 1;

export class GcsWsClient {
  constructor(handlers) {
    this.handlers = handlers;
    this.ws = null;
    this.url = "/ws";
    this.manualDisconnect = false;
    this.reconnectTimer = null;
    this.pingTimer = null;
    this.cmdSeq = (Date.now() % 100000000) * 1000 + Math.floor(Math.random() * 900) + 1;
    this.pingSeq = 1;
    this.pingSentAt = new Map();
    this.lastRttMs = null;
    this.pendingAcks = new Map();
    this.retryMs = 250;
  }

  _resolveWsUrl(rawUrl) {
    const u = (rawUrl || "/ws").trim();
    if (u.startsWith("ws://") || u.startsWith("wss://")) return u;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const path = u.startsWith("/") ? u : `/${u}`;
    return `${proto}//${location.host}${path}`;
  }

  connect(url = "/ws") {
    this.disconnect(false);
    this.url = url;
    this.manualDisconnect = false;
    this.handlers.onStatusChange("connecting");

    const finalUrl = this._resolveWsUrl(url);
    try {
      const ws = new WebSocket(finalUrl);
      this.ws = ws;

      ws.onopen = () => {
        if (this.ws !== ws) return;
        this.retryMs = 250;
        this.handlers.onStatusChange("connected");
        clearInterval(this.pingTimer);
        this.pingTimer = window.setInterval(() => this._sendPing(), 500);
        this._sendPing();
      };

      ws.onmessage = (event) => {
        if (this.ws !== ws) return;
        let msg;
        try {
          msg = JSON.parse(event.data);
        } catch {
          return;
        }
        if (msg.type === "server_shutdown" || msg.t === "server_shutdown") {
          this.manualDisconnect = true;
          clearInterval(this.pingTimer);
          clearTimeout(this.reconnectTimer);
          this.handlers.onRemoteShutdown(msg.reason || "Sunucu kapatıldı");
          try { ws.close(1000, "server_shutdown"); } catch {}
          return;
        }
        if (msg.schema_version && msg.schema_version !== EXPECTED_SCHEMA_VERSION) {
          if (this.handlers.onVersionMismatch) {
            this.handlers.onVersionMismatch(msg.schema_version);
          }
          return;
        }
        if (msg.t === "pong") {
          const sent = this.pingSentAt.get(msg.n);
          if (sent !== undefined) {
            this.pingSentAt.delete(msg.n);
            this.lastRttMs = Math.max(0, performance.now() - sent);
            if (this.handlers.onRtt) {
              this.handlers.onRtt(this.lastRttMs);
            }
          }
          return;
        }
        if (msg.t === "state") {
          this.handlers.onTelemetry(msg.d);
        } else if (msg.t === "event") {
          if (this.handlers.onEvent) {
            this.handlers.onEvent(msg.kind, msg.d);
          }
        } else if (msg.t === "ack") {
          const cb = this.pendingAcks.get(msg.id);
          if (cb) {
            this.pendingAcks.delete(msg.id);
            cb(msg);
          }
          if (this.handlers.onAck) {
            this.handlers.onAck(msg);
          }
        }
      };

      ws.onerror = () => {};

      ws.onclose = () => {
        if (this.ws !== ws) return;
        clearInterval(this.pingTimer);
        this.pingSentAt.clear();
        this.lastRttMs = null;
        for (const cb of this.pendingAcks.values()) {
          cb({ ok: false, reason: "disconnected", d: {} });
        }
        this.pendingAcks.clear();
        this.ws = null;
        if (this.manualDisconnect) {
          this.handlers.onStatusChange("disconnected");
          return;
        }
        this.handlers.onUnexpectedDrop();
        this.handlers.onStatusChange("reconnecting");
        this.reconnectTimer = window.setTimeout(() => {
          if (!this.manualDisconnect) {
            this.retryMs = Math.min(3000, this.retryMs * 2);
            this.connect(this.url);
          }
        }, this.retryMs);
      };
    } catch {
      this.handlers.onStatusChange("reconnecting");
      this.reconnectTimer = window.setTimeout(() => {
        if (!this.manualDisconnect) {
          this.retryMs = Math.min(3000, this.retryMs * 2);
          this.connect(this.url);
        }
      }, this.retryMs);
    }
  }

  _sendPing() {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      const now = performance.now();
      // Half-open TCP watchdog: if oldest unacked ping is > 3000 ms old, close to trigger reconnect
      if (this.pingSentAt.size > 0) {
        const oldestTs = this.pingSentAt.values().next().value;
        if (Number.isFinite(oldestTs) && now - oldestTs > 3000) {
          try {
            this.ws.close();
          } catch {}
          return;
        }
      }
      const n = this.pingSeq++;
      this.pingSentAt.set(n, now);
      if (this.pingSentAt.size > 32) {
        const oldest = this.pingSentAt.keys().next().value;
        this.pingSentAt.delete(oldest);
      }
      const ping = { t: "ping", n };
      if (Number.isFinite(this.lastRttMs)) ping.rtt_ms = this.lastRttMs;
      try {
        this.ws.send(JSON.stringify(ping));
      } catch {}
    }
  }

  sendCommand(name, args = {}, cb = null) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      const id = this.cmdSeq++;
      let timeout = null;
      if (typeof cb === "function") {
        timeout = window.setTimeout(() => {
          if (this.pendingAcks.delete(id)) cb({ ok: false, reason: "timeout", d: {} });
        }, 2000);
        this.pendingAcks.set(id, (ack) => { clearTimeout(timeout); cb(ack); });
      }
      try {
        this.ws.send(JSON.stringify({ t: "cmd", id, name, args }));
        return true;
      } catch {
        if (timeout !== null) clearTimeout(timeout);
        this.pendingAcks.delete(id);
        if (typeof cb === "function") cb({ ok: false, reason: "send_failed", d: {} });
        return false;
      }
    }
    if (typeof cb === "function") cb({ ok: false, reason: "offline", d: {} });
    return false;
  }

  disconnect(isManual = true) {
    this.manualDisconnect = isManual;
    clearInterval(this.pingTimer);
    clearTimeout(this.reconnectTimer);
    this.reconnectTimer = null;
    this.lastRttMs = null;
    this.pingSentAt.clear();
    if (this.ws) {
      const oldWs = this.ws;
      this.ws = null;
      try {
        oldWs.close(1000, isManual ? "client_close" : "reconnect");
      } catch {}
    }
    for (const cb of this.pendingAcks.values()) cb({ ok: false, reason: "disconnected", d: {} });
    this.pendingAcks.clear();
    if (isManual) {
      this.handlers.onStatusChange("disconnected");
    }
  }
}
