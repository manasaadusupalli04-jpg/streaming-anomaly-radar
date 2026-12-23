"""FastAPI real-time streaming pipeline, DuckDB writer, and 360° Polar Anomaly Radar UI."""
# ruff: noqa: E501

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from src.detector import AnomalyDetector
from src.storage import StreamStorage

COINBASE_WS_URL = "wss://ws-feed.exchange.coinbase.com"
PRODUCTS = ["BTC-USD", "ETH-USD", "SOL-USD"]

detector = AnomalyDetector(window_size=120, warmup=15)
storage: StreamStorage | None = None
clients: set[WebSocket] = set()
batch_buffer: list[dict] = []
latest_by_product: dict[str, dict] = {}
total_streamed = 0
total_anomalies = 0


async def broadcast_event(payload: dict) -> None:
    dead: list[WebSocket] = []
    text = json.dumps(payload)
    for ws in list(clients):
        try:
            await ws.send_text(text)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


async def process_trade(
    product_id: str, price: float, size: float, is_simulated: bool = False
) -> dict:
    global total_streamed, total_anomalies
    scored = detector.evaluate(product_id, price, size)
    now_dt = datetime.now(UTC).replace(tzinfo=None)
    scored["trade_ts_str"] = now_dt.strftime("%H:%M:%S")
    scored["trade_ts"] = now_dt
    scored["is_simulated"] = is_simulated

    total_streamed += 1
    if scored["is_anomaly"]:
        total_anomalies += 1

    latest_by_product[product_id] = {
        "product_id": product_id,
        "price": scored["price"],
        "usd_value": scored["usd_value"],
        "size_zscore": scored["size_zscore"],
        "trade_rate_10s": scored["trade_rate_10s"],
        "anomaly_score": scored["anomaly_score"],
        "is_anomaly": scored["is_anomaly"],
        "reason": scored["reason"],
    }

    batch_buffer.append(scored)
    if (len(batch_buffer) >= 15 or scored["is_anomaly"]) and storage is not None:
        storage.insert_batch(batch_buffer.copy())
        batch_buffer.clear()

    ws_payload = {k: v for k, v in scored.items() if k != "trade_ts"}
    ws_payload["event_id"] = total_streamed
    ws_payload["total_streamed"] = total_streamed
    ws_payload["total_anomalies"] = total_anomalies
    await broadcast_event(ws_payload)
    return ws_payload


async def coinbase_stream_worker() -> None:
    """Continuously ingests live trades with automatic reconnect."""
    while True:
        try:
            async with websockets.connect(COINBASE_WS_URL, ping_interval=20) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "subscribe",
                            "product_ids": PRODUCTS,
                            "channels": ["matches"],
                        }
                    )
                )
                async for raw_msg in ws:
                    msg = json.loads(raw_msg)
                    if msg.get("type") not in ("match", "last_match"):
                        continue
                    await process_trade(
                        msg["product_id"],
                        float(msg["price"]),
                        float(msg["size"]),
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[stream] Reconnecting after error: {exc}")
            await asyncio.sleep(3)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global storage, total_streamed, total_anomalies
    storage = StreamStorage()
    summary = storage.get_summary()
    total_streamed = summary["total_trades"]
    total_anomalies = summary["total_alerts"]
    task = asyncio.create_task(coinbase_stream_worker())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        if batch_buffer and storage is not None:
            storage.insert_batch(batch_buffer.copy())
            batch_buffer.clear()
        if storage is not None:
            storage.close()


app = FastAPI(title="Streaming Anomaly Radar", lifespan=lifespan)


@app.get("/api/stats")
async def get_stats() -> dict:
    if storage is not None and batch_buffer:
        storage.insert_batch(batch_buffer.copy())
        batch_buffer.clear()
    alerts = storage.get_recent_alerts(limit=12) if storage is not None else []
    return {
        "total_streamed": total_streamed,
        "total_anomalies": total_anomalies,
        "latest_by_product": latest_by_product,
        "recent_alerts": alerts,
    }


@app.post("/api/inject-spike")
async def inject_spike(product_id: str = "BTC-USD") -> dict:
    """Injects a synthetic whale trade to test live ML anomaly detection."""
    base_price = latest_by_product.get(product_id, {}).get("price", 50000.0)
    spike_price = round(base_price * 1.025, 2)
    spike_size = round(500000.0 / max(spike_price, 1.0), 4)
    return await process_trade(product_id, spike_price, spike_size, is_simulated=True)


@app.websocket("/ws/radar")
async def radar_ws(ws: WebSocket) -> None:
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        clients.discard(ws)


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>360° Streaming Anomaly Radar // ML + DuckDB</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    :root {
      --bg-grad: radial-gradient(circle at 28% 42%, #241018 0%, #12090c 45%, #070507 100%);
      --panel: rgba(20, 13, 16, 0.88);
      --border: rgba(245, 158, 11, 0.25);
      --text: #f5f5f4;
      --muted: #a8a29e;
      --cyan: #f59e0b;
      --green: #4ade80;
      --red: #fb7185;
      --amber: #fb923c;
      --card-sub: rgba(28, 18, 22, 0.85);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: "Inter", "Segoe UI", system-ui, sans-serif;
      background: var(--bg-grad);
      color: var(--text);
      min-height: 100vh;
      padding: 16px;
      transition: background 0.35s ease;
    }
    .shell { max-width: 1400px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }

    /* Top Command Bar */
    .hud {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
      background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 12px 18px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.45);
    }
    .brand { display: flex; flex-direction: column; gap: 2px; }
    .brand-title {
      font-size: 15px; font-weight: 800; letter-spacing: 0.1em; color: var(--cyan);
      display: flex; align-items: center; gap: 9px;
    }
    .dot {
      width: 9px; height: 9px; border-radius: 50%; background: var(--green);
      box-shadow: 0 0 12px var(--green); animation: pulse 1.3s infinite;
    }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
    .brand-sub { font-size: 11px; color: var(--muted); letter-spacing: 0.05em; }

    .hud-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .kpi {
      background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(148,163,184,0.16);
      border-radius: 10px; padding: 7px 14px;
    }
    .kpi-lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
    .kpi-val { font-size: 17px; font-weight: 800; color: #fff; }
    .spike-btn {
      border: none; border-radius: 10px; padding: 10px 16px; font-size: 12px; font-weight: 800;
      cursor: pointer; color: #fff; letter-spacing: 0.03em;
      background: linear-gradient(135deg, #e11d48, #f59e0b);
      box-shadow: 0 0 20px rgba(244, 63, 94, 0.4);
      transition: transform 0.12s ease, opacity 0.15s ease;
    }
    .spike-btn:hover { transform: translateY(-1px); opacity: 0.94; }
    .spike-btn:active { transform: scale(0.97); }

    /* Toast Banner */
    .toast {
      display: none;
      align-items: center;
      justify-content: space-between;
      padding: 10px 16px;
      border-radius: 12px;
      background: linear-gradient(90deg, rgba(225, 29, 72, 0.25), rgba(245, 158, 11, 0.18));
      border: 1px solid rgba(251, 113, 133, 0.7);
      font-size: 13px;
      font-weight: 700;
      color: #ffe4e6;
      box-shadow: 0 0 25px rgba(244, 63, 94, 0.25);
    }
    .toast.show { display: flex; }

    /* Main 2-Column Radar Workspace */
    .workspace { display: grid; grid-template-columns: 490px 1fr; gap: 14px; align-items: start; }
    @media (max-width: 1100px) { .workspace { grid-template-columns: 1fr; } }

    .panel {
      background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px;
      display: flex; flex-direction: column; gap: 12px;
    }
    .panel-head {
      display: flex; justify-content: space-between; align-items: center;
      font-size: 11px; font-weight: 800; letter-spacing: 0.09em; text-transform: uppercase; color: var(--cyan);
    }

    /* Polar Radar Container */
    .radar-wrap { position: relative; display: flex; justify-content: center; align-items: center; }
    #polar-radar { width: 100%; max-width: 450px; height: auto; aspect-ratio: 1 / 1; cursor: crosshair; }
    .radar-legend {
      display: flex; justify-content: space-between; font-size: 11px; color: var(--muted);
      border-top: 1px solid rgba(148,163,184,0.12); padding-top: 10px;
    }
    .lg-item { display: flex; align-items: center; gap: 6px; }
    .lg-dot { width: 8px; height: 8px; border-radius: 50%; }

    /* Blip Inspector Card */
    .blip-box {
      background: rgba(15, 23, 42, 0.78); border: 1px solid rgba(56, 189, 248, 0.22);
      border-radius: 10px; padding: 11px 14px; font-size: 12px; line-height: 1.5;
    }

    /* Feature Matrix Table */
    .matrix { width: 100%; border-collapse: collapse; font-size: 12px; }
    .matrix th {
      text-align: left; font-size: 10px; text-transform: uppercase; letter-spacing: 0.07em;
      color: var(--muted); padding: 6px 8px; border-bottom: 1px solid rgba(148,163,184,0.16);
    }
    .matrix td { padding: 9px 8px; border-bottom: 1px solid rgba(148,163,184,0.08); }
    .coin-tag { font-weight: 800; color: var(--cyan); }

    /* Chart & Feeds */
    #pulse-chart {
      width: 100%; height: 155px; background: rgba(8, 8, 12, 0.72);
      border-radius: 10px; border: 1px solid rgba(148,163,184,0.14);
    }
    .tabs { display: flex; gap: 6px; }
    .tab {
      border: 1px solid rgba(148,163,184,0.25); background: transparent; color: var(--muted);
      font-size: 11px; font-weight: 700; padding: 4px 10px; border-radius: 8px; cursor: pointer;
    }
    .tab.active { background: var(--cyan); color: #09090b; border-color: var(--cyan); }

    .feed-split { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    @media (max-width: 850px) { .feed-split { grid-template-columns: 1fr; } }

    .scroll-list { display: flex; flex-direction: column; gap: 6px; max-height: 235px; overflow-y: auto; }
    .trade-row {
      display: grid; grid-template-columns: 58px 68px 82px 74px 1fr; gap: 6px; align-items: center;
      font-size: 11px; padding: 7px 9px; border-radius: 8px;
      background: rgba(12, 12, 18, 0.65); border: 1px solid rgba(148,163,184,0.12);
    }
    .trade-row.anom { background: rgba(244, 63, 94, 0.16); border-color: rgba(244, 63, 94, 0.6); }
    .badge {
      font-size: 10px; font-weight: 800; padding: 2px 7px; border-radius: 999px; text-align: center;
      background: rgba(52, 211, 153, 0.15); color: var(--green);
    }
    .badge.anom { background: rgba(244, 63, 94, 0.25); color: var(--red); }
    .alert-item {
      padding: 8px 10px; border-radius: 9px; font-size: 11px; line-height: 1.45;
      background: rgba(244, 63, 94, 0.12); border: 1px solid rgba(244, 63, 94, 0.45);
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="hud">
      <div class="brand">
        <div class="brand-title"><span class="dot"></span> 360° STREAMING ANOMALY RADAR // ML + DUCKDB</div>
        <div class="brand-sub">COINBASE WEBSOCKET &bull; ROLLING WINDOW FEATURES &bull; NUMPY ISOLATION FOREST &bull; DUCKDB</div>
      </div>
      <div class="hud-right">
        <div class="tabs" id="theme-tabs">
          <button class="tab active" onclick="setTheme('ember', this)">Ember</button>
          <button class="tab" onclick="setTheme('matrix', this)">Matrix</button>
          <button class="tab" onclick="setTheme('amethyst', this)">Amethyst</button>
        </div>
        <div class="kpi"><div class="kpi-lbl">Streamed</div><div class="kpi-val" id="total-streamed">0</div></div>
        <div class="kpi"><div class="kpi-lbl">Anomalies</div><div class="kpi-val" id="total-anomalies" style="color:#fb7185;">0</div></div>
        <button class="spike-btn" id="spike-btn" onclick="injectSpike()">Inject Test Whale Spike</button>
      </div>
    </div>

    <div class="toast" id="toast">
      <span id="toast-msg">WHALE SPIKE DETECTED</span>
      <span style="font-size:11px;opacity:0.85;">Persisted to DuckDB &bull; Plotted on Radar Bullseye</span>
    </div>

    <div class="workspace">
      <!-- LEFT: REAL 360° POLAR THREAT RADAR -->
      <div class="panel">
        <div class="panel-head">
          <span>Live Polar Threat Radar</span>
          <span style="color:#94a3b8;font-weight:600;">Click any blip to inspect</span>
        </div>
        <div class="radar-wrap">
          <canvas id="polar-radar" width="460" height="460"></canvas>
        </div>
        <div class="radar-legend">
          <span class="lg-item"><span class="lg-dot" id="lg-normal" style="background:#f59e0b;"></span> Outer: Normal</span>
          <span class="lg-item"><span class="lg-dot" style="background:#fbbf24;"></span> Mid: Elevated</span>
          <span class="lg-item"><span class="lg-dot" style="background:#fb7185;"></span> Core: ML Anomaly</span>
        </div>
        <div class="blip-box" id="blip-box">
          <b style="color:var(--cyan);">Radar Inspector:</b> Hover or click any blip on the radar (or click <b>Inject Test Whale Spike</b>) to inspect its live ML feature vector.
        </div>
      </div>

      <!-- RIGHT: FEATURE MATRIX + PULSE CHART + LIVE FEEDS -->
      <div style="display:flex;flex-direction:column;gap:14px;">
        <div class="panel">
          <div class="panel-head">
            <span>Real-Time Streaming Feature Matrix (Per Coin)</span>
            <span style="color:#34d399;">LIVE STREAM</span>
          </div>
          <table class="matrix">
            <thead>
              <tr>
                <th>Pair</th>
                <th>Live Price</th>
                <th>Last Size</th>
                <th>Size Z-Score</th>
                <th>10s Velocity</th>
                <th>ML Score</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody id="matrix-body"></tbody>
          </table>
        </div>

        <div class="panel">
          <div class="panel-head">
            <span>Price &amp; Anomaly Pulse (<span id="chart-coin">BTC-USD</span>)</span>
            <div class="tabs" id="coin-tabs">
              <button class="tab active" onclick="selectCoin('BTC-USD', this)">BTC-USD</button>
              <button class="tab" onclick="selectCoin('ETH-USD', this)">ETH-USD</button>
              <button class="tab" onclick="selectCoin('SOL-USD', this)">SOL-USD</button>
            </div>
          </div>
          <canvas id="pulse-chart" width="760" height="155"></canvas>
        </div>

        <div class="feed-split">
          <div class="panel">
            <div class="panel-head"><span>Live Scored Trade Stream</span></div>
            <div class="scroll-list" id="trade-feed"></div>
          </div>
          <div class="panel">
            <div class="panel-head"><span>Anomaly Alerts (DuckDB)</span></div>
            <div class="scroll-list" id="alert-feed"></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const THEMES = {
      ember: {
        bg: "radial-gradient(circle at 28% 42%, #241018 0%, #12090c 45%, #070507 100%)",
        panel: "rgba(20, 13, 16, 0.88)",
        border: "rgba(245, 158, 11, 0.25)",
        accent: "#f59e0b",
        accentRgb: "245, 158, 11",
      },
      matrix: {
        bg: "radial-gradient(circle at 28% 42%, #072219 0%, #05110d 50%, #020604 100%)",
        panel: "rgba(7, 19, 14, 0.9)",
        border: "rgba(52, 211, 153, 0.26)",
        accent: "#34d399",
        accentRgb: "52, 211, 153",
      },
      amethyst: {
        bg: "radial-gradient(circle at 28% 42%, #1e1035 0%, #0f081c 50%, #05030a 100%)",
        panel: "rgba(18, 10, 32, 0.9)",
        border: "rgba(192, 132, 252, 0.28)",
        accent: "#c084fc",
        accentRgb: "192, 132, 252",
      },
    };
    let activeTheme = THEMES.ember;

    function setTheme(name, btn) {
      activeTheme = THEMES[name] || THEMES.ember;
      const root = document.documentElement;
      root.style.setProperty("--bg-grad", activeTheme.bg);
      root.style.setProperty("--panel", activeTheme.panel);
      root.style.setProperty("--border", activeTheme.border);
      root.style.setProperty("--cyan", activeTheme.accent);
      document.getElementById("lg-normal").style.background = activeTheme.accent;
      document.querySelectorAll("#theme-tabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      drawPulseChart();
    }

    const PRODUCTS = ["BTC-USD", "ETH-USD", "SOL-USD"];
    const SECTORS = { "BTC-USD": -Math.PI / 2, "ETH-USD": Math.PI / 6, "SOL-USD": (5 * Math.PI) / 6 };
    let activeCoin = "BTC-USD";
    const chartPoints = { "BTC-USD": [], "ETH-USD": [], "SOL-USD": [] };
    const latestMap = {};
    const radarBlips = [];
    const shockwaves = [];
    const seenEventIds = new Set();
    let sweepAngle = 0;

    const fmtMoney = (n) => "$" + Number(n || 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

    function renderMatrix() {
      const tbody = document.getElementById("matrix-body");
      tbody.innerHTML = PRODUCTS.map((p) => {
        const d = latestMap[p];
        if (!d) {
          return `<tr><td class="coin-tag">${p}</td><td>--</td><td>--</td><td>--</td><td>--</td><td>--</td><td><span class="badge">WAIT</span></td></tr>`;
        }
        const badgeCls = d.is_anomaly ? "badge anom" : "badge";
        const statusTxt = d.is_anomaly ? "ANOMALY" : (d.reason === "Warming up" ? "WARMUP" : "NORMAL");
        return `
          <tr>
            <td class="coin-tag">${p}</td>
            <td><b>${fmtMoney(d.price)}</b></td>
            <td>${fmtMoney(d.usd_value)}</td>
            <td>${Number(d.size_zscore).toFixed(2)}</td>
            <td>${d.trade_rate_10s} / 10s</td>
            <td><b>${Number(d.anomaly_score).toFixed(2)}</b></td>
            <td><span class="${badgeCls}">${statusTxt}</span></td>
          </tr>
        `;
      }).join("");
    }

    function selectCoin(coin, btn) {
      activeCoin = coin;
      document.getElementById("chart-coin").textContent = coin;
      document.querySelectorAll("#coin-tabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      drawPulseChart();
    }

    function showToast(ev) {
      const toast = document.getElementById("toast");
      document.getElementById("toast-msg").textContent =
        `${ev.is_simulated ? "[SIMULATED WHALE] " : ""}${ev.product_id} ANOMALY: ${fmtMoney(ev.usd_value)} | ${ev.reason}`;
      toast.classList.add("show");
      clearTimeout(window._toastTimer);
      window._toastTimer = setTimeout(() => toast.classList.remove("show"), 4500);
    }

    function inspectBlip(ev) {
      document.getElementById("blip-box").innerHTML = `
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
          <b style="color:${ev.is_anomaly ? "#fb7185" : activeTheme.accent};">${ev.product_id} &bull; ${ev.reason}</b>
          <span style="color:#94a3b8;">${ev.trade_ts_str || ""}</span>
        </div>
        <div>
          Price: <b>${fmtMoney(ev.price)}</b> &bull; Value: <b>${fmtMoney(ev.usd_value)}</b> &bull;
          Z-Score: <b>${ev.size_zscore}</b> &bull; 10s Rate: <b>${ev.trade_rate_10s}</b> &bull;
          ML Score: <b>${ev.anomaly_score}</b>
        </div>
      `;
    }

    function addRadarBlip(ev) {
      const cx = 230, cy = 230, maxR = 185;
      const baseAngle = SECTORS[ev.product_id] ?? 0;
      const jitter = (Math.random() - 0.5) * (Math.PI / 2.4);
      const angle = baseAngle + jitter;

      // Higher anomaly score pulls blip closer to center bullseye!
      const score = Math.min(0.95, Math.max(0.1, Number(ev.anomaly_score || 0.35)));
      const normDist = ev.is_anomaly ? 0.12 + Math.random() * 0.18 : 1.0 - score * 0.72;
      const r = Math.max(18, Math.min(maxR - 8, normDist * maxR));

      const x = cx + Math.cos(angle) * r;
      const y = cy + Math.sin(angle) * r;
      radarBlips.push({ x, y, created: performance.now(), ev });
      if (radarBlips.length > 90) radarBlips.shift();

      if (ev.is_anomaly) {
        shockwaves.push({ x, y, start: performance.now() });
      }
    }

    function drawPolarRadar() {
      const canvas = document.getElementById("polar-radar");
      const ctx = canvas.getContext("2d");
      const w = canvas.width, h = canvas.height, cx = w / 2, cy = h / 2, maxR = 185;
      const now = performance.now();

      ctx.clearRect(0, 0, w, h);

      // Concentric rings
      [0.33, 0.66, 1.0].forEach((ratio, idx) => {
        ctx.beginPath();
        ctx.arc(cx, cy, maxR * ratio, 0, Math.PI * 2);
        ctx.strokeStyle = idx === 0 ? "rgba(251, 113, 133, 0.5)" : `rgba(${activeTheme.accentRgb}, 0.24)`;
        ctx.lineWidth = idx === 0 ? 1.5 : 1;
        ctx.stroke();
      });

      // Sector dividers & labels
      PRODUCTS.forEach((p) => {
        const a = SECTORS[p];
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(a + Math.PI / 3) * maxR, cy + Math.sin(a + Math.PI / 3) * maxR);
        ctx.strokeStyle = `rgba(${activeTheme.accentRgb}, 0.16)`;
        ctx.stroke();

        const lx = cx + Math.cos(a) * (maxR + 22);
        const ly = cy + Math.sin(a) * (maxR + 22);
        ctx.fillStyle = activeTheme.accent;
        ctx.font = "700 12px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(p, lx, ly);
      });

      // Rotating radar sweep cone
      sweepAngle = (sweepAngle + 0.03) % (Math.PI * 2);
      const grad = ctx.createRadialGradient(cx, cy, 8, cx, cy, maxR);
      grad.addColorStop(0, `rgba(${activeTheme.accentRgb}, 0.28)`);
      grad.addColorStop(1, `rgba(${activeTheme.accentRgb}, 0.02)`);
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, maxR, sweepAngle - 0.45, sweepAngle);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      // Blips
      for (let i = radarBlips.length - 1; i >= 0; i--) {
        const b = radarBlips[i];
        const age = now - b.created;
        const life = b.ev.is_anomaly ? 18000 : 7000;
        if (age > life) {
          radarBlips.splice(i, 1);
          continue;
        }
        const alpha = Math.max(0.15, 1 - age / life);
        const color = b.ev.is_anomaly
          ? `rgba(251, 113, 133, ${alpha})`
          : b.ev.anomaly_score >= 0.55
            ? `rgba(251, 191, 36, ${alpha})`
            : `rgba(${activeTheme.accentRgb}, ${alpha})`;
        ctx.beginPath();
        ctx.arc(b.x, b.y, b.ev.is_anomaly ? 6 : 3.5, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      }

      // Shockwaves on anomaly
      for (let i = shockwaves.length - 1; i >= 0; i--) {
        const s = shockwaves[i];
        const t = (now - s.start) / 1100;
        if (t >= 1) {
          shockwaves.splice(i, 1);
          continue;
        }
        ctx.beginPath();
        ctx.arc(s.x, s.y, 6 + t * 44, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(251, 113, 133, ${1 - t})`;
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }

      requestAnimationFrame(drawPolarRadar);
    }

    document.getElementById("polar-radar").addEventListener("click", (e) => {
      const rect = e.target.getBoundingClientRect();
      const scaleX = e.target.width / rect.width;
      const scaleY = e.target.height / rect.height;
      const mx = (e.clientX - rect.left) * scaleX;
      const my = (e.clientY - rect.top) * scaleY;
      let best = null, bestDist = 20;
      radarBlips.forEach((b) => {
        const d = Math.hypot(b.x - mx, b.y - my);
        if (d < bestDist) { bestDist = d; best = b; }
      });
      if (best) inspectBlip(best.ev);
    });

    function drawPulseChart() {
      const canvas = document.getElementById("pulse-chart");
      const ctx = canvas.getContext("2d");
      const pts = chartPoints[activeCoin] || [];
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (pts.length < 2) return;

      const prices = pts.map((p) => p.price);
      const minP = Math.min(...prices), maxP = Math.max(...prices);
      const span = Math.max(maxP - minP, 0.01);
      const pad = 18, w = canvas.width - pad * 2, h = canvas.height - pad * 2;

      ctx.strokeStyle = activeTheme.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = pad + (i / Math.max(pts.length - 1, 1)) * w;
        const y = pad + h - ((p.price - minP) / span) * h;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();

      pts.forEach((p, i) => {
        if (!p.is_anomaly) return;
        const x = pad + (i / Math.max(pts.length - 1, 1)) * w;
        const y = pad + h - ((p.price - minP) / span) * h;
        ctx.fillStyle = "#fb7185";
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    function addAlertCard(ev) {
      const alertFeed = document.getElementById("alert-feed");
      const div = document.createElement("div");
      div.className = "alert-item";
      div.innerHTML = `
        <div style="display:flex;justify-content:space-between;font-weight:800;">
          <span style="color:#fb7185;">${ev.product_id} &bull; ${ev.reason}</span>
          <span style="color:#94a3b8;">${ev.trade_ts_str || ev.trade_ts || ""}</span>
        </div>
        <div>Price <b>${fmtMoney(ev.price)}</b> &bull; Value <b>${fmtMoney(ev.usd_value)}</b> &bull; z=${ev.size_zscore} &bull; ML=${ev.anomaly_score}</div>
      `;
      alertFeed.prepend(div);
      while (alertFeed.children.length > 20) alertFeed.lastChild.remove();
    }

    function handleEvent(ev) {
      if (ev.event_id && seenEventIds.has(ev.event_id)) return;
      if (ev.event_id) seenEventIds.add(ev.event_id);

      document.getElementById("total-streamed").textContent = Number(ev.total_streamed).toLocaleString();
      document.getElementById("total-anomalies").textContent = Number(ev.total_anomalies).toLocaleString();

      latestMap[ev.product_id] = ev;
      renderMatrix();
      addRadarBlip(ev);

      chartPoints[ev.product_id].push({ price: ev.price, is_anomaly: ev.is_anomaly });
      if (chartPoints[ev.product_id].length > 80) chartPoints[ev.product_id].shift();
      if (ev.product_id === activeCoin) drawPulseChart();

      const feed = document.getElementById("trade-feed");
      const row = document.createElement("div");
      row.className = ev.is_anomaly ? "trade-row anom" : "trade-row";
      row.innerHTML = `
        <span style="color:#94a3b8;">${ev.trade_ts_str}</span>
        <b>${ev.product_id}</b>
        <span>${fmtMoney(ev.price)}</span>
        <span>${fmtMoney(ev.usd_value)}</span>
        <span class="badge ${ev.is_anomaly ? "anom" : ""}">${ev.is_anomaly ? "ANOMALY" : ev.reason}</span>
      `;
      feed.prepend(row);
      while (feed.children.length > 25) feed.lastChild.remove();

      if (ev.is_anomaly) {
        addAlertCard(ev);
        inspectBlip(ev);
        if (ev.is_simulated) showToast(ev);
      }
    }

    async function loadInitialStats() {
      const res = await fetch("/api/stats");
      const data = await res.json();
      document.getElementById("total-streamed").textContent = Number(data.total_streamed).toLocaleString();
      document.getElementById("total-anomalies").textContent = Number(data.total_anomalies).toLocaleString();
      Object.assign(latestMap, data.latest_by_product || {});
      renderMatrix();
      (data.recent_alerts || []).slice().reverse().forEach(addAlertCard);
    }

    async function injectSpike() {
      const btn = document.getElementById("spike-btn");
      btn.textContent = "Injecting...";
      try {
        const res = await fetch(`/api/inject-spike?product_id=${activeCoin}`, { method: "POST" });
        const ev = await res.json();
        handleEvent(ev);
      } finally {
        btn.textContent = "Inject Test Whale Spike";
      }
    }

    function connectRadarWS() {
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${proto}//${location.host}/ws/radar`);
      ws.onmessage = (e) => handleEvent(JSON.parse(e.data));
      ws.onclose = () => setTimeout(connectRadarWS, 2000);
    }

    renderMatrix();
    loadInitialStats();
    connectRadarWS();
    requestAnimationFrame(drawPolarRadar);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return DASHBOARD_HTML
