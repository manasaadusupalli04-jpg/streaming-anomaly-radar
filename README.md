# Real-Time Streaming Anomaly Radar

An end-to-end **Streaming Data Engineering + AI** pipeline that ingests live cryptocurrency market trades over WebSockets, computes rolling time-window features, detects price and volume anomalies in real time using a pure-NumPy **Isolation Forest**, persists events in micro-batches to **DuckDB**, and broadcasts live alerts to a **360° Polar Threat Radar** UI.

## Architecture

```text
Coinbase Live WebSocket (BTC, ETH, SOL)
        │
        ▼
Rolling Window Feature Engine (USD value, price deviation %, size Z-score, 10s burst rate)
        │
        ▼
NumPy Isolation Forest + Z-Score Detector
        ├──────────────────────────────┐
        ▼                              ▼
DuckDB Micro-Batch Storage     FastAPI WebSocket (/ws/radar)
(raw_trades + anomaly_alerts)          │
                                       ▼
                        360° Polar Threat Radar UI
                  (Ember / Matrix / Amethyst Themes + Spike Simulator)
```

## Key Features

- **Live WebSocket Ingestion:** Subscribes to real-time `matches` trades for `BTC-USD`, `ETH-USD`, and `SOL-USD` with automatic reconnect.
- **Streaming Feature Engineering:** Computes sliding-window USD size Z-scores, price deviation, and 10-second trade burst velocity per asset in memory.
- **Pure-NumPy Isolation Forest:** Self-contained randomized isolation tree ensemble scoring multi-feature outliers without heavy external C/DLL dependencies.
- **DuckDB Micro-Batch Persistence:** Saves both `raw_trades` and `anomaly_alerts` so historical anomalies persist across restarts.
- **360° Interactive Radar Dashboard:** Live sweeping polar threat radar with clickable trade blips, real-time feature matrix, 3 switchable themes (`Ember`, `Matrix`, `Amethyst`), and a **Test Whale Spike** simulator.

## Project Structure

```text
streaming-anomaly-radar/
├── pyproject.toml           # Dependencies, Ruff, and pytest config
├── src/
│   ├── stream_test.py       # Standalone 15-trade WebSocket smoke test
│   ├── detector.py          # Rolling window features + NumPy Isolation Forest
│   ├── storage.py           # DuckDB micro-batch persistence (raw_trades, anomaly_alerts)
│   └── app.py               # FastAPI server, WS broadcaster, and 360° Polar Radar UI
└── tests/
    └── test_radar.py        # Unit tests for ML detector and DuckDB storage
```

## How to Run Locally

1. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```

2. **Launch the live streaming radar:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn src.app:app --port 8000
   ```
   Then open **`http://127.0.0.1:8000`** in your browser.

3. **Run code checks and unit tests:**
   ```powershell
   .\.venv\Scripts\python.exe -m ruff check .
   .\.venv\Scripts\python.exe -m pytest
   ```
