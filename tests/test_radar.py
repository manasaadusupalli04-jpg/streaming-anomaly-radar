"""Unit tests for streaming feature engineering, ML anomaly detection, and DuckDB storage."""

from pathlib import Path

from src.detector import AnomalyDetector
from src.storage import StreamStorage


def test_detector_flags_whale_spike() -> None:
    detector = AnomalyDetector(window_size=60, warmup=15)
    for i in range(25):
        res = detector.evaluate("BTC-USD", 50000.0 + (i % 3), 0.01)
    assert res["is_anomaly"] is False

    spike = detector.evaluate("BTC-USD", 51500.0, 10.0)
    assert spike["is_anomaly"] is True
    assert spike["usd_value"] == 515000.0
    assert abs(spike["size_zscore"]) >= 3.0


def test_storage_persists_trades_and_alerts(tmp_path: Path) -> None:
    db_file = tmp_path / "test_stream.duckdb"
    storage = StreamStorage(db_file)
    try:
        storage.insert_batch(
            [
                {
                    "product_id": "ETH-USD",
                    "price": 2000.0,
                    "size": 0.1,
                    "usd_value": 200.0,
                    "size_zscore": 0.2,
                    "trade_rate_10s": 5,
                    "anomaly_score": 0.41,
                    "is_anomaly": False,
                    "reason": "Normal",
                },
                {
                    "product_id": "ETH-USD",
                    "price": 2100.0,
                    "size": 250.0,
                    "usd_value": 525000.0,
                    "size_zscore": 6.8,
                    "trade_rate_10s": 18,
                    "anomaly_score": 0.78,
                    "is_anomaly": True,
                    "reason": "Whale / Size Spike (z=6.8)",
                },
            ]
        )
        summary = storage.get_summary()
        assert summary["total_trades"] == 2
        assert summary["total_alerts"] == 1

        alerts = storage.get_recent_alerts(limit=5)
        assert len(alerts) == 1
        assert alerts[0]["product_id"] == "ETH-USD"
    finally:
        storage.close()
