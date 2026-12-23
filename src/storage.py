"""DuckDB micro-batch persistence for streaming trades and ML anomaly alerts."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import duckdb


class StreamStorage:
    """Persists scored trade events and flagged anomalies to DuckDB."""

    def __init__(self, db_path: str | Path = "data/stream_warehouse.duckdb") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(self.db_path.as_posix())
        self._init_tables()

    def _init_tables(self) -> None:
        self.con.execute(
            """
            CREATE TABLE IF NOT EXISTS raw_trades (
                trade_ts TIMESTAMP,
                product_id VARCHAR,
                price DOUBLE,
                size DOUBLE,
                usd_value DOUBLE,
                size_zscore DOUBLE,
                trade_rate_10s INTEGER,
                anomaly_score DOUBLE,
                is_anomaly BOOLEAN,
                reason VARCHAR
            );
            """
        )
        self.con.execute(
            """
            CREATE TABLE IF NOT EXISTS anomaly_alerts (
                trade_ts TIMESTAMP,
                product_id VARCHAR,
                price DOUBLE,
                usd_value DOUBLE,
                size_zscore DOUBLE,
                anomaly_score DOUBLE,
                reason VARCHAR
            );
            """
        )

    def insert_batch(self, events: list[dict]) -> None:
        if not events:
            return

        now_ts = datetime.now(UTC).replace(tzinfo=None)
        trade_rows = [
            (
                e.get("trade_ts", now_ts),
                e["product_id"],
                e["price"],
                e["size"],
                e["usd_value"],
                e["size_zscore"],
                e["trade_rate_10s"],
                e["anomaly_score"],
                e["is_anomaly"],
                e["reason"],
            )
            for e in events
        ]
        self.con.executemany(
            """
            INSERT INTO raw_trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            trade_rows,
        )

        alert_rows = [
            (
                e.get("trade_ts", now_ts),
                e["product_id"],
                e["price"],
                e["usd_value"],
                e["size_zscore"],
                e["anomaly_score"],
                e["reason"],
            )
            for e in events
            if e["is_anomaly"]
        ]
        if alert_rows:
            self.con.executemany(
                """
                INSERT INTO anomaly_alerts VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                alert_rows,
            )

    def get_summary(self) -> dict:
        total_trades = self.con.execute("SELECT COUNT(*) FROM raw_trades").fetchall()[0][0]
        total_alerts = self.con.execute("SELECT COUNT(*) FROM anomaly_alerts").fetchall()[0][0]
        return {"total_trades": int(total_trades), "total_alerts": int(total_alerts)}

    def get_recent_alerts(self, limit: int = 20) -> list[dict]:
        rows = self.con.execute(
            """
            SELECT trade_ts, product_id, price, usd_value, size_zscore, anomaly_score, reason
            FROM anomaly_alerts
            ORDER BY trade_ts DESC
            LIMIT ?
            """,
            [limit],
        ).fetchall()
        return [
            {
                "trade_ts": r[0].strftime("%H:%M:%S") if r[0] else "",
                "product_id": r[1],
                "price": r[2],
                "usd_value": r[3],
                "size_zscore": r[4],
                "anomaly_score": r[5],
                "reason": r[6],
            }
            for r in rows
        ]

    def close(self) -> None:
        self.con.close()


if __name__ == "__main__":
    storage = StreamStorage()
    sample_events = [
        {
            "product_id": "BTC-USD",
            "price": 90100.0,
            "size": 0.02,
            "usd_value": 1802.0,
            "size_zscore": 0.1,
            "trade_rate_10s": 12,
            "anomaly_score": 0.48,
            "is_anomaly": False,
            "reason": "Normal",
        },
        {
            "product_id": "BTC-USD",
            "price": 90550.0,
            "size": 4.5,
            "usd_value": 407475.0,
            "size_zscore": 5.4,
            "trade_rate_10s": 31,
            "anomaly_score": 0.71,
            "is_anomaly": True,
            "reason": "Whale / Size Spike (z=5.4)",
        },
    ]
    storage.insert_batch(sample_events)
    print("Warehouse summary:", storage.get_summary())
    print("Recent alerts:", storage.get_recent_alerts(limit=5))
    storage.close()
