"""Streaming rolling-window feature engineering and NumPy Isolation Forest detector."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque

import numpy as np


def _c_factor(n: int) -> float:
    """Average path length of unsuccessful search in a Binary Search Tree."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)


class _IsolationTree:
    """Single randomized isolation tree for fast streaming outlier scoring."""

    def __init__(self, max_depth: int, rng: np.random.Generator) -> None:
        self.max_depth = max_depth
        self.rng = rng
        self.feature_idx: int | None = None
        self.split_val: float = 0.0
        self.left: _IsolationTree | None = None
        self.right: _IsolationTree | None = None
        self.size: int = 0

    def fit(self, X: np.ndarray, depth: int = 0) -> _IsolationTree:
        self.size = len(X)
        if depth >= self.max_depth or self.size <= 1:
            return self

        n_features = X.shape[1]
        col = int(self.rng.integers(0, n_features))
        col_min = float(X[:, col].min())
        col_max = float(X[:, col].max())
        if col_max - col_min < 1e-12:
            return self

        self.feature_idx = col
        self.split_val = float(self.rng.uniform(col_min, col_max))
        mask = X[:, col] < self.split_val
        self.left = _IsolationTree(self.max_depth, self.rng).fit(X[mask], depth + 1)
        self.right = _IsolationTree(self.max_depth, self.rng).fit(X[~mask], depth + 1)
        return self

    def path_length(self, x: np.ndarray, depth: int = 0) -> float:
        if self.feature_idx is None or self.left is None or self.right is None:
            return depth + _c_factor(self.size)
        if x[self.feature_idx] < self.split_val:
            return self.left.path_length(x, depth + 1)
        return self.right.path_length(x, depth + 1)


class NumPyIsolationForest:
    """Pure-NumPy Isolation Forest (zero external C/DLL dependencies)."""

    def __init__(self, n_trees: int = 40, sample_size: int = 64, seed: int = 42) -> None:
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.rng = np.random.default_rng(seed)
        self.trees: list[_IsolationTree] = []
        self.c_norm: float = 1.0

    def fit(self, X: np.ndarray) -> None:
        n = min(len(X), self.sample_size)
        max_depth = max(1, math.ceil(math.log2(max(n, 2))))
        self.c_norm = max(_c_factor(n), 1e-9)
        self.trees = []
        for _ in range(self.n_trees):
            idx = self.rng.choice(len(X), size=n, replace=False)
            tree = _IsolationTree(max_depth, self.rng).fit(X[idx])
            self.trees.append(tree)

    def score(self, x: np.ndarray) -> float:
        """Returns anomaly score in [0, 1]; values >= 0.62 indicate outliers."""
        avg_path = float(np.mean([t.path_length(x) for t in self.trees]))
        return float(2.0 ** (-avg_path / self.c_norm))


class AnomalyDetector:
    """Computes rolling window features and scores trades in real time."""

    def __init__(self, window_size: int = 120, warmup: int = 20) -> None:
        self.window_size = window_size
        self.warmup = warmup
        self.history: dict[str, deque[tuple[float, float, float]]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self.feature_buffer: dict[str, deque[list[float]]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self.models: dict[str, NumPyIsolationForest] = {}
        self.counts: dict[str, int] = defaultdict(int)

    def evaluate(self, product_id: str, price: float, size: float) -> dict:
        now = time.time()
        usd_value = price * size
        hist = self.history[product_id]

        # Compute rolling window features from recent trades
        if len(hist) >= 5:
            prices = np.array([h[1] for h in hist])
            values = np.array([h[2] for h in hist])
            mean_price = float(prices.mean())
            price_dev_pct = ((price - mean_price) / mean_price) * 100.0 if mean_price else 0.0
            std_val = float(values.std())
            size_zscore = (usd_value - float(values.mean())) / std_val if std_val > 1e-9 else 0.0
            trade_rate_10s = sum(1 for h in hist if (now - h[0]) <= 10.0)
        else:
            price_dev_pct = 0.0
            size_zscore = 0.0
            trade_rate_10s = len(hist)

        features = [usd_value, abs(price_dev_pct), abs(size_zscore), float(trade_rate_10s)]
        hist.append((now, price, usd_value))
        self.feature_buffer[product_id].append(features)
        self.counts[product_id] += 1

        # Train / refresh Isolation Forest once warmed up
        if len(self.feature_buffer[product_id]) >= self.warmup and (
            product_id not in self.models or self.counts[product_id] % 40 == 0
        ):
            model = NumPyIsolationForest(n_trees=40, sample_size=64, seed=42)
            model.fit(np.array(self.feature_buffer[product_id]))
            self.models[product_id] = model

        is_anomaly = False
        anomaly_score = 0.0
        reason = "Warming up"

        if product_id in self.models:
            anomaly_score = round(self.models[product_id].score(np.array(features)), 4)
            if anomaly_score >= 0.62 or abs(size_zscore) >= 3.0 or usd_value >= 250_000:
                is_anomaly = True
                reason = (
                    f"Whale / Size Spike (z={size_zscore:.1f})"
                    if abs(size_zscore) >= 3.0 or usd_value >= 250_000
                    else f"ML Outlier (score={anomaly_score:.2f})"
                )
            else:
                reason = "Normal"
        elif abs(size_zscore) >= 3.0 or usd_value >= 250_000:
            is_anomaly = True
            anomaly_score = 0.85
            reason = f"Whale / Size Spike (z={size_zscore:.1f})"

        return {
            "product_id": product_id,
            "price": price,
            "size": size,
            "usd_value": round(usd_value, 2),
            "size_zscore": round(size_zscore, 2),
            "trade_rate_10s": trade_rate_10s,
            "anomaly_score": anomaly_score,
            "is_anomaly": is_anomaly,
            "reason": reason,
        }


if __name__ == "__main__":
    import asyncio
    import json

    import websockets

    async def test_live() -> None:
        detector = AnomalyDetector(warmup=20)
        url = "wss://ws-feed.exchange.coinbase.com"
        async with websockets.connect(url) as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "subscribe",
                        "product_ids": ["BTC-USD"],
                        "channels": ["matches"],
                    }
                )
            )
            print("Warming up ML model on live BTC-USD trades (45 trades)...\n")
            seen = 0
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") not in ("match", "last_match"):
                    continue
                res = detector.evaluate("BTC-USD", float(msg["price"]), float(msg["size"]))
                seen += 1
                tag = f"ANOMALY! ({res['reason']})" if res["is_anomaly"] else res["reason"]
                print(
                    f"#{seen:02d} | ${res['price']:,.2f} | ${res['usd_value']:>9,.2f} | "
                    f"z={res['size_zscore']:>5.2f} | score={res['anomaly_score']:.2f} | {tag}"
                )
                if seen >= 45:
                    break

    asyncio.run(test_live())
