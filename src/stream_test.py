import asyncio
import json

import websockets

URL = "wss://ws-feed.exchange.coinbase.com"


async def watch_live_trades() -> None:
    async with websockets.connect(URL) as ws:
        subscribe_msg = {
            "type": "subscribe",
            "product_ids": ["BTC-USD", "ETH-USD", "SOL-USD"],
            "channels": ["matches"],
        }
        await ws.send(json.dumps(subscribe_msg))
        print("Connected! Waiting for 15 live trades...\n")

        count = 0
        async for raw_msg in ws:
            data = json.loads(raw_msg)
            if data.get("type") not in ("match", "last_match"):
                continue

            price = float(data["price"])
            size = float(data["size"])
            usd_value = price * size
            count += 1
            print(
                f"#{count:02d} | {data['product_id']:7s} | "
                f"${price:,.2f} | size={size:.4f} | value=${usd_value:,.2f}"
            )
            if count >= 15:
                break

    print("\nDone! Stream test succeeded.")


if __name__ == "__main__":
    asyncio.run(watch_live_trades())