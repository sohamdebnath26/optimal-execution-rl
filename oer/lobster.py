"""Replay real LOBSTER-format message files through the same C++ order book used by the simulator.

LOBSTER message columns: time, type, order_id, size, price, direction
  type 1 new limit order | 2 partial cancel | 3 total delete | 4 execution of a visible limit order
  5 execution of a hidden order (no book change) | 6 cross | 7 trading halt
  price is in units of 1/10000 dollar; direction is the side of the RESTING limit order (1 bid, -1 ask).
The same reader works on any venue feed converted to these columns (e.g. Binance L2 diffs).
"""
import numpy as np
from . import _oer

TICK_SCALE = 100  # 1/10000 dollar per unit -> $0.01 ticks


def read_messages(path, max_rows=None):
    m = np.loadtxt(path, delimiter=",", max_rows=max_rows, ndmin=2)
    if m.shape[1] < 6:
        raise ValueError(f"expected >=6 columns in {path}, got {m.shape[1]}")
    return m[:, :6]


def replay(messages, tick_scale=TICK_SCALE, price_offset=None, snapshot_every=0):
    """Rebuild the book from a message stream.

    Returns (book, snapshots) where snapshots is [n, 5]: time, bid, ask, bid_qty, ask_qty
    (prices in ticks, relative to the same offset applied on the way in).
    """
    b = _oer.OrderBook()
    px = messages[:, 4] / tick_scale
    if price_offset is None:
        price_offset = int(round(np.median(px))) - _oer.OrderBook.NT // 2
    snaps, live = [], {}
    for i, (t, typ, oid, size, price, direction) in enumerate(messages):
        typ, oid, size = int(typ), int(oid), int(size)
        p = int(round(price / tick_scale)) - price_offset
        side = 0 if direction > 0 else 1
        if typ == 1:
            b.add(oid, side, p, size)
            live[oid] = size
        elif typ in (2, 3, 4):
            have = live.get(oid)
            if have is None:
                continue
            if typ == 3 or size >= have:
                b.cancel(oid)
                live.pop(oid, None)
            else:  # partial: cancel and re-add the remainder (loses queue position, see README limitations)
                b.cancel(oid)
                b.add(oid, side, p, have - size)
                live[oid] = have - size
        # types 5-7 leave the visible book unchanged
        if snapshot_every and i % snapshot_every == 0:
            snaps.append((t, b.best_bid(), b.best_ask(), b.qty_at(0, max(b.best_bid(), 0)),
                          b.qty_at(1, min(b.best_ask(), _oer.OrderBook.NT - 1))))
    return b, (np.array(snaps) if snaps else np.zeros((0, 5)))


def write_messages(events, path, tick_scale=TICK_SCALE, price_offset=0):
    """Write a simulator event log (t, type, id, side, price_ticks, qty) as a LOBSTER-format file."""
    out = np.zeros((len(events), 6))
    out[:, 0] = events[:, 0]
    out[:, 1] = events[:, 1]
    out[:, 2] = events[:, 2]
    out[:, 3] = events[:, 5]
    out[:, 4] = (events[:, 4] + price_offset) * tick_scale
    out[:, 5] = np.where(events[:, 3] == 0, 1, -1)
    np.savetxt(path, out, delimiter=",", fmt="%.6f,%d,%d,%d,%d,%d")
    return path
