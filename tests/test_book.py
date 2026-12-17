"""Correctness tests for the C++ order book and simulator. Run: python -m pytest -q tests"""
import numpy as np
from oer import _oer


def make_book():
    b = _oer.OrderBook()
    # bids: 100@9999 (id1), 50@9999 (id2), 80@9998 (id3); asks: 60@10001 (id4), 40@10001 (id5), 90@10002 (id6)
    for oid, side, px, q in [(1, 0, 9999, 100), (2, 0, 9999, 50), (3, 0, 9998, 80),
                             (4, 1, 10001, 60), (5, 1, 10001, 40), (6, 1, 10002, 90)]:
        b.add(oid, side, px, q)
    return b


def test_best_prices_and_depth():
    b = make_book()
    assert b.best_bid() == 9999 and b.best_ask() == 10001
    assert b.qty_at(0, 9999) == 150 and b.qty_at(1, 10001) == 100
    assert b.depth(0, 2) == 230 and b.depth(1, 2) == 190


def test_price_time_priority():
    b = make_book()
    filled, notional, unfilled, fills = b.market(1, 120)  # sell 120 into bids: id1 (100) then id2 (20)
    assert (filled, unfilled) == (120, 0)
    assert [f[0] for f in fills] == [1, 2] and [f[2] for f in fills] == [100, 20]
    assert notional == 120 * 9999
    assert b.qty_at(0, 9999) == 30


def test_walks_the_book_and_vwap():
    b = make_book()
    filled, notional, unfilled, _ = b.market(0, 150)  # buy 150: 100@10001 then 50@10002
    assert filled == 150 and notional == 100 * 10001 + 50 * 10002
    assert b.best_ask() == 10002 and b.qty_at(1, 10002) == 40


def test_unfilled_when_book_exhausted():
    b = make_book()
    filled, _, unfilled, _ = b.market(0, 10_000)
    assert filled == 190 and unfilled == 9_810
    assert b.best_ask() >= 20000 - 1 or b.n_orders(1) == 0


def test_cancel_updates_best_and_counts():
    b = make_book()
    assert b.cancel(4) == 60 and b.cancel(4) == 0  # second cancel is a no-op
    assert b.qty_at(1, 10001) == 40
    b.cancel(5)
    assert b.best_ask() == 10002 and b.n_orders(1) == 1


def test_simulator_deterministic_and_stable():
    def run(seed):
        s = _oer.MarketSim(); s.reset(seed, 1, 3000.0, 300.0); s.advance_to(1500.0)
        return s.n_events, s.book.best_bid(), s.book.best_ask(), np.array(s.mid_hist)
    a, b = run(7), run(7)
    assert a[:3] == b[:3] and np.array_equal(a[3], b[3])
    c = run(8)
    assert a[0] != c[0]
    for seed in range(20):
        _, bid, ask, mh = run(seed)
        assert 0 < bid < ask < 20000 and ask - bid < 30


def test_env_conservation_and_determinism():
    def episode(strategy_seed):
        v = _oer.VecEnv(4, 60, 30.0, 300.0, 1)
        v.reset(np.arange(4, dtype=np.uint64) + 100, np.array([0, 1, 1, 2], dtype=np.int32),
                np.full(4, 0.03), np.array([1, 0, 1, 0], dtype=np.int32), np.full(4, 5000.0))
        Q = v.quantity()
        while not v.done():
            rem = v.remaining(); left = 60 - v.step_index()
            v.step((rem // np.maximum(left, 1)).astype(np.int64))
        return Q, v.remaining(), v.is_bps()
    Q, rem, is1 = episode(0)
    assert (rem == 0).all()                          # all shares executed
    assert np.array_equal(is1, episode(0)[2])        # deterministic
    assert np.isfinite(is1).all()
