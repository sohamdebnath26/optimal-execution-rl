"""Round-trip: simulator events -> LOBSTER-format file -> replay -> same book state."""
import os, tempfile
import numpy as np
from oer import _oer, lobster


def test_lobster_roundtrip():
    s = _oer.MarketSim(); s.reset(3, 1, 3000.0, 60.0)
    s.set_logging(True); s.advance_to(s.t + 120.0)
    ev = s.event_log()
    assert len(ev) > 500, "simulator produced too few events to test"
    with tempfile.TemporaryDirectory() as d:
        p = lobster.write_messages(ev, os.path.join(d, "msg.csv"))
        msgs = lobster.read_messages(p)
        assert msgs.shape == (len(ev), 6)
        book, snaps = lobster.replay(msgs, price_offset=0, snapshot_every=200)
    # Replaying the log must reproduce the live book's top of book.
    assert book.best_bid() == s.book.best_bid()
    assert book.best_ask() == s.book.best_ask()
    assert book.qty_at(0, book.best_bid()) == s.book.qty_at(0, s.book.best_bid())
    assert book.qty_at(1, book.best_ask()) == s.book.qty_at(1, s.book.best_ask())
    assert len(snaps) > 0 and (snaps[:, 1] < snaps[:, 2]).all()
