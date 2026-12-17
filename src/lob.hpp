// Price-time priority limit order book (integer ticks).
#pragma once
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace oer {

struct Order {
  int64_t id;
  int32_t qty;
};

struct Level {
  std::deque<Order> q;
  int64_t total = 0;
};

struct MarketResult {
  int64_t filled = 0;    // shares filled
  int64_t notional = 0;  // sum(price_ticks * qty)
  int64_t unfilled = 0;  // shares the book could not absorb
  int64_t levels_hit = 0;
};

class OrderBook {
 public:
  static constexpr int NT = 20000;  // price grid: ticks 0..NT-1
  enum Side { BID = 0, ASK = 1 };

  OrderBook() : lv_{std::vector<Level>(NT), std::vector<Level>(NT)} { clear(); }

  void clear() {
    for (auto& s : lv_)
      for (auto& l : s) {
        l.q.clear();
        l.total = 0;
      }
    loc_.clear();
    best_bid_ = -1;
    best_ask_ = NT;
    n_orders_[0] = n_orders_[1] = 0;
  }

  // Add a resting (non-crossing) limit order.
  void add(int64_t id, int side, int price, int qty) {
    if (price < 1 || price > NT - 2 || qty <= 0) return;
    Level& L = lv_[side][price];
    L.q.push_back({id, qty});
    L.total += qty;
    loc_[id] = {side, price};
    ++n_orders_[side];
    if (side == BID && price > best_bid_) best_bid_ = price;
    if (side == ASK && price < best_ask_) best_ask_ = price;
  }

  // Cancel a resting order; returns cancelled qty (0 if unknown / already filled).
  int cancel(int64_t id) {
    auto it = loc_.find(id);
    if (it == loc_.end()) return 0;
    int side = it->second.side, price = it->second.price;
    Level& L = lv_[side][price];
    int removed = 0;
    for (auto q = L.q.begin(); q != L.q.end(); ++q) {
      if (q->id == id) {
        removed = q->qty;
        L.q.erase(q);
        break;
      }
    }
    L.total -= removed;
    loc_.erase(it);
    --n_orders_[side];
    fix_best(side);
    return removed;
  }

  // Aggressive order. aggressor_side BID = buy (consumes asks), ASK = sell (consumes bids).
  // If `fill_cb` is non-null it is called as fill_cb(maker_id, price, qty).
  template <class CB>
  MarketResult market(int aggressor_side, int64_t qty, CB&& fill_cb) {
    MarketResult r;
    int book_side = 1 - aggressor_side;
    int64_t left = qty;
    while (left > 0) {
      int p = (book_side == ASK) ? best_ask_ : best_bid_;
      if (p < 0 || p >= NT) break;  // empty book side
      Level& L = lv_[book_side][p];
      ++r.levels_hit;
      while (left > 0 && !L.q.empty()) {
        Order& o = L.q.front();
        int take = (int)(o.qty < left ? o.qty : left);
        o.qty -= take;
        L.total -= take;
        left -= take;
        r.filled += take;
        r.notional += (int64_t)p * take;
        fill_cb(o.id, p, take);
        if (o.qty == 0) {
          loc_.erase(o.id);
          --n_orders_[book_side];
          L.q.pop_front();
        }
      }
      fix_best(book_side);
    }
    r.unfilled = left;
    return r;
  }
  MarketResult market(int aggressor_side, int64_t qty) {
    return market(aggressor_side, qty, [](int64_t, int, int) {});
  }

  int best_bid() const { return best_bid_; }
  int best_ask() const { return best_ask_; }
  bool two_sided() const { return best_bid_ >= 0 && best_ask_ < NT; }
  double mid() const { return 0.5 * (best_bid_ + best_ask_); }
  int spread() const { return best_ask_ - best_bid_; }
  int64_t qty_at(int side, int price) const { return lv_[side][price].total; }
  int n_orders(int side) const { return n_orders_[side]; }
  const Level& level(int side, int price) const { return lv_[side][price]; }

  // Total quantity within `n` ticks of the best price on one side.
  int64_t depth(int side, int n) const {
    int64_t s = 0;
    if (side == BID) {
      for (int p = best_bid_, k = 0; p >= 1 && k < n; --p, ++k) s += lv_[BID][p].total;
    } else {
      for (int p = best_ask_, k = 0; p < NT - 1 && k < n; ++p, ++k) s += lv_[ASK][p].total;
    }
    return s;
  }

 private:
  struct Loc {
    int side;
    int price;
  };
  void fix_best(int side) {
    if (side == BID) {
      while (best_bid_ >= 0 && lv_[BID][best_bid_].total == 0) --best_bid_;
    } else {
      while (best_ask_ < NT && lv_[ASK][best_ask_].total == 0) ++best_ask_;
    }
  }
  std::vector<Level> lv_[2];
  std::unordered_map<int64_t, Loc> loc_;
  int best_bid_, best_ask_;
  int n_orders_[2];
};

}  // namespace oer
