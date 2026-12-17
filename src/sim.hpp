// Synthetic limit-order-book market: self-exciting (Hawkes) market orders,
// depth-dependent limit orders, per-order cancellations, intraday seasonality.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

#include "lob.hpp"

namespace oer {

struct Rng {
  uint64_t s[4];
  static uint64_t splitmix(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  void seed(uint64_t x) {
    for (auto& v : s) v = splitmix(x);
    have_spare = false;
  }
  static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t next() {
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
  }
  double uniform() { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }  // (0,1)
  double expo() { return -std::log(uniform()); }
  double normal() {
    if (have_spare) { have_spare = false; return spare; }
    double u = uniform(), v = uniform(), m = std::sqrt(-2 * std::log(u));
    spare = m * std::sin(6.283185307179586 * v);
    have_spare = true;
    return m * std::cos(6.283185307179586 * v);
  }
  double lognormal_mean(double mean, double sigma) {
    return std::exp(std::log(mean) - 0.5 * sigma * sigma + sigma * normal());
  }
  bool have_spare = false;
  double spare = 0;
};

struct SimParams {
  double mu = 0.8;                     // base market-order rate per side (1/s)
  double a_self = 0.20, a_cross = 0.05, beta = 0.5;  // Hawkes kernel (branching = (a_self+a_cross)/beta)
  double lam_lim = 5.0;                // limit orders per side per second
  double rho = 3.0;                    // limit-order depth decay (ticks)
  int K = 10;                          // max placement depth (ticks)
  double theta = 0.08;                 // cancel rate per resting order (1/s)
  double mo_mean = 150, lim_mean = 100, size_sigma = 0.8;
  double mo_mult = 1.0, lim_mult = 1.0;
  double agent_excite = 1.0;           // how strongly agent market orders excite flow
  double n_target = 45;                // liquidity providers replenish a side thinner than this many orders
};

// 0 = calm, 1 = normal, 2 = volatile (held-out stress regime)
inline SimParams regime_params(int regime) {
  SimParams p;
  if (regime == 0) { p.mo_mult = 0.8; p.lim_mult = 1.1; }
  else if (regime == 2) { p.mo_mult = 1.6; p.lim_mult = 0.75; p.a_self = 0.28; }
  return p;
}

constexpr double DAY_SECONDS = 23400.0;
// Intraday volume multiplier: heavy open, ramp into close.
inline double season(double t_day) {
  double open = 2.0 * std::exp(-t_day / 1200.0);
  double close = 1.2 * std::exp(-(DAY_SECONDS - t_day) / 1200.0);
  return (1.0 + open + close) / 1.25;  // ~unit mean over the day
}

struct LogEvent {
  double t; int type; int64_t id; int side; int price; int qty;  // LOBSTER-like: 1 add, 3 delete, 4 exec
};

class MarketSim {
 public:
  static constexpr int MID0 = 10000;
  SimParams P;
  OrderBook book;
  Rng rng;
  double t = 0;           // sim seconds since construction/reset
  double day_offset = 0;  // time-of-day (s) at t = 0
  double h[2] = {0, 0};   // Hawkes excitation, [0]=buy MO, [1]=sell MO
  int64_t next_id = 1;
  std::vector<float> mid_hist, tape_buy, tape_sell;  // one entry per elapsed second
  bool logging = false;
  std::vector<LogEvent> log;
  int64_t n_events = 0;
  double last_mid = MID0;

  void reset(uint64_t seed, const SimParams& p, double day_off, double burn_in) {
    P = p; rng.seed(seed); book.clear(); t = 0; day_offset = day_off;
    h[0] = h[1] = 0; next_id = 1; mid_hist.clear(); tape_buy.clear(); tape_sell.clear();
    log.clear(); n_events = 0; logging = false; last_mid = MID0;
    for (int k = 0; k < 30; ++k) {
      int n = 1 + (int)(rng.uniform() * 6.0 * std::exp(-k / 10.0));
      for (int i = 0; i < n; ++i) {
        book.add(next_id++, OrderBook::BID, MID0 - 1 - k, (int)rng.lognormal_mean(P.lim_mean, P.size_sigma) + 1);
        book.add(next_id++, OrderBook::ASK, MID0 + 1 + k, (int)rng.lognormal_mean(P.lim_mean, P.size_sigma) + 1);
      }
    }
    advance_to(burn_in);
  }

  void advance_to(double t_end) {
    while (t < t_end - 1e-9) {
      double blk_end = std::floor(t + 1e-9) + 1.0;
      if (blk_end > t_end) blk_end = t_end;
      run_block(blk_end);
    }
  }

  // Agent aggressive order. side: ASK = sell, BID = buy.
  MarketResult agent_market(int aggr_side, int64_t qty) {
    MarketResult r = book.market(aggr_side, qty, [&](int64_t id, int px, int q) {
      if (logging) log.push_back({t, 4, id, 1 - aggr_side, px, q});
    });
    double w = std::min(r.filled / P.mo_mean, 3.0) * P.agent_excite;
    int s = (aggr_side == OrderBook::BID) ? 0 : 1;
    h[s] += P.a_self * w; h[1 - s] += P.a_cross * w;
    return r;
  }

  // Expected total market-order volume (shares) over [day_start, day_start+len].
  static double expected_volume(const SimParams& p, double day_start, double len) {
    double n = (p.a_self + p.a_cross) / p.beta;
    double v = 0; int steps = (int)len;
    for (int i = 0; i < steps; ++i) v += season(day_start + i + 0.5);
    return 2.0 * p.mu * p.mo_mult / (1.0 - n) * p.mo_mean * v;
  }

 private:
  int cur_sec() const { return (int)std::floor(t + 1e-9); }

  void run_block(double t_end) {
    double sv = season(day_offset + 0.5 * (std::floor(t + 1e-9) + std::floor(t + 1e-9) + 1.0));
    double base_mo = P.mu * P.mo_mult * sv;
    double lim_base = P.lam_lim * P.lim_mult * sv;
    int sec = cur_sec();
    if ((int)tape_buy.size() <= sec) { tape_buy.resize(sec + 1, 0.f); tape_sell.resize(sec + 1, 0.f); }
    while (true) {
      double rm0 = base_mo + h[0], rm1 = base_mo + h[1];
      double Rc = P.theta * (book.n_orders(0) + book.n_orders(1));
      double lb = lim_base * refill(0), la = lim_base * refill(1);
      double Rbar = rm0 + rm1 + lb + la + Rc;
      double dt = rng.expo() / Rbar;
      if (t + dt >= t_end) {
        double d = std::exp(-P.beta * (t_end - t));
        h[0] *= d; h[1] *= d; t = t_end; break;
      }
      double d = std::exp(-P.beta * dt);
      h[0] *= d; h[1] *= d; t += dt;
      rm0 = base_mo + h[0]; rm1 = base_mo + h[1];
      double Rnow = rm0 + rm1 + lb + la + Rc;
      double u = rng.uniform() * Rbar;
      if (u > Rnow) continue;  // thinned
      ++n_events;
      if (u < rm0) market_event(OrderBook::BID, sec);
      else if (u < rm0 + rm1) market_event(OrderBook::ASK, sec);
      else if (u < rm0 + rm1 + lb) limit_event(OrderBook::BID);
      else if (u < rm0 + rm1 + lb + la) limit_event(OrderBook::ASK);
      else cancel_event();
    }
    if (std::fabs(t_end - std::round(t_end)) > 1e-9) return;  // only whole seconds are recorded
    mid_hist.push_back(book.two_sided() ? (float)book.mid() : (mid_hist.empty() ? (float)MID0 : mid_hist.back()));
  }

  double refill(int side) const {
    double n = std::max(1.0, (double)book.n_orders(side));
    return std::min(4.0, std::max(0.6, P.n_target / n));
  }

  void market_event(int aggr_side, int sec) {
    if (!book.two_sided()) return;
    last_mid = book.mid();
    int qty = (int)rng.lognormal_mean(P.mo_mean, P.size_sigma) + 1;
    MarketResult r = book.market(aggr_side, qty, [&](int64_t id, int px, int q) {
      if (logging) log.push_back({t, 4, id, 1 - aggr_side, px, q});
    });
    double w = std::min(std::max(qty / P.mo_mean, 0.3), 3.0);
    int s = (aggr_side == OrderBook::BID) ? 0 : 1;
    h[s] += P.a_self * w; h[1 - s] += P.a_cross * w;
    if (s == 0) tape_buy[sec] += (float)r.filled; else tape_sell[sec] += (float)r.filled;
  }

  void limit_event(int side) {
    if (book.two_sided()) last_mid = book.mid();
    int ref_ask = book.best_ask() < OrderBook::NT ? book.best_ask() : (int)std::ceil(last_mid) + 1;
    int ref_bid = book.best_bid() >= 0 ? book.best_bid() : (int)std::floor(last_mid) - 1;
    // depth k >= 1 from the opposite best, truncated geometric
    int k = 1;
    double u = rng.uniform();
    double q = std::exp(-1.0 / P.rho), norm = 1 - std::pow(q, P.K);
    double c = (1 - q) / norm, acc = c;
    while (u > acc && k < P.K) { ++k; c *= q; acc += c; }
    int price = (side == OrderBook::BID) ? ref_ask - k : ref_bid + k;
    int qty = (int)rng.lognormal_mean(P.lim_mean, P.size_sigma) + 1;
    int64_t id = next_id++;
    book.add(id, side, price, qty);
    if (logging) log.push_back({t, 1, id, side, price, qty});
  }

  void cancel_event() {
    int nb = book.n_orders(0), na = book.n_orders(1);
    if (nb + na == 0) return;
    int side = (rng.uniform() * (nb + na) < nb) ? OrderBook::BID : OrderBook::ASK;
    int n_side = book.n_orders(side);
    int r = (int)(rng.uniform() * n_side);
    int p = (side == OrderBook::BID) ? book.best_bid() : book.best_ask();
    int step = (side == OrderBook::BID) ? -1 : 1;
    for (int i = 0; i < 40 && p >= 1 && p < OrderBook::NT - 1; ++i, p += step) {
      const Level& L = book.level(side, p);
      int cnt = (int)L.q.size();
      if (r < cnt) {
        int64_t id = L.q[r].id;
        int qty = book.cancel(id);
        if (logging && qty > 0) log.push_back({t, 3, id, side, p, qty});
        return;
      }
      r -= cnt;
    }  // landed on an order outside the tracked window: no-op
  }
};

}  // namespace oer
