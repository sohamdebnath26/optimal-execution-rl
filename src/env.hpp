// Optimal-execution environment: liquidate (or acquire) Q shares over T decision steps
// with market orders against the simulated LOB. Reward = -implementation shortfall (bps).
#pragma once
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

#include "sim.hpp"

namespace oer {

constexpr int OBS_DIM = 14;

class ExecEnv {
 public:
  int T = 60;
  double dt = 30.0, burn = 300.0;
  MarketSim sim;
  int k = 0, aggr_side = OrderBook::ASK;
  double sgn = 1.0;  // +1 sell parent order, -1 buy
  int64_t Q = 0, executed = 0, notional = 0;
  double P0 = MarketSim::MID0, day_start = 0, V_exp = 0, is_bps = 0;
  bool done = true;

  void reset(uint64_t seed, int regime, double part, int sell, double day0) {
    SimParams p = regime_params(regime);
    day_start = std::max(day0, burn);
    sim.reset(seed, p, day_start - burn, burn);
    k = 0; executed = 0; notional = 0; is_bps = 0; done = false;
    aggr_side = sell ? OrderBook::ASK : OrderBook::BID;
    sgn = sell ? 1.0 : -1.0;
    P0 = sim.book.mid();
    V_exp = MarketSim::expected_volume(p, day_start, T * dt);
    Q = std::max<int64_t>(1, (int64_t)std::llround(part * V_exp));
  }

  int64_t remaining() const { return Q - executed; }

  // Execute `target` shares now (forced to finish on the last step); then advance the market.
  double step(int64_t target) {
    if (done) return 0.0;
    int64_t rem = remaining();
    int64_t q = std::min(std::max<int64_t>(target, 0), rem);
    if (k == T - 1) q = rem;
    double cost = 0;
    if (q > 0) {
      MarketResult r = sim.agent_market(aggr_side, q);
      executed += r.filled;
      notional += r.notional;
      cost += sgn * (P0 * r.filled - (double)r.notional);
      if (k == T - 1 && r.unfilled > 0)  // book exhausted: penalise at 100 ticks (100 bps) worse than arrival
        cost += (double)r.unfilled * 100.0;
    }
    double c_bps = cost / ((double)Q * P0) * 1e4;
    is_bps += c_bps;
    ++k;
    if (k >= T) done = true;
    else sim.advance_to(sim.t + dt);
    return -c_bps;
  }

  void obs(float* o) const {
    const OrderBook& b = sim.book;
    int Tabs = (int)std::llround(sim.t);
    double mid = b.two_sided() ? b.mid() : P0;
    auto mid_ago = [&](int s) { int i = std::max(0, Tabs - s - 1); return (double)sim.mid_hist[i]; };
    double bq = (double)b.qty_at(0, std::max(b.best_bid(), 0)), aq = (double)b.qty_at(1, std::min(b.best_ask(), OrderBook::NT - 1));
    double d5b = (double)b.depth(0, 5), d5a = (double)b.depth(1, 5);
    double hit = (aggr_side == OrderBook::ASK) ? d5b : d5a;
    double rem = (double)std::max<int64_t>(remaining(), 1);
    double bps = 1e4 / P0;
    double buy = 0, sell = 0;
    for (int s = 1; s <= 10; ++s) { int i = std::max(0, Tabs - s); buy += sim.tape_buy[i]; sell += sim.tape_sell[i]; }
    double m = 0, m2 = 0;
    for (int s = 1; s <= 60; ++s) { double r = (mid_ago(s - 1) - mid_ago(s)) * bps; m += r; m2 += r * r; }
    m /= 60; double vol = std::sqrt(std::max(0.0, m2 / 60 - m * m));
    double day_now = day_start + k * dt, s_now = season(day_now), s_ahead = 0;
    int rem_steps = std::max(1, T - k);
    for (int j = 0; j < rem_steps; ++j) s_ahead += season(day_start + (k + j) * dt + 0.5 * dt);
    s_ahead /= rem_steps;
    o[0] = (float)(1.0 - (double)k / T);
    o[1] = (float)(rem / Q);
    o[2] = (float)(b.two_sided() ? b.spread() : 5);
    o[3] = (float)(sgn * (bq - aq) / (bq + aq + 1));
    o[4] = (float)(sgn * (d5b - d5a) / (d5b + d5a + 1));
    o[5] = (float)std::min(5.0, std::max(-5.0, std::log((hit + 1.0) / rem)));
    o[6] = (float)(sgn * (mid - mid_ago(1)) * bps);
    o[7] = (float)(sgn * (mid - mid_ago(10)) * bps);
    o[8] = (float)(sgn * (mid - mid_ago(60)) * bps);
    o[9] = (float)vol;
    o[10] = (float)(sgn * (buy - sell) / (buy + sell + 1));
    o[11] = (float)((double)Q / V_exp);
    o[12] = (float)s_now;
    o[13] = (float)(s_ahead / s_now);
  }
};

class VecEnv {
 public:
  std::vector<ExecEnv> envs;
  int nthreads;
  VecEnv(int n, int T, double dt, double burn, int nthreads_) : envs(n), nthreads(nthreads_) {
    for (auto& e : envs) { e.T = T; e.dt = dt; e.burn = burn; }
  }
  template <class F>
  void parallel(F f) {
    int n = (int)envs.size(), nt = std::max(1, std::min(nthreads, n));
    if (nt == 1) { for (int i = 0; i < n; ++i) f(i); return; }
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
      th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
  }
};

}  // namespace oer
