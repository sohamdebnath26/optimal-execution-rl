#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>

#include "env.hpp"

namespace py = pybind11;
using namespace oer;

template <class T>
py::array_t<T> arr(size_t n) { return py::array_t<T>(n); }

PYBIND11_MODULE(_oer, m) {
  m.doc() = "C++ limit order book, synthetic market simulator and execution environment";
  m.attr("OBS_DIM") = OBS_DIM;
  m.def("season", &season);
  m.def("expected_volume", [](int regime, double day_start, double length) {
    return MarketSim::expected_volume(regime_params(regime), day_start, length);
  });

  py::class_<OrderBook>(m, "OrderBook")
      .def(py::init<>())
      .def_property_readonly_static("NT", [](py::object) { return OrderBook::NT; })
      .def("add", &OrderBook::add)
      .def("cancel", &OrderBook::cancel)
      .def("market", [](OrderBook& b, int side, int64_t qty) {
        std::vector<std::tuple<int64_t, int, int>> fills;
        MarketResult r = b.market(side, qty, [&](int64_t id, int px, int q) { fills.emplace_back(id, px, q); });
        return py::make_tuple(r.filled, r.notional, r.unfilled, fills);
      })
      .def("best_bid", &OrderBook::best_bid)
      .def("best_ask", &OrderBook::best_ask)
      .def("qty_at", &OrderBook::qty_at)
      .def("depth", &OrderBook::depth)
      .def("n_orders", &OrderBook::n_orders);

  // Raw market simulator: used for throughput benchmarks, calibration and the LOBSTER round-trip test.
  py::class_<MarketSim>(m, "MarketSim")
      .def(py::init<>())
      .def("reset", [](MarketSim& s, uint64_t seed, int regime, double day_off, double burn) {
        s.reset(seed, regime_params(regime), day_off, burn);
      })
      .def("advance_to", &MarketSim::advance_to, py::call_guard<py::gil_scoped_release>())
      .def("set_logging", [](MarketSim& s, bool on) { s.logging = on; s.log.clear(); })
      .def_property_readonly("n_events", [](MarketSim& s) { return s.n_events; })
      .def_property_readonly("t", [](MarketSim& s) { return s.t; })
      .def_property_readonly("F", [](MarketSim& s) { return s.F(); })
      .def_property_readonly("mid_hist", [](MarketSim& s) { return py::array_t<float>(s.mid_hist.size(), s.mid_hist.data()); })
      .def_property_readonly("book", [](MarketSim& s) -> OrderBook& { return s.book; }, py::return_value_policy::reference_internal)
      .def("event_log", [](MarketSim& s) {
        size_t n = s.log.size();
        py::array_t<double> out({n, (size_t)6});
        auto a = out.mutable_unchecked<2>();
        for (size_t i = 0; i < n; ++i) {
          const auto& e = s.log[i];
          a(i, 0) = e.t; a(i, 1) = e.type; a(i, 2) = (double)e.id; a(i, 3) = e.side; a(i, 4) = e.price; a(i, 5) = e.qty;
        }
        return out;
      });

  py::class_<VecEnv>(m, "VecEnv")
      .def(py::init<int, int, double, double, int>(), py::arg("n"), py::arg("T") = 60, py::arg("dt") = 30.0,
           py::arg("burn") = 300.0, py::arg("nthreads") = 2)
      .def("reset", [](VecEnv& v, py::array_t<uint64_t> seeds, py::array_t<int> regimes, py::array_t<double> parts,
                       py::array_t<int> sells, py::array_t<double> day_starts) {
        auto s = seeds.unchecked<1>(); auto r = regimes.unchecked<1>(); auto p = parts.unchecked<1>();
        auto sl = sells.unchecked<1>(); auto d = day_starts.unchecked<1>();
        py::gil_scoped_release rel;
        v.parallel([&](int i) { v.envs[i].reset(s(i), r(i), p(i), sl(i), d(i)); });
      })
      .def("step", [](VecEnv& v, py::array_t<int64_t> target) {
        auto t = target.unchecked<1>();
        auto rew = arr<double>(v.envs.size());
        auto rw = rew.mutable_unchecked<1>();
        {
          py::gil_scoped_release rel;
          v.parallel([&](int i) { rw(i) = v.envs[i].step(t(i)); });
        }
        return rew;
      })
      .def("obs", [](VecEnv& v) {
        size_t n = v.envs.size();
        py::array_t<float> o({n, (size_t)OBS_DIM});
        float* p = o.mutable_data();
        v.parallel([&](int i) { v.envs[i].obs(p + (size_t)i * OBS_DIM); });
        return o;
      })
      .def("remaining", [](VecEnv& v) { auto a = arr<int64_t>(v.envs.size()); auto w = a.mutable_unchecked<1>(); for (size_t i = 0; i < v.envs.size(); ++i) w(i) = v.envs[i].remaining(); return a; })
      .def("quantity", [](VecEnv& v) { auto a = arr<int64_t>(v.envs.size()); auto w = a.mutable_unchecked<1>(); for (size_t i = 0; i < v.envs.size(); ++i) w(i) = v.envs[i].Q; return a; })
      .def("step_index", [](VecEnv& v) { auto a = arr<int>(v.envs.size()); auto w = a.mutable_unchecked<1>(); for (size_t i = 0; i < v.envs.size(); ++i) w(i) = v.envs[i].k; return a; })
      .def("is_bps", [](VecEnv& v) { auto a = arr<double>(v.envs.size()); auto w = a.mutable_unchecked<1>(); for (size_t i = 0; i < v.envs.size(); ++i) w(i) = v.envs[i].is_bps; return a; })
      .def("day_start", [](VecEnv& v) { auto a = arr<double>(v.envs.size()); auto w = a.mutable_unchecked<1>(); for (size_t i = 0; i < v.envs.size(); ++i) w(i) = v.envs[i].day_start; return a; })
      .def("expected_volume", [](VecEnv& v) { auto a = arr<double>(v.envs.size()); auto w = a.mutable_unchecked<1>(); for (size_t i = 0; i < v.envs.size(); ++i) w(i) = v.envs[i].V_exp; return a; })
      .def("done", [](VecEnv& v) { for (auto& e : v.envs) if (!e.done) return false; return true; });
}
