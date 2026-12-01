#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace pipeann {
  namespace resolver {
    constexpr size_t kTopK = 10;
    constexpr double kInf = std::numeric_limits<double>::infinity();
    inline void need(bool v, const char *m) {
      if (!v)
        throw std::runtime_error(m);
    }
    struct Input {
      std::vector<uint32_t> ids;
      std::vector<double> center, negative, positive;
      bool feature_valid = true;
    };
    using Observe = std::function<double(size_t, uint32_t)>;
    struct Outcome {
      size_t reads = 0;
      std::vector<size_t> top;
      bool resolved = false, read_all = false, failed_interval = false;
    };
    inline std::vector<size_t> ranking(const std::vector<double> &x, const std::vector<uint32_t> &ids) {
      std::vector<size_t> o(x.size());
      std::iota(o.begin(), o.end(), 0);
      std::sort(o.begin(), o.end(),
                [&](size_t a, size_t b) { return x[a] < x[b] || (x[a] == x[b] && ids[a] < ids[b]); });
      return o;
    }

    // [center - positive, center + negative], each end rounded outward
    inline bool interval(double center, double negative, double positive, double &lower, double &upper) {
      if (!std::isfinite(center) || !std::isfinite(negative) || negative < 0 || !std::isfinite(positive) ||
          positive < 0)
        return false;
      const double nr = std::nextafter(negative, kInf), pr = std::nextafter(positive, kInf);
      if (!std::isfinite(nr) || !std::isfinite(pr))
        return false;
      const double lo = center - pr, hi = center + nr;
      if (!std::isfinite(lo) || !std::isfinite(hi))
        return false;
      lower = std::nextafter(lo, -kInf);
      upper = std::nextafter(hi, kInf);
      return std::isfinite(lower) && std::isfinite(upper) && lower <= upper;
    }

    // Repeatedly reads the candidate in the most unresolved top-K boundary pairs until the K nearest are certain.
    // If a read lands outside its interval, every remaining candidate is read in the order of the estimates.
    class State {
      const Input x;
      const size_t n;
      std::vector<double> lower, upper, estimate, raw, original_center;
      std::vector<uint8_t> observed, inside;
      std::vector<size_t> degree, order, original;
      size_t count = 0;
      bool bound = false;
      Outcome result;

      bool less(size_t a, size_t b) const {
        return estimate[a] < estimate[b] || (estimate[a] == estimate[b] && x.ids[a] < x.ids[b]);
      }
      bool safe(size_t a, size_t b) const {
        if (observed[a] && observed[b])
          return raw[a] < raw[b] || (raw[a] == raw[b] && x.ids[a] < x.ids[b]);
        return upper[a] < lower[b];
      }
      void inspect() {
        if (result.read_all)
          for (size_t i = 0; i < n; ++i)
            estimate[i] = observed[i] ? raw[i] : original_center[i];
        std::partial_sort(order.begin(), order.begin() + kTopK, order.end(),
                          [&](size_t a, size_t b) { return less(a, b); });
        std::fill(inside.begin(), inside.end(), 0);
        std::fill(degree.begin(), degree.end(), 0);
        for (size_t k = 0; k < kTopK; ++k)
          inside[order[k]] = 1;
        bound = !result.read_all;
        if (!result.read_all)
          for (size_t k = 0; k < kTopK; ++k) {
            const size_t a = order[k];
            for (size_t b = 0; b < n; ++b)
              if (!inside[b] && !safe(a, b)) {
                bound = false;
                if (!observed[a])
                  ++degree[a];
                if (!observed[b])
                  ++degree[b];
              }
          }
      }
      void observe(size_t i, const Observe &callback) {
        need(i < n && !observed[i], "selected position or duplicate");
        const double value = callback(i, x.ids[i]);
        need(std::isfinite(value), "nonfinite selected distance");
        if (!result.read_all && (value < lower[i] || value > upper[i]))
          result.failed_interval = result.read_all = true;
        observed[i] = 1;
        raw[i] = lower[i] = upper[i] = estimate[i] = value;
        ++count;
      }

     public:
      explicit State(const Input &input) : x(input), n(input.ids.size()) {
        need(n >= kTopK && n <= 10000 && x.center.size() == n && x.negative.size() == n && x.positive.size() == n,
             "distance box shape");
        auto ids = x.ids;
        std::sort(ids.begin(), ids.end());
        need(std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "duplicate ID");
        lower.resize(n);
        upper.resize(n);
        estimate.resize(n);
        raw.resize(n);
        original_center.resize(n);
        observed.assign(n, 0);
        inside.assign(n, 0);
        degree.resize(n);
        order.resize(n);
        std::iota(order.begin(), order.end(), size_t(0));
        result.read_all = !x.feature_valid;
        for (size_t i = 0; i < n; ++i) {
          original_center[i] = std::isfinite(x.center[i]) ? x.center[i] : kInf;
          if (!interval(x.center[i], x.negative[i], x.positive[i], lower[i], upper[i]))
            result.read_all = true;
          else {
            const double half_lower = .5 * lower[i], half_upper = .5 * upper[i];
            estimate[i] = half_lower + half_upper;
            if (!std::isfinite(estimate[i]))
              result.read_all = true;
          }
        }
        original = ranking(original_center, x.ids);
      }
      Outcome run(const Observe &callback) {
        while (true) {
          inspect();
          if ((!result.read_all && bound) || count == n) {
            result.reads = count;
            result.top.assign(order.begin(), order.begin() + kTopK);
            result.resolved = !result.read_all && !result.failed_interval;
            return result;
          }
          size_t selected = n;
          if (result.read_all) {
            for (auto i : original)
              if (!observed[i]) {
                selected = i;
                break;
              }
          } else {
            for (size_t i = 0; i < n; ++i)
              if (!observed[i] && (selected == n || degree[i] > degree[selected] ||
                                   (degree[i] == degree[selected] && less(i, selected))))
                selected = i;
          }
          need(selected < n, "no selectable candidate");
          observe(selected, callback);
        }
      }
    };

  }  // namespace resolver
}  // namespace pipeann
