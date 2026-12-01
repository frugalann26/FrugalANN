#pragma once
#ifdef __FAST_MATH__
#error "the resolver needs strict IEEE arithmetic"
#endif
#include "fold.h"
#include "resolver/interval.h"
#include "resolver/box.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace pipeann {
  namespace resolver {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

    // the threshold Phi^-1(1 - eps) for eps = delta / n_q, by Acklam's rational approximation and two Halley steps
    inline double upper_tail_quantile(double eps) {
      need(eps > 0 && eps < 0.5, "tail probability outside (0, 0.5)");
      static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,  -2.759285104469687e+02,
                                 1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
      static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                 6.680131188771972e+01, -1.328068155288572e+01};
      static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                 -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
      static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                 3.754408661907416e+00};
      double x;
      if (eps < 0.02425) {
        const double q = std::sqrt(-2 * std::log(eps));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
      } else {
        const double q = eps - 0.5, r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
      }
      for (int i = 0; i < 2; ++i) {
        const double e = 0.5 * std::erfc(-x / M_SQRT2) - eps;
        const double u = e * std::sqrt(2 * M_PI) * std::exp(x * x / 2);
        x = x - u / (1 + x * u / 2);
      }
      return -x;
    }

    enum class Kernel { DistanceBox, FixedDepth };
    struct Config {
      Kernel kernel = Kernel::DistanceBox;
      size_t prefix = 0;
    };

    struct Operand {
      double score = kNaN;
      double f_add = kNaN, f_rescale = kNaN, g_add = kNaN;
      double rho2 = kNaN, w2 = kNaN;
      uint8_t valid = fold::INVALID;
    };
    struct Pool {
      uint16_t n_q = 0;
      uint32_t dim = 0;
      std::vector<uint32_t> ids;
      std::vector<Operand> op;
    };

    struct Boxes {
      std::vector<double> center, negative, positive, lower, upper;
      bool feature_valid = true;
    };
    inline bool model_box(const Operand &o, double tau, double margin, int dim, double &negative, double &positive) {
      if (o.valid == fold::DEGENERATE) {
        negative = positive = margin;
        return true;
      }
      if (o.valid != fold::USABLE)
        return false;
      const double dot = (o.score - o.g_add - o.rho2) / o.f_rescale;
      const auto iv = endpoints(o.rho2, o.g_add, o.f_rescale, dot, o.w2, tau, dim);
      if (!iv.ok)
        return false;
      const auto hw = half_widths(o.score, iv);
      negative = hw.negative + margin;
      positive = hw.positive + margin;
      return std::isfinite(negative) && std::isfinite(positive) && negative >= 0 && positive >= 0;
    }
    inline Boxes make_boxes(const Pool &p, Kernel kernel, double tau, double margin) {
      need(p.dim > 1, "pool dimension");
      Boxes b;
      const size_t n = p.n_q;
      b.center.resize(n);
      b.negative.assign(n, kNaN);
      b.positive.assign(n, kNaN);
      b.lower.assign(n, kNaN);
      b.upper.assign(n, kNaN);
      const bool model = kernel == Kernel::DistanceBox;
      for (size_t i = 0; i < n; ++i) {
        const Operand &o = p.op[i];
        b.center[i] = o.score;
        const bool ok =
            model ? model_box(o, tau, margin, int(p.dim), b.negative[i], b.positive[i]) : std::isfinite(o.score);
        if (!ok) {
          b.feature_valid = false;
          continue;
        }
        if (model && !interval(b.center[i], b.negative[i], b.positive[i], b.lower[i], b.upper[i]))
          b.feature_valid = false;
      }
      return b;
    }

    inline Outcome run_kernel(const Config &cfg, const Pool &p, const Boxes &b, const Observe &callback) {
      const size_t n = p.n_q;
      if (cfg.kernel == Kernel::DistanceBox) {
        Input x;
        x.ids = p.ids;
        x.center = b.center;
        x.negative = b.negative;
        x.positive = b.positive;
        x.feature_valid = b.feature_valid;
        return State(x).run(callback);
      }
      std::vector<double> s(n);
      for (size_t i = 0; i < n; ++i)
        s[i] = std::isfinite(b.center[i]) ? b.center[i] : kInf;
      const auto order = ranking(s, p.ids);
      const size_t depth = std::min(n, cfg.prefix);
      need(depth >= kTopK, "fixed depth below 10");
      Outcome o;
      std::vector<double> exact(n, kNaN);
      for (size_t r = 0; r < depth; ++r) {
        const size_t i = order[r];
        const double d = callback(i, p.ids[i]);
        need(std::isfinite(d), "nonfinite prefix distance");
        exact[i] = d;
        ++o.reads;
      }
      std::vector<size_t> top(order.begin(), order.begin() + depth);
      std::sort(top.begin(), top.end(), [&](size_t a, size_t c) {
        return exact[a] < exact[c] || (exact[a] == exact[c] && p.ids[a] < p.ids[c]);
      });
      top.resize(kTopK);
      o.top = top;
      return o;
    }

  }  // namespace resolver
}  // namespace pipeann
