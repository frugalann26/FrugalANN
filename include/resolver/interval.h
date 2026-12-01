#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

namespace pipeann {
  namespace resolver {

    struct Interval {
      double lower = std::numeric_limits<double>::quiet_NaN();
      double upper = std::numeric_limits<double>::quiet_NaN();
      bool ok = false;
    };

    struct HalfWidths {
      double negative = 0.0;
      double positive = 0.0;
    };

    // cosines c allowed by the error model |h - c| <= a sqrt(1 - c^2), as squared distances (law of cosines)
    __attribute__((noinline)) inline Interval endpoints(double rho2, double s2, double beta, double dot, double w2,
                                                        double tau, int dim) {
      Interval out;
      if (!std::isfinite(rho2) || !std::isfinite(s2) || !std::isfinite(beta) || !std::isfinite(dot) ||
          !std::isfinite(w2) || !std::isfinite(tau))
        return out;
      const double rho = std::sqrt(rho2), s = std::sqrt(s2);
      if (!(rho > 0 && s > 0 && beta < 0 && w2 > 0 && tau >= 0 && dim > 1))
        return out;
      const double alpha = -2 * rho / (beta * std::sqrt(w2));
      if (!(alpha > 0 && alpha <= 1))
        return out;
      const double quantile = tau / std::sqrt(double(dim - 1));
      const double a = std::sqrt(std::max(0.0, 1 - alpha * alpha)) / alpha * quantile;
      const double h = -beta * dot / (2 * rho * s);
      const double base = rho2 + s2, prod = 2 * rho * s;
      const double disc = 1 + a * a - h * h;
      if (!(disc >= 0))
        return out;
      const double root = a * std::sqrt(disc);
      const double cosine_upper = std::min(1.0, (h + root) / (1 + a * a));
      const double cosine_lower = std::max(-1.0, (h - root) / (1 + a * a));
      out.lower = std::max(0.0, base - prod * cosine_upper);
      out.upper = base - prod * cosine_lower;
      out.ok = std::isfinite(out.lower) && std::isfinite(out.upper) && out.lower <= out.upper;
      return out;
    }

    __attribute__((noinline)) inline HalfWidths half_widths(double center, const Interval &iv) {
      HalfWidths w;
      w.positive = center - iv.lower;
      w.negative = iv.upper - center;
      return w;
    }

  }  // namespace resolver
}  // namespace pipeann
