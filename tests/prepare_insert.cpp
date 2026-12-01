#include "common.h"

#include <iostream>
#include <limits>

namespace {
  constexpr uint64_t PAGE = pipeann::fold::kPage;

  uint32_t dim_arg(const Args &a) {
    const uint64_t d = a.u("--dim", pipeann::fold::kDim);
    need(d >= 2 && d <= pipeann::fold::kMaxDim, "--dim outside [2, 65536]");
    return uint32_t(d);
  }

  int rows_bin(const Args &a) {
    const uint32_t D = dim_arg(a);
    const RowSource src(a.req("--source"), a.u("--header", PAGE), D);
    const uint64_t b = a.u("--begin", 0), n = a.u("--count", 0);
    need(n >= 1 && b + n <= src.rows(), "rows range");
    File out(a.req("--out"), O_CREAT | O_TRUNC | O_WRONLY), tags(a.req("--tags"), O_CREAT | O_TRUNC | O_WRONLY);
    const int32_t hdr[2] = {int32_t(n), int32_t(D)};
    out.write(0, hdr, 8);
    std::vector<float> buf(size_t(1024) * D);
    for (uint64_t i = 0; i < n; i += 1024) {
      const uint64_t c = std::min<uint64_t>(1024, n - i);
      src.read(b + i, c, buf.data());
      out.write(8 + i * D * 4, buf.data(), c * D * 4);
    }
    const int32_t th[2] = {int32_t(n), 1};
    tags.write(0, th, 8);
    std::vector<uint32_t> ids(n);
    for (uint64_t i = 0; i < n; ++i)
      ids[i] = uint32_t(b + i);
    tags.write(8, ids.data(), n * 4);
    std::cout << "ROWS_BIN rows=" << n << "\n";
    return 0;
  }

  using Item = std::pair<double, uint32_t>;
  double l2(const float *a, const float *b, uint32_t d) {
    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t k = 0; k < d; k += 8)
      for (int j = 0; j < 8; ++j) {
        const double t = double(a[k + j]) - double(b[k + j]);
        acc[j] += t * t;
      }
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
  }

  // Exact, since a point outside a prefix's top 10 trails 10 points of that prefix in (distance, id) order.
  int gt(const Args &a) {
    const uint32_t D = dim_arg(a);
    need(D % 8 == 0, "--dim not divisible by 8");
    const RowSource src(a.req("--source"), a.u("--header", PAGE), D), qs(a.req("--queries"), 8, D);
    const uint64_t nq = qs.rows(), K = 10, base = a.u("--base", 0), step = a.u("--step", 0), steps = a.u("--steps", 1),
                   chunk = a.u("--chunk-rows", 131072), end = base + step * steps;
    const std::string in = a.req("--gt"), out = a.req("--out");
    need(nq >= 1 && step >= 1 && steps >= 1 && chunk >= 1 && end <= src.rows() && end <= 0xffffffffULL,
         "--step, --steps, --chunk-rows or the rows of --source");
    need((in == "none") == (base == 0), "--gt none goes with --base 0, and only it");
    std::vector<float> q(nq * D);
    qs.read(0, nq, q.data());
    std::vector<std::vector<Item>> lists(nq);
    if (in != "none") {
      const File g(in);
      int32_t h[2];
      g.read(0, h, 8);
      need(uint64_t(h[0]) == nq && uint64_t(h[1]) == K && g.bytes == 8 + nq * K * 8,
           in + ": not 10 neighbors per query");
      std::vector<uint32_t> ids(nq * K), rows;
      std::vector<float> dist(nq * K);
      g.read(8, ids.data(), ids.size() * 4);
      g.read(8 + ids.size() * 4, dist.data(), dist.size() * 4);
      rows = ids;
      std::sort(rows.begin(), rows.end());
      rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
      need(rows.back() < base, in + " holds a point outside [0, --base)");
      std::vector<float> x(rows.size() * D);
#pragma omp parallel for schedule(dynamic, 64)
      for (int64_t i = 0; i < int64_t(rows.size()); ++i)
        src.read(rows[size_t(i)], 1, x.data() + size_t(i) * D);
      uint64_t unordered = 0;
      double rel = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : unordered) reduction(max : rel)
      for (int64_t i = 0; i < int64_t(nq); ++i) {
        auto &L = lists[size_t(i)];
        for (uint64_t j = 0; j < K; ++j) {
          const uint32_t id = ids[size_t(i) * K + j];
          const size_t at = size_t(std::lower_bound(rows.begin(), rows.end(), id) - rows.begin());
          L.emplace_back(l2(q.data() + size_t(i) * D, x.data() + at * D, D), id);
          const double ref = dist[size_t(i) * K + j];
          if (ref > 0)
            rel = std::max(rel, std::fabs(L.back().first - ref) / ref);
          if (j > 0 && L[j - 1].first > L[j].first * (1 + 1e-6))
            ++unordered;
        }
        std::sort(L.begin(), L.end());
      }
      need(unordered == 0 && rel < 1e-5, in + " is not the top 10 of [0, --base) of --source for --queries");
    }
    const Item none(std::numeric_limits<double>::infinity(), std::numeric_limits<uint32_t>::max());
    auto worst = [&](const std::vector<Item> &L) {
      return L.size() < K ? none : *std::max_element(L.begin(), L.end());
    };
    std::vector<float> x(chunk * D);
    for (uint64_t s = 1; s <= steps; ++s) {
      const uint64_t last = base + s * step;
      for (uint64_t c0 = last - step; c0 < last; c0 += chunk) {
        const uint64_t cn = std::min(chunk, last - c0);
        src.read(c0, cn, x.data());
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t q0 = 0; q0 < int64_t(nq); q0 += 16) {
          const uint64_t q1 = std::min<uint64_t>(nq, uint64_t(q0) + 16);
          std::vector<Item> w(q1 - uint64_t(q0));
          for (uint64_t i = uint64_t(q0); i < q1; ++i)
            w[i - uint64_t(q0)] = worst(lists[i]);
          for (uint64_t r = 0; r < cn; ++r)
            for (uint64_t i = uint64_t(q0); i < q1; ++i) {
              const Item c(l2(q.data() + i * D, x.data() + r * D, D), uint32_t(c0 + r));
              if (c < w[i - uint64_t(q0)]) {
                auto &L = lists[i];
                if (L.size() < K)
                  L.push_back(c);
                else
                  *std::max_element(L.begin(), L.end()) = c;
                w[i - uint64_t(q0)] = worst(L);
              }
            }
        }
      }
      std::vector<uint32_t> ids(nq * K);
      std::vector<float> dist(nq * K);
      for (uint64_t i = 0; i < nq; ++i) {
        auto &L = lists[i];
        need(L.size() == K, "a prefix of fewer than 10 points");
        std::sort(L.begin(), L.end());
        for (uint64_t j = 0; j < K; ++j) {
          ids[i * K + j] = L[j].second;
          dist[i * K + j] = float(L[j].first);
        }
      }
      const std::string name = out + "/gt_" + std::to_string(last) + ".bin";
      File o(name, O_CREAT | O_EXCL | O_WRONLY);
      const int32_t h[2] = {int32_t(nq), int32_t(K)};
      o.write(0, h, 8);
      o.write(8, ids.data(), ids.size() * 4);
      o.write(8 + ids.size() * 4, dist.data(), dist.size() * 4);
      o.sync();
      std::cout << "GT prefix=" << last << " " << name << "\n";
    }
    return 0;
  }
}  // namespace

int main(int argc, char **argv) {
  try {
    need(argc >= 2, "usage: prepare_insert rows-bin|gt --option value ...");
    const std::string m = argv[1];
    const Args a(argc, argv);
    if (m == "rows-bin")
      return rows_bin(a);
    if (m == "gt")
      return gt(a);
    throw std::runtime_error("unknown mode " + m);
  } catch (const std::exception &e) {
    std::cerr << "prepare_insert: " << e.what() << '\n';
    return 1;
  }
}
