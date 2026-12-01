#pragma once
#include <x86intrin.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>

namespace pipeann {
  namespace phases {
    enum Phase : int { RAW_READ, N_PHASES };
    inline const char *const kNames[] = {"raw_read"};
    static_assert(sizeof(kNames) / sizeof(kNames[0]) == N_PHASES, "a name per phase");
    enum Count : int { C_INSERTS, C_RAW_BYTES, C_SEARCH_BYTES, C_REREAD_BYTES, N_COUNTS };
    inline const char *const kCountNames[] = {"inserts", "raw_read_bytes", "search_dev_bytes", "reread_dev_bytes"};
    static_assert(sizeof(kCountNames) / sizeof(kCountNames[0]) == N_COUNTS, "a name per count");

    inline uint64_t tsc() {
      return __rdtsc();
    }

    struct Calibration {
      std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
      uint64_t c0 = tsc();
      double ns_per_tick() const {
        const double ns =
            double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        const double ticks = double(tsc() - c0);
        return ticks > 0 ? ns / ticks : 0.0;
      }
    };
    inline Calibration g_cal;

    inline std::atomic<uint64_t> g_ticks[N_PHASES];
    inline std::atomic<uint64_t> g_counts[N_COUNTS];

    struct Local {
      uint64_t ticks[N_PHASES] = {};
      uint64_t counts[N_COUNTS] = {};
    };
    inline thread_local Local tl;

    inline void add(Phase p, uint64_t ticks) {
      tl.ticks[p] += ticks;
    }
    inline void count(Count c, uint64_t n = 1) {
      tl.counts[c] += n;
    }
    inline void flush() {
      for (int p = 0; p < N_PHASES; ++p)
        if (tl.ticks[p]) {
          g_ticks[p].fetch_add(tl.ticks[p], std::memory_order_relaxed);
          tl.ticks[p] = 0;
        }
      for (int c = 0; c < N_COUNTS; ++c)
        if (tl.counts[c]) {
          g_counts[c].fetch_add(tl.counts[c], std::memory_order_relaxed);
          tl.counts[c] = 0;
        }
    }
    inline void insert_done() {
      ++tl.counts[C_INSERTS];
      flush();
    }

    inline std::string json() {
      const double k = g_cal.ns_per_tick();
      std::ostringstream s;
      s << "{\"probe\":\"phases 2\",\"inserts\":" << g_counts[C_INSERTS].load() << ",\"ns_per_tick\":" << k
        << ",\"ns\":{";
      for (int p = 0; p < N_PHASES; ++p)
        s << (p ? "," : "") << '"' << kNames[p] << "\":" << uint64_t(double(g_ticks[p].load()) * k);
      s << "},\"counts\":{";
      for (int c = 0; c < N_COUNTS; ++c)
        s << (c ? "," : "") << '"' << kCountNames[c] << "\":" << g_counts[c].load();
      s << "}}";
      return s.str();
    }
  }  // namespace phases
}  // namespace pipeann
