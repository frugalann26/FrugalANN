#pragma once
#include <omp.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "common.h"
#ifdef PIPEANN_PHASES
#include "utils/phases.h"
#endif

namespace insert {

  inline std::string proc_text(const char *path) {
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
  }
  inline uint64_t field(const std::string &text, const char *key) {
    const size_t p = text.find(key);
    if (p == std::string::npos)
      return 0;
    return std::strtoull(text.c_str() + p + std::strlen(key), nullptr, 10);
  }
  inline uint64_t process_rss_kb() {
    return field(proc_text("/proc/self/status"), "VmRSS:");
  }

  class Barrier {
   public:
    explicit Barrier(size_t n) : n_(n) {
    }
    void wait() {
      std::unique_lock<std::mutex> lk(mu_);
      const uint64_t gen = gen_;
      if (++count_ == n_) {
        count_ = 0;
        ++gen_;
        cv_.notify_all();
        return;
      }
      cv_.wait(lk, [&] { return gen != gen_; });
    }

   private:
    std::mutex mu_;
    std::condition_variable cv_;
    size_t n_, count_ = 0;
    uint64_t gen_ = 0;
  };

  class WorkerPool {
   public:
    using ItemFn = std::function<void(uint32_t, uint64_t)>;
    using ThreadFn = std::function<void(uint32_t)>;
    WorkerPool(uint32_t n, ThreadFn init, ThreadFn fini)
        : n_(n), init_(std::move(init)), fini_(std::move(fini)), std_(n + 1) {
      need(n >= 1, "worker pool size");
      for (uint32_t w = 0; w < n; ++w)
        std_.threads.emplace_back([this, w] { worker(w, std_); });
    }
    ~WorkerPool() {
      quit_ = true;
      std_.start.wait();
      for (auto &t : std_.threads)
        t.join();
      if (omp_) {
        omp_->start.wait();
        omp_->threads[0].join();
      }
    }
    WorkerPool(const WorkerPool &) = delete;
    WorkerPool &operator=(const WorkerPool &) = delete;
    uint32_t size() const {
      return n_;
    }
    void parallel_for(uint64_t n, const ItemFn &fn, const std::atomic<bool> *stop = nullptr, bool omp_team = false) {
      if (omp_team && !omp_) {
        omp_ = std::make_unique<Set>(n_ + 1);
        omp_->threads.emplace_back([this] {
          omp_set_dynamic(0);
#pragma omp parallel num_threads(int(n_))
          {
            if (omp_get_num_threads() != int(n_)) {
              std::fprintf(stderr, "insert: OpenMP team of %d instead of %u\n", omp_get_num_threads(), n_);
              std::abort();
            }
            worker(uint32_t(omp_get_thread_num()), *omp_);
          }
        });
      }
      Set &set = omp_team ? *omp_ : std_;
      job_ = &fn;
      job_n_ = n;
      stop_ = stop;
      cursor_ = 0;
      set.start.wait();
      set.finish.wait();
      job_ = nullptr;
      stop_ = nullptr;
      std::lock_guard<std::mutex> lk(emu_);
      if (!error_.empty()) {
        const std::string e = error_;
        error_.clear();
        throw std::runtime_error(e);
      }
    }

   private:
    struct Set {
      Barrier start, finish;
      std::vector<std::thread> threads;
      explicit Set(size_t parties) : start(parties), finish(parties) {
      }
    };
    void worker(uint32_t w, Set &set) {
      try {
        if (init_)
          init_(w);
      } catch (const std::exception &e) {
        record(e.what());
      }
      while (true) {
        set.start.wait();
        if (quit_)
          break;
        uint64_t i;
        while ((stop_ == nullptr || !stop_->load()) && (i = cursor_.fetch_add(1)) < job_n_) {
          try {
            (*job_)(w, i);
          } catch (const std::exception &e) {
            record(e.what());
          }
        }
        set.finish.wait();
      }
      try {
        if (fini_)
          fini_(w);
      } catch (const std::exception &e) {
        record(e.what());
      }
    }
    void record(const char *what) {
      std::lock_guard<std::mutex> lk(emu_);
      if (error_.empty())
        error_ = what;
    }
    uint32_t n_;
    ThreadFn init_, fini_;
    Set std_;
    std::unique_ptr<Set> omp_;
    bool quit_ = false;
    const ItemFn *job_ = nullptr;
    uint64_t job_n_ = 0;
    const std::atomic<bool> *stop_ = nullptr;
    std::atomic<uint64_t> cursor_{0};
    std::mutex emu_;
    std::string error_;
  };

  struct InsertRec {
    uint64_t row;
    uint32_t id;
    uint32_t thread;
    double start_us, latency_us;
  };
  static_assert(sizeof(InsertRec) == 32, "InsertRec layout");

  struct QueryRec {
    uint32_t row, worker;
    double start_us, latency_us;
    uint64_t count_start;
    uint32_t nret;
    uint32_t fail;
    uint32_t ret[10];
  };
  struct Window {
    uint64_t sequence = 0, step = 0, L = 0, n_before = 0, n_after = 0, rss_kb = 0;
    double start_us = 0, end_us = 0;
    std::vector<QueryRec> queries;
  };
  struct SearchOut {
    uint32_t nret = 0;
    uint32_t ids[10] = {0};
    bool fail = false;
  };

  // a window is one pass over the query rows, then a gap
  inline std::vector<Window> run_windows(WorkerPool &pool, const std::vector<uint32_t> &rows, uint64_t L,
                                         uint32_t gap_ms, uint64_t step, uint64_t first_sequence,
                                         const std::atomic<bool> &stop,
                                         const std::function<SearchOut(uint32_t, uint32_t)> &search,
                                         const std::function<uint64_t()> &count, Clock::time_point t0) {
    std::vector<Window> windows;
    std::vector<std::vector<QueryRec>> per(pool.size());
    uint64_t seq = first_sequence;
    while (!stop.load()) {
      Window win;
      win.sequence = seq++;
      win.step = step;
      win.L = L;
      win.n_before = count();
      for (auto &p : per)
        p.clear();
      win.start_us = us_since(t0, Clock::now());
      const WorkerPool::ItemFn fn = [&](uint32_t w, uint64_t i) {
        QueryRec q{};
        q.row = rows[i];
        q.worker = w;
        q.count_start = count();
        const auto a = Clock::now();
        const SearchOut o = search(w, q.row);
        const auto b = Clock::now();
        q.start_us = us_since(t0, a);
        q.latency_us = us_since(a, b);
        q.nret = o.nret;
        q.fail = o.fail ? 1 : 0;
        for (uint32_t k = 0; k < 10; ++k)
          q.ret[k] = k < o.nret ? o.ids[k] : 0xffffffffu;
        per[w].push_back(q);
      };
      pool.parallel_for(rows.size(), fn, &stop, true);
      win.end_us = us_since(t0, Clock::now());
      win.n_after = count();
      win.rss_kb = process_rss_kb();
      for (auto &p : per)
        win.queries.insert(win.queries.end(), p.begin(), p.end());
      if (!win.queries.empty())
        windows.push_back(std::move(win));
      for (uint32_t slept = 0; slept < gap_ms && !stop.load(); slept += 10)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return windows;
  }

  inline void append_windows(const std::string &dir, const std::vector<Window> &windows) {
    const std::string lat = dir + "/query_latency.bin", det = dir + "/query_results.bin", tsv = dir + "/windows.tsv";
    const bool fresh = ::access(lat.c_str(), F_OK) != 0;
    std::ofstream a(lat, std::ios::binary | std::ios::app), b(det, std::ios::binary | std::ios::app),
        t(tsv, std::ios::app);
    if (fresh) {
      a.write("PGLAT001", 8);
      t << "window\tstep\tstart_us\tend_us\tcount_start\tcount_end\tqueries\trss_kb\n";
    }
    for (const Window &w : windows) {
      t << w.sequence << '\t' << w.step << '\t' << uint64_t(w.start_us) << '\t' << uint64_t(w.end_us) << '\t'
        << w.n_before << '\t' << w.n_after << '\t' << w.queries.size() << '\t' << w.rss_kb << '\n';
      const uint64_t h[6] = {w.sequence, w.step, w.L, w.n_before, w.n_after, uint64_t(w.queries.size())};
      a.write(reinterpret_cast<const char *>(h), sizeof h);
      a.write(reinterpret_cast<const char *>(&w.start_us), 8);
      a.write(reinterpret_cast<const char *>(&w.end_us), 8);
      for (const QueryRec &q : w.queries) {
        const double ms = q.latency_us / 1000.0;
        a.write(reinterpret_cast<const char *>(&ms), 8);
      }
      const uint64_t g[2] = {w.sequence, uint64_t(w.queries.size())};
      b.write(reinterpret_cast<const char *>(g), sizeof g);
      b.write(reinterpret_cast<const char *>(w.queries.data()), std::streamsize(w.queries.size() * sizeof(QueryRec)));
    }
    need(a.good() && b.good() && t.good(), "write windows");
  }
  inline void append_inserts(const std::string &dir, const std::vector<InsertRec> &recs) {
    std::ofstream f(dir + "/inserts.bin", std::ios::binary | std::ios::app);
    f.write(reinterpret_cast<const char *>(recs.data()), std::streamsize(recs.size() * sizeof(InsertRec)));
    need(f.good(), "write inserts");
  }

  struct ProcIo {
    uint64_t read_bytes = 0, write_bytes = 0;
  };
  inline ProcIo proc_io() {
    const std::string io = proc_text("/proc/self/io");
    return ProcIo{field(io, "read_bytes: "), field(io, "write_bytes: ")};
  }

  inline double settle(const std::string &device, uint32_t stable_ms = 2000, uint32_t max_ms = 10000) {
    const auto a = Clock::now();
    uint64_t last = disk_stat(device).sectors_written;
    auto since = Clock::now();
    while (true) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      const uint64_t now = disk_stat(device).sectors_written;
      if (now != last) {
        last = now;
        since = Clock::now();
      }
      if (std::chrono::duration<double, std::milli>(Clock::now() - since).count() >= stable_ms)
        break;
      if (std::chrono::duration<double, std::milli>(Clock::now() - a).count() >= max_ms)
        break;
    }
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
  }

  // a loader thread reads the next chunk while the pool inserts this one
  class InsertRunner {
   public:
    using Fn = std::function<uint32_t(const float *, uint64_t, uint32_t)>;
    InsertRunner(const RowSource &src, WorkerPool &pool, Clock::time_point t0, const std::string &out)
        : src_(src), pool_(pool), t0_(t0), out_(out) {
      for (auto &b : buf_)
        b.resize(size_t(kChunk) * src.dim);
    }

    std::vector<InsertRec> run(uint64_t begin, uint64_t end, const Fn &insert) {
      std::vector<std::vector<InsertRec>> per(pool_.size());
#ifdef PIPEANN_PHASES
      const uint64_t step = ++steps_;
      struct ThreadTime {
        double wall_us = 0;
        uint64_t inserts = 0;
        char pad[48];
      };
      std::vector<ThreadTime> tt(pool_.size());
#endif
      const uint64_t nchunks = end > begin ? (end - begin + kChunk - 1) / kChunk : 0;
      std::vector<uint8_t> loaded(nchunks, 0), released(nchunks, 0);
      std::mutex mu;
      std::condition_variable cv;
      std::string load_error;
      std::atomic<bool> abort{false};
      std::thread loader([&] {
        try {
          for (uint64_t k = 0; k < nchunks; ++k) {
            if (k >= 2) {
              std::unique_lock<std::mutex> lk(mu);
              cv.wait(lk, [&] { return released[k - 2] != 0; });
            }
            if (abort.load())
              break;
            const uint64_t first = begin + k * kChunk, rows = std::min<uint64_t>(kChunk, end - first);
            src_.read(first, rows, buf_[k % 2].data());
            {
              std::lock_guard<std::mutex> lk(mu);
              loaded[k] = 1;
            }
            cv.notify_all();
          }
        } catch (const std::exception &e) {
          std::lock_guard<std::mutex> lk(mu);
          load_error = e.what();
          for (auto &l : loaded)
            if (!l)
              l = 2;
          cv.notify_all();
        }
      });
      std::string error;
      for (uint64_t k = 0; k < nchunks; ++k) {
        {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return loaded[k] != 0; });
          if (loaded[k] == 2) {
            error = "loader: " + load_error;
            break;
          }
        }
        const float *base = buf_[k % 2].data();
        const uint64_t first = begin + k * kChunk, rows = std::min<uint64_t>(kChunk, end - first);
        const WorkerPool::ItemFn fn = [&](uint32_t w, uint64_t i) {
          const auto a = Clock::now();
          const uint32_t id = insert(base + size_t(i) * src_.dim, first + i, w);
          const auto b = Clock::now();
          per[w].push_back(InsertRec{first + i, id, w, us_since(t0_, a), us_since(a, b)});
#ifdef PIPEANN_PHASES
          tt[w].wall_us += us_since(a, b);
          ++tt[w].inserts;
#endif
        };
        try {
          pool_.parallel_for(rows, fn, nullptr, true);
        } catch (const std::exception &e) {
          error = e.what();
        }
        {
          std::lock_guard<std::mutex> lk(mu);
          released[k] = 1;
        }
        cv.notify_all();
        if (!error.empty())
          break;
      }
      if (!error.empty())
        abort = true;
      {
        std::lock_guard<std::mutex> lk(mu);
        for (auto &r : released)
          r = 1;
      }
      cv.notify_all();
      loader.join();
      need(error.empty(), "insert failed: " + error);
      need(load_error.empty(), "loader: " + load_error);
#ifdef PIPEANN_PHASES
      {
        const bool fresh = ::access((out_ + "/threads.tsv").c_str(), F_OK) != 0;
        std::ofstream t(out_ + "/threads.tsv", std::ios::app), p(out_ + "/phases.jsonl", std::ios::app);
        if (fresh)
          t << "step\tworker\tinserts\twall_us\n";
        for (size_t w = 0; w < tt.size(); ++w)
          if (tt[w].inserts)
            t << step << '\t' << w << '\t' << tt[w].inserts << '\t' << uint64_t(tt[w].wall_us) << '\n';
        p << "{\"step\":" << step << ",\"rows\":" << (end - begin) << ",\"engine_totals\":" << pipeann::phases::json()
          << "}\n";
        need(t.good() && p.good(), "write threads.tsv and phases.jsonl");
      }
#endif
      std::vector<InsertRec> all;
      for (auto &q : per)
        all.insert(all.end(), q.begin(), q.end());
      return all;
    }

   private:
    static constexpr uint64_t kChunk = 65536;
    const RowSource &src_;
    WorkerPool &pool_;
    Clock::time_point t0_;
    std::string out_;
#ifdef PIPEANN_PHASES
    uint64_t steps_ = 0;
#endif
    std::vector<float> buf_[2];
  };
}  // namespace insert
