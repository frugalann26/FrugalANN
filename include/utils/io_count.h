#pragma once
#ifndef USE_URING
#error "PIPEANN_IO_COUNT counts the io_uring engine (IO_ENGINE=uring)"
#endif
#include <atomic>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace pipeann {
  namespace ioc {
    enum Origin : uint8_t { Other, Insert, Query, kOrigins };
    enum Dir : uint8_t { Read, Write, kDirs };
    // requests and submit_bytes count at submission, done and bytes at completion (failed: a result below 0)
    enum Field : uint8_t {
      REQUESTS,
      SUBMIT_BYTES,
      DONE,
      BYTES,
      FAILED,
      VEC_REQUESTS,
      VEC_BYTES,
      CODE_REQUESTS,
      CODE_BYTES,
      HITS,
      kFields
    };
    inline const char *const kOriginName[kOrigins] = {"other", "insert", "query"};
    inline const char *const kDirName[kDirs] = {"read", "write"};
    inline const char *const kFieldName[kFields] = {"requests",   "submit_bytes", "done",      "bytes",
                                                    "failed",     "vec_requests", "vec_bytes", "code_requests",
                                                    "code_bytes", "hits"};

    struct Counts {
      uint64_t v[kOrigins][kDirs][kFields] = {};
    };

    struct Block {
      std::atomic<uint64_t> v[kOrigins][kDirs][kFields] = {};
    };

    struct Registry {
      std::mutex mu;
      std::vector<Block *> blocks;
      std::atomic<int> vec_fd{-1};
    };
    inline Registry &reg() {
      static Registry r;
      return r;
    }

    struct Tls {
      Block *block = nullptr;
      uint8_t origin = Other;
    };
    inline Tls &tls() {
      thread_local Tls t;
      return t;
    }

    inline void add(uint8_t d, uint8_t f, uint64_t x) {
      Tls &t = tls();
      if (t.block == nullptr) {
        t.block = new Block();
        std::lock_guard<std::mutex> lk(reg().mu);
        reg().blocks.push_back(t.block);
      }
      std::atomic<uint64_t> &c = t.block->v[t.origin][d][f];
      c.store(c.load(std::memory_order_relaxed) + x, std::memory_order_relaxed);
    }

    enum Kind : uint8_t { Index, Vec, Code };
    inline void set_vec_fd(int fd) {
      reg().vec_fd = fd;
    }
    inline Kind kind_of(int fd) {
      return fd >= 0 && fd == reg().vec_fd ? Vec : Index;
    }

    inline void submitted(Kind k, uint64_t len, bool write) {
      const uint8_t d = write ? Write : Read;
      add(d, REQUESTS, 1);
      add(d, SUBMIT_BYTES, len);
      if (k != Index)
        add(d, k == Vec ? VEC_REQUESTS : CODE_REQUESTS, 1);
    }

    inline void completed(Kind k, int64_t res, bool write) {
      const uint8_t d = write ? Write : Read;
      if (res < 0) {
        add(d, FAILED, 1);
        return;
      }
      add(d, DONE, 1);
      add(d, BYTES, uint64_t(res));
      if (k != Index)
        add(d, k == Vec ? VEC_BYTES : CODE_BYTES, uint64_t(res));
    }

    inline void read(Kind k, uint64_t len, int64_t res) {
      submitted(k, len, false);
      completed(k, res, false);
    }

    inline void hit() {
      add(Read, HITS, 1);
    }

    class Scope {
     public:
      explicit Scope(uint8_t o) : prev_(tls().origin) {
        tls().origin = o;
      }
      ~Scope() {
        tls().origin = prev_;
      }
      Scope(const Scope &) = delete;
      Scope &operator=(const Scope &) = delete;

     private:
      uint8_t prev_;
    };

    inline uint8_t origin() {
      return tls().origin;
    }

    inline Counts snapshot() {
      Counts s;
      std::lock_guard<std::mutex> lk(reg().mu);
      for (const Block *b : reg().blocks)
        for (int o = 0; o < kOrigins; ++o)
          for (int d = 0; d < kDirs; ++d)
            for (int f = 0; f < kFields; ++f)
              s.v[o][d][f] += b->v[o][d][f].load(std::memory_order_relaxed);
      return s;
    }

    template<typename Fn>
    inline void each(Fn fn) {
      for (uint8_t o : {Insert, Query, Other})
        for (uint8_t d = 0; d < kDirs; ++d)
          for (uint8_t f = 0; f < kFields; ++f)
            fn(o, d, f, std::string(kOriginName[o]) + '_' + kDirName[d] + '_' + kFieldName[f]);
    }

    class Log {
     public:
      explicit Log(const std::string &path) : tsv_(path) {
        tsv_ << "phase\tindex";
        each([&](uint8_t, uint8_t, uint8_t, const std::string &name) { tsv_ << '\t' << name; });
        tsv_ << '\n';
      }
      void row(const char *phase, uint64_t index, const Counts &from) {
        const Counts now = snapshot();
        tsv_ << phase << '\t' << index;
        each([&](uint8_t o, uint8_t d, uint8_t f, const std::string &) {
          tsv_ << '\t' << now.v[o][d][f] - from.v[o][d][f];
        });
        tsv_ << std::endl;
      }
      bool good() const {
        return tsv_.good();
      }

     private:
      std::ofstream tsv_;
    };

    inline bool write_window(const std::string &path, const Counts &from, uint64_t queries) {
      const Counts now = snapshot();
      std::ofstream out(path);
      out << "{\"schema\":\"io-query 1\",\"queries\":" << queries;
      each([&](uint8_t o, uint8_t d, uint8_t f, const std::string &name) {
        out << ",\"" << name << "\":" << now.v[o][d][f] - from.v[o][d][f];
      });
      out << "}\n";
      return out.good();
    }
  }  // namespace ioc
}  // namespace pipeann
