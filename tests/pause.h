#pragma once
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace insert {
  namespace pause {
    struct Options {
      std::string dir;
      std::set<uint64_t> steps;
      double idle_s = 7200;
      bool at(uint64_t step) const {
        return !dir.empty() && steps.count(step) != 0;
      }
    };

    inline std::set<uint64_t> parse_steps(const std::string &list) {
      std::set<uint64_t> out;
      std::stringstream all(list);
      std::string item;
      while (std::getline(all, item, ',')) {
        if (item.empty())
          continue;
        size_t used = 0;
        const unsigned long long v = std::stoull(item, &used);
        if (used != item.size() || v == 0)
          throw std::runtime_error("--pause-steps entry " + item);
        out.insert(uint64_t(v));
      }
      return out;
    }

    inline std::string fixed3(double v) {
      char b[64];
      std::snprintf(b, sizeof b, "%.3f", v);
      return b;
    }

    inline void write_whole(const std::string &path, const std::string &text) {
      const std::string tmp = path + ".partial";
      {
        std::ofstream o(tmp, std::ios::trunc);
        o << text;
        o.flush();
        if (!o)
          throw std::runtime_error("pause: write " + tmp);
      }
      if (std::rename(tmp.c_str(), path.c_str()) != 0)
        throw std::runtime_error("pause: rename " + tmp + ": " + std::strerror(errno));
    }

    inline bool read_whole(const std::string &path, std::string &out) {
      std::ifstream i(path);
      if (!i)
        return false;
      std::stringstream s;
      s << i.rdbuf();
      out = s.str();
      return true;
    }

    // Writes k<step>/PAUSED, then answers each cmd-<n> (eval L DIR, or resume) with a done-<n>.
    template<typename Eval, typename Now>
    inline void serve(const Options &o, uint64_t step, uint64_t count, Eval &&eval, Now &&now_us) {
      const std::string d = o.dir + "/k" + std::to_string(step);
      if (::mkdir(d.c_str(), 0775) != 0)
        throw std::runtime_error("pause: mkdir " + d + ": " + std::strerror(errno));
      const double paused_us = now_us();
      write_whole(d + "/PAUSED", "step=" + std::to_string(step) + " count=" + std::to_string(count) +
                                     " t_us=" + fixed3(paused_us) + "\n");
      const double idle = o.idle_s;
      for (uint64_t n = 1;; ++n) {
        const std::string cmd = d + "/cmd-" + std::to_string(n), done = d + "/done-" + std::to_string(n);
        std::string text;
        const auto since = std::chrono::steady_clock::now();
        while (!read_whole(cmd, text)) {
          if (std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count() > idle)
            throw std::runtime_error("pause: no command " + cmd + " within " + fixed3(idle) + " s");
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        std::istringstream is(text);
        std::string op;
        is >> op;
        std::ostringstream line;
        line << "n=" << n << " op=" << (op.empty() ? std::string("none") : op);
        if (op == "eval") {
          long long L = 0;
          std::string out, extra;
          is >> L >> out;
          const bool ok = !is.fail() && L > 0 && !out.empty() && !(is >> extra);
          if (!ok) {
            line << " status=ERROR reason=malformed_eval";
            write_whole(done, line.str() + "\n");
            continue;
          }
          const double t0 = now_us();
          const double wall = eval(uint32_t(L), out);
          const double t1 = now_us();
          line << " L=" << L << " status=OK wall_s=" << fixed3(wall) << " t0_us=" << fixed3(t0)
               << " t1_us=" << fixed3(t1);
          write_whole(done, line.str() + "\n");
        } else if (op == "resume") {
          const double t = now_us();
          line << " status=OK t_us=" << fixed3(t) << " paused_us=" << fixed3(paused_us);
          write_whole(done, line.str() + "\n");
          return;
        } else {
          line << " status=ERROR reason=unknown_op";
          write_whole(done, line.str() + "\n");
        }
      }
    }
  }  // namespace pause
}  // namespace insert
