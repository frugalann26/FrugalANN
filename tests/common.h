#pragma once
#include <fcntl.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fold.h"
#include "utils/picojson.h"

inline void need(bool ok, const std::string &why) {
  if (!ok)
    throw std::runtime_error(why);
}
template<class T>
T get(const void *p) {
  T x;
  std::memcpy(&x, p, sizeof(x));
  return x;
}
template<class T>
void put(void *p, T x) {
  std::memcpy(p, &x, sizeof(x));
}
using Clock = std::chrono::steady_clock;
inline double us_since(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

struct File {
  int fd = -1;
  std::string path;
  uint64_t bytes = 0;
  explicit File(const std::string &p, int flags = O_RDONLY, mode_t mode = 0644) : path(p) {
    fd = ::open(p.c_str(), flags | O_CLOEXEC, mode);
    need(fd >= 0, "open " + p + ": " + std::strerror(errno));
    struct stat st {};
    need(::fstat(fd, &st) == 0 && S_ISREG(st.st_mode), "regular file " + p);
    bytes = uint64_t(st.st_size);
  }
  ~File() {
    if (fd >= 0)
      ::close(fd);
  }
  File(const File &) = delete;
  File &operator=(const File &) = delete;
  void read(uint64_t off, void *dst, size_t n) const {
    if (off > bytes || n > bytes - off)
      throw std::runtime_error("read beyond the end of " + path);
    size_t done = 0;
    while (done < n) {
      const ssize_t r = ::pread(fd, static_cast<char *>(dst) + done, n - done, off_t(off + done));
      if (r < 0 && errno == EINTR)
        continue;
      if (r <= 0)
        throw std::runtime_error("read " + path);
      done += size_t(r);
    }
  }
  void write(uint64_t off, const void *src, size_t n) {
    size_t done = 0;
    while (done < n) {
      const ssize_t r = ::pwrite(fd, static_cast<const char *>(src) + done, n - done, off_t(off + done));
      if (r < 0 && errno == EINTR)
        continue;
      if (r <= 0)
        throw std::runtime_error("write " + path);
      done += size_t(r);
    }
    bytes = std::max<uint64_t>(bytes, off + n);
  }
  void sync() const {
    need(::fsync(fd) == 0, "fsync " + path);
  }
};

inline void check_rows(const File &f, uint64_t header, uint32_t dim) {
  const uint64_t row = uint64_t(dim) * 4;
  need(f.bytes >= header && (f.bytes - header) % row == 0,
       f.path + " is not a " + std::to_string(header) + "-byte header and rows of " + std::to_string(dim) + " floats");
  if (header == 8) {
    int32_t h[2];
    f.read(0, h, 8);
    need(h[0] >= 0 && uint64_t(h[0]) == (f.bytes - 8) / row && h[1] == int32_t(dim),
         f.path + ": its header says " + std::to_string(h[0]) + " rows of " + std::to_string(h[1]) + " floats");
  }
}

struct RowSource {
  File file;
  uint64_t header;
  uint32_t dim;
  RowSource(const std::string &path, uint64_t header_bytes, uint32_t d) : file(path), header(header_bytes), dim(d) {
    check_rows(file, header, dim);
  }
  uint64_t rows() const {
    return file.bytes < header ? 0 : (file.bytes - header) / (uint64_t(dim) * 4);
  }
  void read(uint64_t first, uint64_t count, void *dst) const {
    file.read(header + first * dim * 4, dst, count * dim * 4);
  }
};

inline std::string read_text(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  need(bool(in), "open " + path);
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}
inline void write_text(const std::string &path, const std::string &text) {
  std::ofstream out(path, std::ios::binary);
  need(bool(out), "create " + path);
  out << text;
  out.close();
  need(!out.fail(), "write " + path);
}
inline std::string sha256(const std::string &m) {
  static const uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto rot = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  std::string s = m;
  s += char(0x80);
  s.append((120 - s.size() % 64) % 64, '\0');
  for (int i = 7; i >= 0; --i)
    s += char((uint64_t(m.size()) * 8) >> (8 * i));
  for (size_t c = 0; c < s.size(); c += 64) {
    uint32_t w[64], v[8];
    for (int i = 0; i < 16; ++i)
      w[i] = uint32_t(uint8_t(s[c + 4 * i])) << 24 | uint32_t(uint8_t(s[c + 4 * i + 1])) << 16 |
             uint32_t(uint8_t(s[c + 4 * i + 2])) << 8 | uint32_t(uint8_t(s[c + 4 * i + 3]));
    for (int i = 16; i < 64; ++i)
      w[i] = w[i - 16] + (rot(w[i - 15], 7) ^ rot(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] +
             (rot(w[i - 2], 17) ^ rot(w[i - 2], 19) ^ (w[i - 2] >> 10));
    std::copy(h, h + 8, v);
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 =
          v[7] + (rot(v[4], 6) ^ rot(v[4], 11) ^ rot(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
      const uint32_t t2 =
          (rot(v[0], 2) ^ rot(v[0], 13) ^ rot(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
      std::copy_backward(v, v + 7, v + 8);
      v[4] += t1;
      v[0] = t1 + t2;
    }
    for (int i = 0; i < 8; ++i)
      h[i] += v[i];
  }
  char out[65];
  for (int i = 0; i < 8; ++i)
    std::snprintf(out + 8 * i, 9, "%08x", h[i]);
  return std::string(out, 64);
}
inline std::string quote(const std::string &s) {
  return picojson::value(s).serialize();
}
inline std::string number(double v) {
  if (std::isnan(v))
    return "NaN";
  if (std::isinf(v))
    return v > 0 ? "Infinity" : "-Infinity";
  char b[32];
  std::snprintf(b, sizeof b, "%.17g", v);
  return b;
}

struct Args {
  std::map<std::string, std::string> a;
  Args(int argc, char **argv) {
    need(argc % 2 == 0, "options come in pairs");
    for (int i = 2; i + 1 < argc; i += 2)
      need(std::string(argv[i]).rfind("--", 0) == 0 && a.emplace(argv[i], argv[i + 1]).second,
           std::string("option ") + argv[i]);
  }
  bool has(const char *k) const {
    return a.count(k) != 0;
  }
  std::string str(const char *k, const std::string &d = "") const {
    return has(k) ? a.at(k) : d;
  }
  std::string req(const char *k) const {
    need(has(k), std::string("missing ") + k);
    return a.at(k);
  }
  uint64_t u(const char *k, uint64_t d) const {
    return has(k) ? std::stoull(a.at(k)) : d;
  }
  double f(const char *k, double d) const {
    return has(k) ? std::stod(a.at(k)) : d;
  }
  void allow(std::initializer_list<const char *> keys) const {
    for (const auto &kv : a)
      need(std::any_of(keys.begin(), keys.end(), [&](const char *k) { return kv.first == k; }),
           "unknown option " + kv.first + " for this mode");
  }
};

inline rusage usage_delta(const rusage &u0, const rusage &u1) {
  rusage d{};
  d.ru_utime.tv_sec = u1.ru_utime.tv_sec - u0.ru_utime.tv_sec;
  d.ru_utime.tv_usec = u1.ru_utime.tv_usec - u0.ru_utime.tv_usec;
  d.ru_stime.tv_sec = u1.ru_stime.tv_sec - u0.ru_stime.tv_sec;
  d.ru_stime.tv_usec = u1.ru_stime.tv_usec - u0.ru_stime.tv_usec;
  d.ru_maxrss = u1.ru_maxrss;
  return d;
}
inline double cpu_seconds(const rusage &r) {
  return double(r.ru_utime.tv_sec) + r.ru_utime.tv_usec / 1e6 + double(r.ru_stime.tv_sec) + r.ru_stime.tv_usec / 1e6;
}
inline bool pin(const std::vector<int> &cpus, int worker) {
  if (cpus.empty())
    return true;
  cpu_set_t m;
  CPU_ZERO(&m);
  CPU_SET(cpus[size_t(worker) % cpus.size()], &m);
  return sched_setaffinity(0, sizeof m, &m) == 0;
}

struct DiskStat {
  uint64_t reads = 0, sectors_read = 0, writes = 0, sectors_written = 0;
};
inline std::map<std::string, DiskStat> diskstats() {
  std::map<std::string, DiskStat> m;
  std::ifstream in("/proc/diskstats");
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line);
    unsigned major = 0, minor = 0;
    std::string name;
    uint64_t f[7] = {0};
    if (!(s >> major >> minor >> name))
      continue;
    for (auto &x : f)
      s >> x;
    if (s)
      m[name] = DiskStat{f[0], f[2], f[4], f[6]};
  }
  return m;
}
inline DiskStat disk_stat(const std::string &device) {
  const auto m = diskstats();
  const auto it = m.find(device);
  return it == m.end() ? DiskStat() : it->second;
}
inline std::string device_of(const std::string &path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0)
    return "";
  std::ifstream in("/proc/diskstats");
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line);
    unsigned ma = 0, mi = 0;
    std::string name;
    if (s >> ma >> mi >> name && ma == major(st.st_dev) && mi == minor(st.st_dev))
      return name;
  }
  return "";
}

namespace pipeann {
  namespace fold {
    struct Descriptor {
      RecordOrder record_order = RecordOrder::AdjacencyFirst;
      std::string layout = "piggyback";
      int anchor = PQ;
      uint32_t bits = 0, dim = 0, code_stride = 0, record_len = 0, trailer_len = 0, slot_len = 0;
      uint32_t adjacency_bytes = kAdjacencyBytes, node_len = 0, nodes_per_page = 0;
      uint64_t npoints = 0, rotation_seed = kRotationSeed;
      std::string rotation_family = "hadamard";
      std::string encoder;
    };
    struct Digests {
      std::string code_header, centroids, pq_pivots;
    };
    template<class Rotation>
    inline std::string code_header(const Rotation &r, uint64_t n, int bits) {
      const int32_t f[9] = {1,
                            int32_t(r.d),
                            bits,
                            int32_t(n),
                            residual::code_stride(r.d, bits),
                            int32_t(r.blocks.size()),
                            0,
                            residual::record_len(r.d, bits),
                            int32_t(8 + 9 * 4 + 8 * r.d + 4 * r.blocks.size())};
      std::string h = "RBQSIDC1";
      h.append(reinterpret_cast<const char *>(f), sizeof f);
      h.append(reinterpret_cast<const char *>(r.inv_perm.data()), 4 * size_t(r.d));
      h.append(reinterpret_cast<const char *>(r.signs.data()), 4 * size_t(r.d));
      for (const int32_t b : r.blocks)
        h.append(reinterpret_cast<const char *>(&b), 4);
      return h;
    }
    inline const char *schema_of(RecordOrder order) {
      return order == RecordOrder::CodeFirst ? "frugalann 2" : "frugalann 1";
    }

    inline std::string to_json(const Descriptor &d, const Digests &g) {
      std::ostringstream o;
      auto s = [&](const char *k, const std::string &v, bool last = false) {
        o << "  \"" << k << "\": " << quote(v) << (last ? "\n" : ",\n");
      };
      auto n = [&](const char *k, uint64_t v) { o << "  \"" << k << "\": " << v << ",\n"; };
      o << "{\n";
      s("schema", schema_of(d.record_order));
      if (d.record_order == RecordOrder::CodeFirst)
        s("record_order", order_name(d.record_order));
      s("layout", d.layout);
      s("anchor", anchor_name(d.anchor));
      n("bits", d.bits);
      n("dim", d.dim);
      n("code_stride", d.code_stride);
      n("record_len", d.record_len);
      n("trailer_len", d.trailer_len);
      n("slot_len", d.slot_len);
      n("adjacency_bytes", d.adjacency_bytes);
      n("node_len", d.node_len);
      n("nodes_per_page", d.nodes_per_page);
      n("npoints", d.npoints);
      n("rotation_seed", d.rotation_seed);
      s("rotation_family", d.rotation_family);
      s("code_header_sha256", g.code_header);
      s("centroids_sha256", g.centroids);
      s("pq_pivots_sha256", g.pq_pivots);
      s("record", "RBQSIDC1 [code | f_add f32 | f_rescale f32]");
      s("trailer", d.anchor == CENTROID ? "rho2 f64 @record_len, w2 f32 @record_len+8, centroid u8 @record_len+12"
                                        : "rho2 f64 @record_len, w2 f32 @record_len+8");
      s("encoder", d.encoder, true);
      o << "}\n";
      return o.str();
    }

    inline void validate(const Descriptor &d) {
      auto check = [](bool ok, const char *why) { need(ok, std::string("descriptor: ") + why); };
      check(d.layout == "piggyback" || d.layout == "separate", "layout");
      check(d.layout == "piggyback" || d.record_order == RecordOrder::AdjacencyFirst,
            "a separate layout has no record order to declare");
      check(d.bits >= 1 && d.bits <= 4 && d.dim >= 2 && d.dim <= kMaxDim, "bits/dim");
      check(d.code_stride == uint32_t(residual::code_stride(int(d.dim), int(d.bits))) &&
                d.record_len == uint32_t(residual::record_len(int(d.dim), int(d.bits))),
            "record geometry");
      check(d.trailer_len == trailer_len(d.anchor) && d.slot_len == slot_len(d.dim, d.bits, d.anchor),
            "trailer geometry");
      check(d.adjacency_bytes == kAdjacencyBytes, "adjacency bytes");
      if (d.layout == "piggyback")
        check(d.node_len == node_len(d.dim, d.bits, d.anchor) && d.nodes_per_page == nodes_per_page(d.node_len),
              "node geometry");
      check(d.rotation_family == "hadamard", "rotation family");
    }

    inline Descriptor read_descriptor(const std::string &path) {
      picojson::value v;
      const std::string err = picojson::parse(v, read_text(path));
      need(err.empty() && v.is<picojson::object>(), path + ": " + (err.empty() ? std::string("not an object") : err));
      const picojson::object &f = v.get<picojson::object>();
      auto get = [&](const char *k) -> const picojson::value & {
        const auto it = f.find(k);
        need(it != f.end(), path + ": no " + k);
        return it->second;
      };
      auto str = [&](const char *k) {
        need(get(k).is<std::string>(), path + ": " + k + " is not a string");
        return get(k).get<std::string>();
      };
      auto u = [&](const char *k) {
        const double x = get(k).is<double>() ? get(k).get<double>() : -1;
        need(x >= 0 && x == std::floor(x), path + ": " + k + " is not a whole number");
        return uint64_t(x);
      };
      Descriptor d;
      d.record_order = f.count("record_order") ? order_of(str("record_order")) : RecordOrder::AdjacencyFirst;
      need(str("schema") == schema_of(d.record_order) &&
               (f.count("record_order") != 0) == (d.record_order == RecordOrder::CodeFirst),
           path + ": schema and record order");
      d.layout = str("layout");
      const std::string anchor = str("anchor");
      need(anchor == anchor_name(PQ) || anchor == anchor_name(CENTROID), path + ": anchor");
      d.anchor = anchor == anchor_name(PQ) ? PQ : CENTROID;
      d.bits = uint32_t(u("bits"));
      d.dim = uint32_t(u("dim"));
      d.code_stride = uint32_t(u("code_stride"));
      d.record_len = uint32_t(u("record_len"));
      d.trailer_len = uint32_t(u("trailer_len"));
      d.slot_len = uint32_t(u("slot_len"));
      d.adjacency_bytes = uint32_t(u("adjacency_bytes"));
      d.node_len = uint32_t(u("node_len"));
      d.nodes_per_page = uint32_t(u("nodes_per_page"));
      d.npoints = u("npoints");
      d.rotation_seed = u("rotation_seed");
      d.rotation_family = str("rotation_family");
      d.encoder = str("encoder");
      validate(d);
      return d;
    }

    inline Digests read_digests(const std::string &path) {
      picojson::value v;
      const std::string err = picojson::parse(v, read_text(path));
      need(err.empty() && v.is<picojson::object>(), path + ": " + (err.empty() ? std::string("not an object") : err));
      const picojson::object &f = v.get<picojson::object>();
      auto hex = [&](const char *k, bool may_be_empty) {
        const auto it = f.find(k);
        need(it != f.end() && it->second.is<std::string>(), path + ": no " + k);
        const std::string &x = it->second.get<std::string>();
        need((x.empty() && may_be_empty) ||
                 (x.size() == 64 && x.find_first_not_of("0123456789abcdef") == std::string::npos),
             path + ": " + k + " is not a SHA-256");
        return x;
      };
      return Digests{hex("code_header_sha256", false), hex("centroids_sha256", true), hex("pq_pivots_sha256", false)};
    }

    inline NodeLayout node_layout(const Descriptor &d) {
      return node_layout(d.record_order, d.slot_len);
    }

    inline uint64_t codes_slot_offset(uint64_t id, uint32_t slot) {
      return kPage + id * uint64_t(slot);
    }
    inline uint64_t codes_file_bytes(uint64_t npoints, uint32_t slot) {
      return (codes_slot_offset(npoints, slot) + kPage - 1) / kPage * kPage;
    }
  }  // namespace fold
}  // namespace pipeann
