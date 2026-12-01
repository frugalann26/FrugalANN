#include "residual_file.h"

#include <cstring>
#include <fstream>

#include "utils/log.h"

namespace pipeann {
  namespace residual {

    ResidualFile *ResidualFile::open_header_only(const std::string &path, int expect_d) {
      auto bail = [&](const char *why) -> ResidualFile * {
        LOG(ERROR) << "code header " << path << ": " << why;
        return nullptr;
      };
      std::ifstream in(path, std::ios::binary);
      char magic[8];
      int32_t H[9];
      in.read(magic, sizeof(magic));
      in.read(reinterpret_cast<char *>(H), sizeof(H));
      if (!in)
        return bail("short header");
      if (std::memcmp(magic, "RBQSIDC1", 8) != 0)
        return bail("bad magic");
      const int version = H[0], d = H[1], bits = H[2], stride = H[4], n_blocks = H[5], n_centroids = H[6],
                record_len = H[7], rec_offset = H[8];
      if (d <= 0 || bits <= 0 || stride <= 0 || n_blocks <= 0 || record_len <= 0 || rec_offset <= 0)
        return bail("non-positive header field");
      if (version != 1)
        return bail("unsupported version");
      if (expect_d > 0 && d != expect_d)
        return bail("dimension differs from the index");
      const uint64_t expected_stride = (static_cast<uint64_t>(d) * static_cast<uint64_t>(bits) + 7) / 8;
      if (bits < 1 || bits > 4)
        return bail("RaBitQ bits must be in [1,4]");
      if (static_cast<uint64_t>(stride) != expected_stride)
        return bail("RaBitQ packed-code stride mismatch");
      if (n_centroids != 0)
        return bail("RaBitQ centroid count must be zero");
      if (record_len != stride + 8)
        return bail("RaBitQ record_len != stride + 8");
      if (uint64_t(rec_offset) != 8 + sizeof(H) + 8 * uint64_t(d) + 4 * uint64_t(n_centroids) + 4 * uint64_t(n_blocks))
        return bail("computed rec_offset mismatch");

      ResidualFile *s = new ResidualFile();
      s->bits_ = bits;
      s->stride_ = stride;
      return s;
    }

  }  // namespace residual
}  // namespace pipeann
