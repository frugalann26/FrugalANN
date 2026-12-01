#pragma once

#include <cstdint>
#include <string>

namespace pipeann {
  namespace residual {
    struct RotParams {
      int d = 0;
      const int32_t *inv_perm = nullptr;
      const float *signs = nullptr;
      const int *blocks = nullptr;
      int n_blocks = 0;
    };
    inline int code_stride(int d, int bits) {
      return (d * bits + 7) / 8;
    }
    inline int record_len(int d, int bits) {
      return code_stride(d, bits) + 2 * static_cast<int>(sizeof(float));
    }
    template<typename PqTableT>
    void pq_inflate(const uint8_t *pq_code, const PqTableT &pqt, float *p_out) {
      for (uint64_t c = 0; c < pqt.n_chunks; ++c) {
        const uint64_t code = static_cast<uint64_t>(pq_code[c]);
        for (uint64_t d = pqt.chunk_offsets[c]; d < pqt.chunk_offsets[c + 1]; ++d) {
          p_out[d] = pqt.centroid[d] + pqt.tables[code * pqt.ndims + d];
        }
      }
    }

    // magic RBQSIDC1, int32[9] header, inv_perm[d], signs[d], centroids[k], blocks[n_blocks], records
    class ResidualFile {
     public:
      static ResidualFile *open_header_only(const std::string &path, int expect_d);
      int bits() const {
        return bits_;
      }
      int stride() const {
        return stride_;
      }

     private:
      int bits_ = 0, stride_ = 0;
    };

  }  // namespace residual
}  // namespace pipeann
