#pragma once

#include "residual_file.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace pipeann {
  namespace residual {

    struct QueryCtx {
      int d = 0;
      std::vector<float> rotated_q;
      float sum_float = 0.0f;
    };

    inline void fwht_inplace(float *data, int n) {
      for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += h << 1) {
          for (int j = i; j < i + h; ++j) {
            const float x = data[j];
            const float y = data[j + h];
            data[j] = x + y;
            data[j + h] = x - y;
          }
        }
      }
      const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(n)));
#pragma omp simd
      for (int i = 0; i < n; ++i)
        data[i] *= scale;
    }

    inline double l2_scalar(const float *a, const float *b, uint64_t d) {
      double s = 0.0;
      for (uint64_t i = 0; i < d; ++i) {
        const double diff = double(a[i]) - double(b[i]);
        s += diff * diff;
      }
      return s;
    }

    inline void prepare_query(const RotParams &rp, const float *query, QueryCtx *out) {
      out->d = rp.d;
      out->rotated_q.assign(static_cast<size_t>(rp.d), 0.0f);
      for (int k = 0; k < rp.d; ++k)
        out->rotated_q[rp.inv_perm[k]] = query[k] * rp.signs[k];
      int start = 0;
      for (int block = 0; block < rp.n_blocks; ++block) {
        fwht_inplace(out->rotated_q.data() + start, rp.blocks[block]);
        start += rp.blocks[block];
      }

      float query_sum = 0.0f;
#pragma omp simd reduction(+ : query_sum)
      for (int i = 0; i < rp.d; ++i)
        query_sum += out->rotated_q[i];
      out->sum_float = query_sum;
    }

    inline uint32_t unpack_one(const uint8_t *packed, int col, int bits) {
      const size_t bit_pos = static_cast<size_t>(col) * bits;
      const size_t byte_pos = bit_pos >> 3;
      const int shift = static_cast<int>(bit_pos & 7);
      uint32_t word = packed[byte_pos];
      if (shift + bits > 8)
        word |= static_cast<uint32_t>(packed[byte_pos + 1]) << 8;
      return (word >> shift) & ((1U << bits) - 1U);
    }

    inline uint64_t load_u64_unaligned(const uint8_t *ptr) {
      uint64_t value = 0;
      std::memcpy(&value, ptr, sizeof(value));
      return value;
    }

    struct PextPlaneTable {
      uint64_t mask[5][4][4]{};
      uint8_t count[5][4][4]{};

      PextPlaneTable() {
        for (int bits = 1; bits <= 4; ++bits) {
          for (int plane = 0; plane < bits; ++plane) {
            for (int word = 0; word < bits; ++word) {
              for (int pos = 0; pos < 64; ++pos) {
                if (((word * 64 + pos) % bits) == plane) {
                  mask[bits][plane][word] |= uint64_t{1} << pos;
                  ++count[bits][plane][word];
                }
              }
            }
          }
        }
      }
    };

    inline const PextPlaneTable &pext_plane_table() {
      static const PextPlaneTable table;
      return table;
    }

    inline uint64_t code_plane64(const uint8_t *code, int block, int bits, int plane) {
      const uint8_t *src = code + static_cast<size_t>(block) * bits * sizeof(uint64_t);
      if (bits == 1)
        return load_u64_unaligned(src);
#if defined(__BMI2__)
      const PextPlaneTable &table = pext_plane_table();
      uint64_t result = 0;
      int shift = 0;
      for (int word = 0; word < bits; ++word) {
        result |= _pext_u64(load_u64_unaligned(src + static_cast<size_t>(word) * sizeof(uint64_t)),
                            table.mask[bits][plane][word])
                  << shift;
        shift += table.count[bits][plane][word];
      }
      return result;
#else
      uint64_t result = 0;
      const int base = block * 64;
      for (int lane = 0; lane < 64; ++lane) {
        result |= static_cast<uint64_t>((unpack_one(code, base + lane, bits) >> plane) & 1U) << lane;
      }
      return result;
#endif
    }

    inline float raw_plane_dot_float(const QueryCtx &ctx, const uint8_t *code, int bits, int plane_count) {
      const int full_blocks = ctx.d / 64;
      float result = 0.0f;
#if defined(USE_AVX512) && defined(__AVX512F__)
      __m512 sum = _mm512_setzero_ps();
      for (int block = 0; block < full_blocks; ++block) {
        uint64_t planes[4] = {0, 0, 0, 0};
        for (int plane = 0; plane < plane_count; ++plane)
          planes[plane] = code_plane64(code, block, bits, plane);
        const float *query = ctx.rotated_q.data() + static_cast<size_t>(block) * 64;
        for (int chunk = 0; chunk < 4; ++chunk) {
          const __m512 q = _mm512_loadu_ps(query + chunk * 16);
          for (int plane = 0; plane < plane_count; ++plane) {
            const __mmask16 mask = static_cast<__mmask16>(planes[plane] >> (chunk * 16));
            const __m512 selected = _mm512_maskz_mov_ps(mask, q);
            if (plane == 0) {
              sum = _mm512_add_ps(sum, selected);
            } else {
              sum = _mm512_add_ps(sum, _mm512_mul_ps(selected, _mm512_set1_ps(static_cast<float>(1U << plane))));
            }
          }
        }
      }
      result = _mm512_reduce_add_ps(sum);
#else
      for (int block = 0; block < full_blocks; ++block) {
        const int base = block * 64;
        for (int lane = 0; lane < 64; ++lane) {
          const uint32_t value = unpack_one(code, base + lane, bits) & ((1U << plane_count) - 1U);
          result += ctx.rotated_q[base + lane] * static_cast<float>(value);
        }
      }
#endif
      for (int i = full_blocks * 64; i < ctx.d; ++i) {
        const uint32_t value = unpack_one(code, i, bits) & ((1U << plane_count) - 1U);
        result += ctx.rotated_q[i] * static_cast<float>(value);
      }
      return result;
    }

    inline float centered_dot_float(const QueryCtx &ctx, const uint8_t *code, int bits) {
      const float center = -0.5f * static_cast<float>((1U << bits) - 1U);
      return raw_plane_dot_float(ctx, code, bits, bits) + center * ctx.sum_float;
    }

    inline float score_float(const QueryCtx &ctx, const uint8_t *code, int bits, float f_add, float f_rescale,
                             float g_add) {
      return f_add + g_add + f_rescale * centered_dot_float(ctx, code, bits);
    }

  }  // namespace residual
}  // namespace pipeann
