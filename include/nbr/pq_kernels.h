#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace pipeann {
  namespace adc {

    // all_to_all_dists ([source][destination][chunk]) copied to [chunk][source][destination]
    struct AlltoallCube {
      float *data = nullptr;
      uint64_t n_chunks = 0;
      uint64_t bytes = 0;

      static constexpr uint64_t kHugePage = 2ull << 20;

      AlltoallCube() = default;
      AlltoallCube(const AlltoallCube &) = delete;
      AlltoallCube &operator=(const AlltoallCube &) = delete;
      AlltoallCube(AlltoallCube &&o) noexcept {
        *this = std::move(o);
      }
      AlltoallCube &operator=(AlltoallCube &&o) noexcept {
        if (this != &o) {
          release();
          data = o.data;
          n_chunks = o.n_chunks;
          bytes = o.bytes;
          o.data = nullptr;
          o.n_chunks = o.bytes = 0;
        }
        return *this;
      }
      ~AlltoallCube() {
        release();
      }
      void release() {
        if (data != nullptr)
          std::free(data);
        data = nullptr;
      }

      bool build(const float *all_to_all, uint64_t nch) {
        release();
        n_chunks = nch;
        bytes = nch * 256 * 256 * sizeof(float);
        const uint64_t alloc = (bytes + kHugePage - 1) & ~(kHugePage - 1);
        data = static_cast<float *>(std::aligned_alloc(kHugePage, alloc));
        if (data == nullptr)
          return false;
        for (uint64_t c = 0; c < nch; ++c) {
          float *plane = data + c * 65536;
          for (uint64_t a = 0; a < 256; ++a) {
            const float *src = all_to_all + a * 256 * nch + c;
            float *row = plane + a * 256;
            for (uint64_t b = 0; b < 256; ++b)
              row[b] = src[b * nch];
          }
        }
        return true;
      }
    };

#ifdef __AVX512F__
    // Each point adds up its chunk terms in increasing chunk order starting from 0, as pq_dist_lookup does,
    // so the sums match it bit for bit.
    template<uint64_t G>
    inline void lookup_simd16_grouped(const uint8_t *codes, const uint64_t n, const uint64_t nch, const float *T,
                                      float *out) {
      static_assert(G % 4 == 0, "group must be a multiple of 4 chunks");
      const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      const __m512i vnch = _mm512_set1_epi32((int) nch);
      const __m512i low8 = _mm512_set1_epi32(0xFF);
      memset(out, 0, n * sizeof(float));
      for (uint64_t c0 = 0; c0 < nch; c0 += G) {
        const uint64_t c1 = std::min<uint64_t>(nch, c0 + G);
        const uint64_t c4 = c0 + ((c1 - c0) & ~uint64_t(3));
        for (uint64_t p0 = 0; p0 < n; p0 += 16) {
          const uint64_t rem = n - p0;
          const __mmask16 m = rem >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << rem) - 1u);
          const __m512i row = _mm512_mullo_epi32(_mm512_add_epi32(lane, _mm512_set1_epi32((int) p0)), vnch);
          __m512 acc = _mm512_maskz_loadu_ps(m, out + p0);
          uint64_t c = c0;
          for (; c < c4; c += 4) {
            const __m512i w = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), m,
                                                          _mm512_add_epi32(row, _mm512_set1_epi32((int) c)), codes, 1);
            const float *t = T + 256 * c;
            const __m512i i0 = _mm512_and_si512(w, low8);
            const __m512i i1 = _mm512_and_si512(_mm512_srli_epi32(w, 8), low8);
            const __m512i i2 = _mm512_and_si512(_mm512_srli_epi32(w, 16), low8);
            const __m512i i3 = _mm512_srli_epi32(w, 24);
            acc = _mm512_add_ps(acc, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, i0, t, 4));
            acc = _mm512_add_ps(acc, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, i1, t + 256, 4));
            acc = _mm512_add_ps(acc, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, i2, t + 512, 4));
            acc = _mm512_add_ps(acc, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, i3, t + 768, 4));
          }
          for (; c < c1; ++c) {
            const __m512i w = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), m,
                                                          _mm512_add_epi32(row, _mm512_set1_epi32((int) c)), codes, 1);
            acc = _mm512_add_ps(
                acc, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, _mm512_and_si512(w, low8), T + 256 * c, 4));
          }
          _mm512_mask_storeu_ps(out + p0, m, acc);
        }
      }
    }

    // same table values and addition order as compute_distances_alltoall, hence the same bits
    template<uint64_t G>
    inline void alltoall_grouped(const uint8_t *codes, const uint64_t n, const uint64_t nch, const AlltoallCube &cube,
                                 const uint8_t *src, float *out) {
      static_assert(G % 4 == 0, "group must be a multiple of 4 chunks");
      const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      const __m512i vnch = _mm512_set1_epi32((int) nch);
      const __m512i low8 = _mm512_set1_epi32(0xFF);
      const float *const base = cube.data;
      memset(out, 0, n * sizeof(float));
      if (n == 0)
        return;
      for (uint64_t c0 = 0; c0 < nch; c0 += G) {
        const uint64_t c1 = std::min<uint64_t>(nch, c0 + G);
        const uint64_t c4 = c0 + ((c1 - c0) & ~uint64_t(3));
        for (uint64_t p0 = 0; p0 < n; p0 += 16) {
          const uint64_t rem = n - p0;
          const __mmask16 m = rem >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << rem) - 1u);
          const __m512i prow = _mm512_mullo_epi32(_mm512_add_epi32(lane, _mm512_set1_epi32((int) p0)), vnch);
          __m512 acc = _mm512_maskz_loadu_ps(m, out + p0);
          uint64_t c = c0;
          for (; c < c4; c += 4) {
            const __m512i w = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), m,
                                                          _mm512_add_epi32(prow, _mm512_set1_epi32((int) c)), codes, 1);
            const float *t0 = base + ((c + 0) * 256 + src[c + 0]) * 256;
            const float *t1 = base + ((c + 1) * 256 + src[c + 1]) * 256;
            const float *t2 = base + ((c + 2) * 256 + src[c + 2]) * 256;
            const float *t3 = base + ((c + 3) * 256 + src[c + 3]) * 256;
            const __m512i i0 = _mm512_and_si512(w, low8);
            const __m512i i1 = _mm512_and_si512(_mm512_srli_epi32(w, 8), low8);
            const __m512i i2 = _mm512_and_si512(_mm512_srli_epi32(w, 16), low8);
            const __m512i i3 = _mm512_srli_epi32(w, 24);
            acc = _mm512_add_ps(acc, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, i0, t0, 4));
            acc = _mm512_add_ps(acc, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, i1, t1, 4));
            acc = _mm512_add_ps(acc, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, i2, t2, 4));
            acc = _mm512_add_ps(acc, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, i3, t3, 4));
          }
          for (; c < c1; ++c) {
            const __m512i w = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), m,
                                                          _mm512_add_epi32(prow, _mm512_set1_epi32((int) c)), codes, 1);
            const float *t = base + (c * 256 + src[c]) * 256;
            acc = _mm512_add_ps(acc, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, _mm512_and_si512(w, low8), t, 4));
          }
          _mm512_mask_storeu_ps(out + p0, m, acc);
        }
      }
    }
#endif

  }  // namespace adc
}  // namespace pipeann
