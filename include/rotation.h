#pragma once
#include "nbr/rabitq/rabitq.hpp"
#include "residual.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace pipeann {
  namespace rotation {

    using pipeann::residual::code_stride;
    using pipeann::residual::fwht_inplace;
    using pipeann::residual::record_len;

    struct Rotation {
      int d = 0;
      std::vector<int32_t> permutation, inv_perm;
      std::vector<float> signs;
      std::vector<int> blocks;
    };

    inline std::vector<int> make_hadamard_blocks(int d) {
      std::vector<int> blocks;
      int remaining = d;
      while (remaining > 0) {
        int block = 1;
        while ((block << 1) <= remaining)
          block <<= 1;
        blocks.push_back(block);
        remaining -= block;
      }
      return blocks;
    }

    inline Rotation make_rotation(int d, uint64_t seed) {
      Rotation r;
      r.d = d;
      r.permutation.resize(static_cast<size_t>(d));
      r.inv_perm.resize(static_cast<size_t>(d));
      r.signs.resize(static_cast<size_t>(d));
      std::mt19937_64 rng(seed);
      for (int i = 0; i < d; ++i)
        r.permutation[i] = i;
      for (int i = d - 1; i > 0; --i) {
        std::uniform_int_distribution<int> pick(0, i);
        std::swap(r.permutation[i], r.permutation[pick(rng)]);
      }
      for (int i = 0; i < d; ++i)
        r.inv_perm[r.permutation[i]] = i;
      std::uniform_int_distribution<int> sign_bit(0, 1);
      for (int i = 0; i < d; ++i)
        r.signs[i] = sign_bit(rng) ? 1.0f : -1.0f;
      r.blocks = make_hadamard_blocks(d);
      return r;
    }

    inline void block_fwht(float *data, const std::vector<int> &blocks) {
      int start = 0;
      for (int block : blocks) {
        fwht_inplace(data + start, block);
        start += block;
      }
    }

    inline void rotate_one(const float *x, const Rotation &r, float *rot_x) {
      for (int k = 0; k < r.d; ++k)
        rot_x[r.inv_perm[k]] = x[k] * r.signs[k];
      block_fwht(rot_x, r.blocks);
    }

    inline void rotate_pair(const float *x, const float *p, const Rotation &r, float *rot_x, float *rot_p) {
      for (int k = 0; k < r.d; ++k) {
        const int dst = r.inv_perm[k];
        const float sign = r.signs[k];
        rot_x[dst] = x[k] * sign;
        rot_p[dst] = p[k] * sign;
      }
      block_fwht(rot_x, r.blocks);
      block_fwht(rot_p, r.blocks);
    }

    inline void pack_code(uint8_t *packed, size_t col, int bits, uint32_t value) {
      const size_t bit_pos = col * static_cast<size_t>(bits);
      const size_t byte_pos = bit_pos >> 3;
      const int shift = static_cast<int>(bit_pos & 7);
      const uint32_t shifted = value << shift;
      packed[byte_pos] |= static_cast<uint8_t>(shifted & 0xffU);
      if (shift + bits > 8)
        packed[byte_pos + 1] |= static_cast<uint8_t>(shifted >> 8);
    }

    inline pipeann::residual::RotParams rot_params(const Rotation &r) {
      pipeann::residual::RotParams rp;
      rp.d = r.d;
      rp.inv_perm = r.inv_perm.data();
      rp.signs = r.signs.data();
      rp.blocks = r.blocks.data();
      rp.n_blocks = static_cast<int>(r.blocks.size());
      return rp;
    }

    struct EncodeScratch {
      std::vector<uint8_t> raw_code;
      std::vector<int> binary_code;
      explicit EncodeScratch(int d) : raw_code(static_cast<size_t>(d)), binary_code(static_cast<size_t>(d)) {
      }
    };

    struct Factors {
      float f_add = 0.0f, f_rescale = 0.0f, f_error = 0.0f;
      double residual_norm2 = 0.0;
      bool degenerate = false;
      bool invalid = false;
    };

    inline Factors encode_record(const float *rotated_x, const float *rotated_p, int d, int bits,
                                 const rabitqlib::quant::RabitqConfig &config, EncodeScratch &scratch,
                                 uint8_t *record) {
      Factors f;
      for (int j = 0; j < d; ++j) {
        const double diff = static_cast<double>(rotated_x[j]) - rotated_p[j];
        f.residual_norm2 += diff * diff;
      }
      std::fill(scratch.raw_code.begin(), scratch.raw_code.end(), uint8_t{0});
      if (f.residual_norm2 > 1e-20) {
        if (bits == 1) {
          rabitqlib::quant::rabitq_impl::one_bit::one_bit_code_with_factor(
              rotated_x, rotated_p, static_cast<size_t>(d), scratch.binary_code.data(), f.f_add, f.f_rescale, f.f_error,
              rabitqlib::METRIC_L2);
          for (int j = 0; j < d; ++j)
            scratch.raw_code[j] = static_cast<uint8_t>(scratch.binary_code[j]);
        } else {
          rabitqlib::quant::quantize_full_single<float, uint8_t>(
              rotated_x, rotated_p, static_cast<size_t>(d), static_cast<size_t>(bits), scratch.raw_code.data(), f.f_add,
              f.f_rescale, f.f_error, rabitqlib::METRIC_L2, config);
          const uint8_t sign_bit = static_cast<uint8_t>(1U << (bits - 1));
          for (int j = 0; j < d; ++j) {
            if (rotated_x[j] == rotated_p[j])
              scratch.raw_code[j] |= sign_bit;
          }
        }
      } else {
        f.degenerate = true;
      }
      const int stride = code_stride(d, bits);
      std::memset(record, 0, static_cast<size_t>(record_len(d, bits)));
      for (int j = 0; j < d; ++j)
        pack_code(record, static_cast<size_t>(j), bits, scratch.raw_code[j]);
      std::memcpy(record + stride, &f.f_add, sizeof(float));
      std::memcpy(record + stride + sizeof(float), &f.f_rescale, sizeof(float));
      if (!std::isfinite(f.f_add) || !std::isfinite(f.f_rescale))
        f.invalid = true;
      return f;
    }

  }  // namespace rotation
}  // namespace pipeann
