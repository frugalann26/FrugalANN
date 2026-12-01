#include "fold_encode.h"

#include <cmath>
#include <cstring>
#include <limits>

#include "fold.h"
#include "residual_file.h"
#include "utils.h"

namespace pipeann {
  namespace fold {
    namespace {
      template<class T>
      void put(void *p, T x) {
        std::memcpy(p, &x, sizeof(x));
      }

      // force-inlined so D stays a compile-time constant in encode_row
      __attribute__((always_inline)) inline RowResult encode(const EncodeInputs &in, uint32_t D, const float *original,
                                                             const uint8_t *pq_code, RowScratch &s, uint8_t *slot) {
        RowResult r;
        const int bits = in.bits, anchor = in.anchor;
        const int core = rotation::record_len(int(D), bits);
        for (uint32_t j = 0; j < D; ++j)
          if (!std::isfinite(original[j])) {
            r.status = ROW_NONFINITE;
            return r;
          }
        pipeann::residual::pq_inflate(pq_code, in.pq, s.p.data());
        uint8_t best = 0;
        if (anchor) {
          double best_d = std::numeric_limits<double>::infinity();
          for (uint8_t k = 0; k < kCentroids; ++k) {
            double d = residual::l2_scalar(original, in.pivots + size_t(k) * D, D);
            if (d < best_d) {
              best_d = d;
              best = k;
            }
          }
        }
        rotation::rotate_pair(original, s.p.data(), *in.rotation, s.rx.data(), s.rp.data());
        const float *base = anchor ? in.rotated_pivots + size_t(best) * D : s.rp.data();
        rabitqlib::quant::RabitqConfig config;
        const auto f = rotation::encode_record(s.rx.data(), base, int(D), bits, config, s.enc, s.record.data());
        const double center = double(1U << (bits - 1)) - 0.5;
        double w2 = 0, pw = 0;
        for (uint32_t j = 0; j < D; ++j) {
          double z = double(s.enc.raw_code[j]) - center;
          w2 = std::fma(z, z, w2);
          pw = std::fma(double(base[j]), z, pw);
        }
        const double rho2 = f.degenerate ? 0 : double(f.f_add) + double(f.f_rescale) * pw;
        std::memcpy(slot, s.record.data(), size_t(core));
        put<double>(slot + core, rho2);
        put<float>(slot + core + 8, float(w2));
        if (anchor)
          slot[core + 12] = best;
        r.invalid = f.invalid;
        r.degenerate = f.degenerate;
        r.pivot = best;
        return r;
      }
    }  // namespace

    RowScratch::RowScratch(int bits, uint32_t dim)
        : p(dim), rx(dim), rp(dim), record(size_t(rotation::record_len(int(dim), bits))), enc(int(dim)) {
    }

    RowResult encode_row(const EncodeInputs &in, const float *original, const uint8_t *pq_code, RowScratch &s,
                         uint8_t *slot) {
      if (in.rotation->d != int(kDim) || in.pq.ndims != kDim) {
        LOG(ERROR) << "encode_row takes 4096-dimensional vectors";
        crash();
      }
      return encode(in, kDim, original, pq_code, s, slot);
    }

    RowResult encode_any(const EncodeInputs &in, const float *original, const uint8_t *pq_code, RowScratch &s,
                         uint8_t *slot) {
      const uint32_t D = uint32_t(in.rotation->d);
      if (in.pq.ndims != D || s.p.size() != D) {
        LOG(ERROR) << "encode_any: the PQ pivots or the scratch are of another dimension";
        crash();
      }
      return encode(in, D, original, pq_code, s, slot);
    }

  }  // namespace fold
}  // namespace pipeann
