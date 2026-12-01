#pragma once
#include <cstdint>
#include <vector>

#include "fold.h"
#include "rotation.h"

namespace pipeann {
  namespace fold {

    struct PqView {
      const float *tables = nullptr;
      const float *centroid = nullptr;
      const uint32_t *chunk_offsets = nullptr;
      uint64_t ndims = 0, n_chunks = 0;
    };

    struct EncodeInputs {
      const rotation::Rotation *rotation = nullptr;
      const float *pivots = nullptr;
      const float *rotated_pivots = nullptr;
      PqView pq;
      int bits = 0;
      int anchor = 0;
    };

    enum RowStatus : uint8_t { ROW_OK = 0, ROW_NONFINITE = 1 };

    struct RowResult {
      uint8_t status = ROW_OK;
      bool invalid = false;
      bool degenerate = false;
      uint8_t pivot = 0;
    };

    struct RowScratch {
      std::vector<float> p, rx, rp;
      std::vector<uint8_t> record;
      rotation::EncodeScratch enc;
      explicit RowScratch(int bits, uint32_t dim = kDim);
    };

    // build_frugalann and the insert path both encode with this, so a point gets the same slot either way.
    RowResult encode_row(const EncodeInputs &in, const float *original, const uint8_t *pq_code, RowScratch &s,
                         uint8_t *slot);
    RowResult encode_any(const EncodeInputs &in, const float *original, const uint8_t *pq_code, RowScratch &s,
                         uint8_t *slot);

  }  // namespace fold
}  // namespace pipeann
