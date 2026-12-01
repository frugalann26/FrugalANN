#pragma once
#include <cstdint>

namespace pipeann {

  class InsertEncoder {
   public:
    virtual ~InsertEncoder() = default;
    // Called from the insert threads, possibly concurrently. If it returns false, the insert calls crash().
    virtual bool encode(const float *coords, const uint8_t *pq_code, uint8_t *slot) noexcept = 0;
  };

}  // namespace pipeann
