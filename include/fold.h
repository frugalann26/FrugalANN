#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "residual_file.h"

namespace pipeann {
  namespace fold {

    constexpr uint32_t kPage = 4096;
    constexpr uint32_t kMaxDim = 65536;
    // the adjacency record: u16 degree, u16 dense degree, 192 u32 neighbor ids
    constexpr uint32_t kAdjacencyBytes = 772;
    constexpr uint32_t kRange = 192;
    constexpr uint32_t kChunks = 256;
    constexpr uint32_t kDim = 4096;
    constexpr uint32_t kGraphNodesPerPage = kPage / kAdjacencyBytes;
    constexpr uint32_t kCentroids = 16;
    constexpr uint64_t kRotationSeed = 260630;
    enum Anchor : uint8_t { PQ = 0, CENTROID = 1 };
    enum Valid : uint8_t { INVALID = 0, USABLE = 1, DEGENERATE = 2 };
    // AdjacencyFirst puts the slot after the adjacency, CodeFirst before it (where PipeANN keeps the vector).
    enum class RecordOrder : uint8_t { AdjacencyFirst = 0, CodeFirst = 1 };

    inline const char *order_name(RecordOrder order) {
      return order == RecordOrder::CodeFirst ? "code_first" : "adjacency_first";
    }
    inline RecordOrder order_of(const std::string &name) {
      if (name == "code_first")
        return RecordOrder::CodeFirst;
      if (name == "adjacency_first")
        return RecordOrder::AdjacencyFirst;
      throw std::runtime_error("record order " + name + " is neither code_first nor adjacency_first");
    }

    inline const char *anchor_name(int anchor) {
      return anchor == PQ ? "pq" : "centroid";
    }
    inline uint32_t trailer_len(int anchor) {
      return anchor == CENTROID ? 13 : 12;
    }
    inline uint32_t slot_len(uint32_t d, uint32_t bits, int anchor) {
      return uint32_t(residual::record_len(int(d), int(bits))) + trailer_len(anchor);
    }
    inline uint32_t node_len(uint32_t d, uint32_t bits, int anchor) {
      return kAdjacencyBytes + slot_len(d, bits, anchor);
    }
    inline uint32_t nodes_per_page(uint32_t node_bytes) {
      return kPage / node_bytes;
    }
    // _vec.index: a 4096-byte header, then point i's floats at 4096 + i * raw_slot(dim), zero-padded to the slot's end
    inline uint64_t raw_slot(uint64_t dim) {
      return (dim * 4 + kPage - 1) / kPage * kPage;
    }

    struct NodeLayout {
      RecordOrder order = RecordOrder::AdjacencyFirst;
      uint32_t adjacency_offset = 0, slot_offset = kAdjacencyBytes, slot_len = 0, node_len = kAdjacencyBytes;
    };
    inline NodeLayout node_layout(RecordOrder order, uint32_t slot) {
      const bool leads = order == RecordOrder::CodeFirst;
      NodeLayout l;
      l.order = order;
      l.slot_len = slot;
      l.node_len = kAdjacencyBytes + slot;
      l.adjacency_offset = leads ? slot : 0;
      l.slot_offset = leads ? 0 : kAdjacencyBytes;
      return l;
    }
    inline void write_node(uint8_t *node, const NodeLayout &l, const uint8_t *adjacency, const uint8_t *slot) {
      std::memcpy(node + l.adjacency_offset, adjacency, kAdjacencyBytes);
      std::memcpy(node + l.slot_offset, slot, l.slot_len);
    }

    // slot: [record_len bytes of code and factors | rho2 f64 | w2 f32 | pivot u8 (centroid anchor only)]
    struct Trailer {
      double rho2 = 0;
      float w2 = 0;
      uint8_t pivot = 0;
    };
    inline Trailer read_trailer(const uint8_t *slot, uint32_t rec_len, int anchor) {
      Trailer t;
      std::memcpy(&t.rho2, slot + rec_len, 8);
      std::memcpy(&t.w2, slot + rec_len + 8, 4);
      t.pivot = anchor == CENTROID ? slot[rec_len + 12] : 0;
      return t;
    }
    inline float record_f_add(const uint8_t *slot, uint32_t stride) {
      float v;
      std::memcpy(&v, slot + stride, 4);
      return v;
    }
    inline float record_f_rescale(const uint8_t *slot, uint32_t stride) {
      float v;
      std::memcpy(&v, slot + stride + 4, 4);
      return v;
    }

    inline uint8_t operand_valid(float f_add, float f_rescale, double rho2, double w2) {
      if (f_rescale == 0.0f && f_add == 0.0f)
        return DEGENERATE;
      return std::isfinite(rho2) && rho2 > 0 && w2 > 0 && f_rescale < 0 ? USABLE : INVALID;
    }

    // _disk.index sector 0: u32 field count, u32 1, then the u64 fields of SSDIndexMetadata
    constexpr uint32_t kFieldCodeLen = 11, kFieldLeadLen = 13;
    inline void declare_record_order(uint8_t *header, RecordOrder order, uint32_t slot) {
      const bool leads = order == RecordOrder::CodeFirst;
      const uint32_t fields = leads ? 14 : 13;
      const uint64_t behind = leads ? 0 : slot, front = leads ? slot : 0;
      std::memcpy(header, &fields, 4);
      std::memcpy(header + 8 + 8 * kFieldCodeLen, &behind, 8);
      std::memcpy(header + 8 + 8 * kFieldLeadLen, &front, 8);
    }

  }  // namespace fold
}  // namespace pipeann
