#pragma once
#include <cstddef>
#include <cstdint>

namespace pipeann {

  struct TraversalEnd {
    uint32_t flagged_in_list = 0;
  };

  // Hooks are noexcept. A throw from a traversal hook would skip push_query_buf() and leak the query buffer.
  class ExpansionSink {
   public:
    virtual ~ExpansionSink() = default;
    virtual void on_query_begin(const float *query, uint64_t dim, void *reader_ctx) noexcept = 0;
    // record points into a page buffer that a later read reuses. Copy what you need.
    virtual void on_expand(uint32_t id, float routing_dist, const char *record, uint64_t node_len,
                           uint32_t loc_in_page) noexcept = 0;
    virtual void on_traversal_end(const TraversalEnd &end) noexcept = 0;
    // return true if the sink wrote the results, false to use the engine's copy_top_k
    virtual bool finish(uint64_t k, uint32_t *res_ids, float *res_dists, size_t *returned) noexcept = 0;
  };

  inline thread_local ExpansionSink *tls_sink = nullptr;
  inline void bind_thread_sink(ExpansionSink *sink) {
    tls_sink = sink;
  }
  inline ExpansionSink *thread_sink() {
    return tls_sink;
  }

}  // namespace pipeann
