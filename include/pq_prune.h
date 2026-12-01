#pragma once
#ifdef PIPEANN_PQ_PRUNE
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <set>
#include <vector>

#include "utils.h"
#include "utils/prune_neighbors.h"
#include "nbr/abstract_nbr.h"

namespace pipeann {
  namespace pq_prune {
    inline std::atomic<uint64_t> g_raw_reads{0};

    // PipeANN's prune_neighbors with the distances from each kept candidate to the rest in one compute_dists call
    template<typename T>
    inline void prune_batched(std::vector<Neighbor> &pool, std::vector<uint32_t> &pruned_list,
                              const IndexBuildParameters &params, Metric metric, AbstractNeighbor<T> *nbr,
                              uint8_t *scratch) {
      if (pool.empty())
        return;

      uint32_t range = params.R;
      uint32_t maxc = params.C;
      float alpha = params.alpha;
      bool saturate_graph = params.saturate_graph;

      std::sort(pool.begin(), pool.end());
      if (pool.size() > maxc) {
        pool.resize(maxc);
      }

      std::set<Neighbor> result_set;
      std::vector<float> occlude_factor(pool.size(), 0);
      thread_local std::vector<uint32_t> ids, at;
      thread_local std::vector<float> djk;

      float cur_alpha = 1;
      while (cur_alpha <= alpha && result_set.size() < range) {
        uint32_t start = 0;
        while (result_set.size() < range && start < pool.size()) {
          auto &p = pool[start];
          if (occlude_factor[start] > cur_alpha) {
            start++;
            continue;
          }
          occlude_factor[start] = std::numeric_limits<float>::max();
          result_set.insert(p);
          ids.clear();
          at.clear();
          for (uint32_t t = start + 1; t < pool.size() && t < maxc; t++) {
            if (occlude_factor[t] > alpha)
              continue;
            ids.push_back(pool[t].id);
            at.push_back(t);
          }
          if (!ids.empty()) {
            djk.resize(ids.size());
            nbr->compute_dists(p.id, ids.data(), ids.size(), djk.data(), scratch);
            for (size_t k = 0; k < ids.size(); ++k) {
              const uint32_t t = at[k];
              occlude_factor[t] = std::max(occlude_factor[t], get_occlude_factor(metric, pool[t].distance, djk[k]));
            }
          }
          start++;
        }
        cur_alpha *= 1.2f;
      }

      pruned_list.clear();
      pruned_list.reserve(range);
      for (auto &x : result_set) {
        pruned_list.emplace_back(x.id);
      }

      if (saturate_graph && alpha > 1) {
        for (uint32_t i = 0; i < pool.size() && pruned_list.size() < range; i++) {
          if (std::find(pruned_list.begin(), pruned_list.end(), pool[i].id) == pruned_list.end()) {
            pruned_list.emplace_back(pool[i].id);
          }
        }
      }
    }

    constexpr uint64_t kSdcRows = MAX_N_EDGES / 2;

    template<typename T>
    inline void sdc_to_new(std::vector<Neighbor> &pool, uint32_t new_id, AbstractNeighbor<T> *nbr, uint8_t *scratch) {
      uint32_t ids[kSdcRows];
      float dist[kSdcRows];
      const uint64_t n = pool.size();
      for (uint64_t b = 0; b < n; b += kSdcRows) {
        const uint64_t m = n - b < kSdcRows ? n - b : kSdcRows;
        for (uint64_t i = 0; i < m; ++i) {
          ids[i] = pool[b + i].id;
        }
        nbr->compute_dists(new_id, ids, m, dist, scratch);
        for (uint64_t i = 0; i < m; ++i) {
          pool[b + i].distance = dist[i];
        }
      }
    }

    template<typename T>
    inline void prune(std::vector<Neighbor> &pool, std::vector<uint32_t> &pruned_list,
                      const IndexBuildParameters &params, Metric metric, AbstractNeighbor<T> *nbr, uint8_t *scratch,
                      uint32_t new_id) {
      sdc_to_new<T>(pool, new_id, nbr, scratch);
      prune_batched<T>(pool, pruned_list, params, metric, nbr, scratch);
    }
  }  // namespace pq_prune
}  // namespace pipeann

#define PQP_RAW_READ ::pipeann::pq_prune::g_raw_reads.fetch_add(1, std::memory_order_relaxed)
#else
#define PQP_RAW_READ
#endif
