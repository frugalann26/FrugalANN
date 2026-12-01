#pragma once
#include "common.h"
#include "rotation.h"
#include "residual.h"

// The resolver is compiled without FMA contraction to keep its results independent of -march.
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#include "resolver/policy.h"
#pragma GCC pop_options

#include <array>
#include <atomic>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>

#include "distance.h"
#include "expansion_sink.h"
#include "linux_aligned_file_reader.h"
#include "nbr/nbr.h"
#include "ssd_index.h"
#include "utils.h"
// must come after the index headers, as <linux/fs.h> defines BLOCK_SIZE (a local name in nbr/)
#include "liburing.h"

namespace query {
  namespace fs = std::filesystem;
  namespace fold = pipeann::fold;
  namespace residual = pipeann::residual;
  namespace resolver = pipeann::resolver;
  namespace rotation = pipeann::rotation;
  inline int g_rt_dim = 0;
  inline int rt_dim() {
    if (g_rt_dim <= 0)
      throw std::runtime_error("the dimension was read before set_dim");
    return g_rt_dim;
  }
  inline uint64_t rt_raw_bytes() {
    return uint64_t(rt_dim()) * 4;
  }
  inline uint64_t rt_raw_slot() {
    return fold::raw_slot(uint64_t(rt_dim()));
  }
  inline void set_dim(uint64_t d) {
    need(d >= 2 && d <= fold::kMaxDim, "dimension " + std::to_string(d) + " out of range [2, 65536]");
    need(g_rt_dim == 0 || uint64_t(g_rt_dim) == d,
         "dimension " + std::to_string(d) + " differs from " + std::to_string(g_rt_dim) + " set before");
    g_rt_dim = int(d);
  }
  constexpr size_t K = resolver::kTopK;
  using fold::kChunks;
  constexpr uint32_t kMinL = 10, kMaxL = 4096, kMaxWidth = 128;
  constexpr uint64_t kRawHeader = 4096;
  constexpr const char *VERSION = "search_frugalann 1";
  constexpr double kNaN = resolver::kNaN;
  inline uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
  }
  inline uint64_t dbits(double d) {
    uint64_t u;
    std::memcpy(&u, &d, 8);
    return u;
  }

  struct Matrix {
    uint32_t rows = 0, cols = 0;
    std::vector<float> values;
  };
  inline Matrix load_fbin(const std::string &path, uint32_t cols) {
    Matrix m;
    size_t n = 0, d = 0;
    check_rows(File(path), 8, cols);
    pipeann::load_bin<float>(path, m.values, n, d);
    m.rows = uint32_t(n);
    m.cols = cols;
    for (float v : m.values)
      need(std::isfinite(v), "nonfinite value in " + path);
    return m;
  }

  enum class Source { Page, Codes };
  inline const pipeann::Distance<float> &pipeann_l2() {
    static const std::unique_ptr<pipeann::Distance<float>> d(
        pipeann::get_distance_function<float>(pipeann::Metric::L2));
    return *d;
  }
  enum class ScoreSource { Refined, Pq };
  inline const char *score_source_name(ScoreSource s) {
    return s == ScoreSource::Pq ? "pq" : "refined";
  }
  struct Traversal {
    uint32_t L = 0, width = 0;
  };
  inline uint32_t start_width(const Traversal &t) {
    return std::min<uint32_t>(4, t.width);
  }

  struct CodeSpec {
    int anchor = 0, bits = 4;
    uint32_t stride = 0, rec_len = 0, slot = 0;
    double margin = kNaN;
    static CodeSpec make(int anchor, int bits, double margin) {
      CodeSpec c;
      c.anchor = anchor;
      c.bits = bits;
      c.stride = uint32_t(rotation::code_stride(rt_dim(), bits));
      c.rec_len = uint32_t(rotation::record_len(rt_dim(), bits));
      c.slot = fold::slot_len(rt_dim(), uint32_t(bits), anchor);
      c.margin = margin;
      return c;
    }
  };

  inline resolver::Operand operand_of(const residual::QueryCtx &ctx, const uint8_t *slot, const CodeSpec &c,
                                      const fold::Trailer &t, float g_add) {
    resolver::Operand o;
    const float f_add = fold::record_f_add(slot, c.stride), f_rescale = fold::record_f_rescale(slot, c.stride);
    o.f_add = f_add;
    o.f_rescale = f_rescale;
    o.g_add = double(g_add);
    o.score = double(residual::score_float(ctx, slot, c.bits, f_add, f_rescale, g_add));
    o.rho2 = t.rho2;
    o.w2 = double(t.w2);
    o.valid = fold::operand_valid(f_add, f_rescale, t.rho2, double(t.w2));
    if (o.valid == fold::USABLE && !std::isfinite(o.score))
      o.valid = fold::INVALID;
    return o;
  }

  struct Shared {
    CodeSpec code;
    Source source = Source::Page;
    fold::NodeLayout node;
    rotation::Rotation rotation;
    std::vector<float> centroids;
    const float *queries = nullptr;
    int raw_fd = -1;
    int codes_fd = -1;
    resolver::Config cfg;
    double delta = 0.001;
    Traversal traversal;
    ScoreSource score = ScoreSource::Refined;
  };

  struct QueryOut {
    uint32_t row = 0;
    std::string fail;
    std::vector<uint32_t> ids;
    std::vector<float> adc;
    std::vector<uint8_t> loc_in_page, from_gather;
    std::vector<resolver::Operand> op;
    resolver::Boxes boxes;
    resolver::Outcome outcome;
    double tau = kNaN;
    size_t reads_policy = 0, gather_pages = 0;
    std::vector<uint32_t> returned;
    double e2e_us = 0;
    pipeann::QueryStats stats;
  };

  struct Reader {
    static constexpr unsigned kPollBatch = 256;
    int fd = -1;
    float *buffer = nullptr;
    const float *query = nullptr;
    size_t count = 0;
    const pipeann::Distance<float> *l2 = nullptr;
    uint32_t dim = 0;
    uint64_t bytes = 0;
    io_uring *ring = nullptr;
    explicit Reader(int descriptor) : fd(descriptor), l2(&pipeann_l2()), dim(uint32_t(rt_dim())), bytes(rt_raw_slot()) {
      need(posix_memalign(reinterpret_cast<void **>(&buffer), 4096, bytes) == 0, "aligned buffer");
    }
    ~Reader() {
      free(buffer);
    }
    Reader(const Reader &) = delete;
    Reader &operator=(const Reader &) = delete;
    void reset(const float *q) {
      query = q;
      count = 0;
    }
    __attribute__((noinline)) double read(uint32_t id) {
      int got = -EIO;
      unsigned foreign = 0;
      bool finished = false;
      io_uring_sqe *sqe = ring != nullptr ? io_uring_get_sqe(ring) : nullptr;
      if (sqe == nullptr)
        throw std::runtime_error("raw read: no io_uring ring or no free SQE");
      sqe->user_data = reinterpret_cast<uint64_t>(this);
      io_uring_prep_read(sqe, fd, buffer, unsigned(bytes), uint64_t(kRawHeader + uint64_t(id) * bytes));
      const int submitted = io_uring_submit(ring);
      if (submitted != 1)
        throw std::runtime_error("raw read: io_uring_submit returned " + std::to_string(submitted));
      static thread_local io_uring_cqe *cqes[kPollBatch];
      while (!finished) {
        const unsigned n = io_uring_peek_batch_cqe(ring, cqes, kPollBatch);
        for (unsigned i = 0; i < n; ++i) {
          if (cqes[i]->user_data == reinterpret_cast<uint64_t>(this)) {
            got = cqes[i]->res;
            finished = true;
          } else
            ++foreign;
          io_uring_cqe_seen(ring, cqes[i]);
        }
      }
#ifdef PIPEANN_IO_COUNT
      pipeann::ioc::read(pipeann::ioc::Vec, bytes, got);
#endif
      need(got == int(bytes), std::string("raw read: ") + std::strerror(got < 0 ? -got : EIO));
      if (foreign != 0)
        throw std::runtime_error("raw read: " + std::to_string(foreign) + " completions of other requests on the ring");
      const double value = double(l2->compare(query, buffer, dim));
      need(std::isfinite(value), "nonfinite exact distance");
      ++count;
      return value;
    }
  };

  class Sink final : public pipeann::ExpansionSink {
   public:
    explicit Sink(const Shared &s) : sh_(s), reader_(s.raw_fd) {
      need(posix_memalign(reinterpret_cast<void **>(&gather_buf_), 4096, fold::kPage * kGatherPages) == 0,
           "fetch buffer");
      slot_store_.reserve(size_t(512) * (s.code.slot ? s.code.slot : 1));
    }
    ~Sink() override {
      free(gather_buf_);
    }
    QueryOut out;
    uint32_t current_row = 0;

    __attribute__((noinline)) void prepare(const float *q) {
      residual::prepare_query(rotation::rot_params(sh_.rotation), q, &ctx_);
      if (sh_.code.anchor == fold::CENTROID)
        for (uint32_t p = 0; p < fold::kCentroids; ++p)
          centroid_s2_[p] = residual::l2_scalar(q, sh_.centroids.data() + size_t(p) * rt_dim(), uint64_t(rt_dim()));
    }
    __attribute__((noinline)) resolver::Operand operand(const uint8_t *slot, float routing_dist) const {
      const CodeSpec &c = sh_.code;
      const fold::Trailer t = fold::read_trailer(slot, c.rec_len, c.anchor);
      return operand_of(ctx_, slot, c, t, c.anchor == fold::PQ ? routing_dist : float(centroid_s2_[t.pivot]));
    }

    void on_query_begin(const float *query, uint64_t dim, void *reader_ctx) noexcept override {
      broken_ = false;
      out = QueryOut();
      out.row = current_row;
      try {
        begin_query(query, dim, reader_ctx);
      } catch (const std::exception &e) {
        hook_error("on_query_begin", e);
      }
    }
    void on_expand(uint32_t id, float routing_dist, const char *record, uint64_t node_len,
                   uint32_t loc_in_page) noexcept override {
      if (broken_)
        return;
      try {
        expand(id, routing_dist, record, node_len, loc_in_page);
      } catch (const std::exception &e) {
        hook_error("on_expand", e);
      }
    }
    void on_traversal_end(const pipeann::TraversalEnd &end) noexcept override {
      if (broken_)
        return;
      try {
        traversal_end(end);
      } catch (const std::exception &e) {
        hook_error("on_traversal_end", e);
      }
    }
    bool finish(uint64_t k, uint32_t *res_ids, float *res_dists, size_t *returned) noexcept override {
      if (broken_)
        return false;
      try {
        return finish_query(k, res_ids, res_dists, returned);
      } catch (const std::exception &e) {
        hook_error("finish", e);
        return false;
      }
    }

   private:
    void hook_error(const char *where, const std::exception &e) {
      broken_ = true;
      add_fail((std::string("exception:") + where + ":" + e.what()).c_str());
    }
    void begin_query(const float *query, uint64_t dim, void *reader_ctx) {
      need(dim == uint64_t(rt_dim()), "dimension");
      std::memcpy(query_copy_.data(), query, rt_raw_bytes());
      query_ = query_copy_.data();
      ring_ = static_cast<io_uring *>(reader_ctx);
      slot_store_.clear();
      have_.clear();
      reader_.ring = ring_;
      if (sh_.score == ScoreSource::Refined)
        prepare(query_);
    }
    void expand(uint32_t id, float routing_dist, const char *record, uint64_t node_len, uint32_t loc_in_page) {
      out.ids.push_back(id);
      out.adc.push_back(routing_dist);
      out.loc_in_page.push_back(uint8_t(loc_in_page));
      out.from_gather.push_back(0);
      const uint32_t slot = sh_.code.slot;
      if (sh_.score == ScoreSource::Pq) {
        resolver::Operand o;
        o.score = double(routing_dist);
        o.g_add = double(routing_dist);
        o.valid = std::isfinite(o.score) ? fold::USABLE : fold::INVALID;
        have_.push_back(1);
        out.op.push_back(o);
        return;
      }
      const size_t k = have_.size();
      slot_store_.resize((k + 1) * slot);
      uint8_t *dst = slot_store_.data() + k * slot;
      bool have = false;
      if (sh_.source == Source::Page) {
        need(node_len == sh_.node.node_len && slot == sh_.node.slot_len, "record length");
        std::memcpy(dst, record + sh_.node.slot_offset, slot);
        have = true;
      }
      have_.push_back(have ? 1 : 0);
      out.op.push_back(have ? operand(dst, routing_dist) : resolver::Operand());
    }
    void traversal_end(const pipeann::TraversalEnd &end) {
      if (end.flagged_in_list != 0)
        add_fail("unexpanded_in_list");
      gather();
    }
    bool finish_query(uint64_t k, uint32_t *res_ids, float *res_dists, size_t *returned) {
      const size_t n = out.ids.size();
      if (n < K) {
        add_fail("pool_below_K");
        return false;
      }
      resolver::Pool p;
      p.n_q = uint16_t(n);
      p.dim = uint32_t(rt_dim());
      p.ids = out.ids;
      p.op = out.op;
      out.tau = resolver::upper_tail_quantile(sh_.delta / double(n));
      out.boxes = resolver::make_boxes(p, sh_.cfg.kernel, out.tau, sh_.code.margin);
      reader_.reset(query_);
      std::vector<uint8_t> read(n, 0);
      std::vector<double> exact(n, kNaN);
      const resolver::Observe callback = [&](size_t position, uint32_t id) {
        const double v = reader_.read(id);
        read[position] = 1;
        exact[position] = v;
        return v;
      };
      out.outcome = resolver::run_kernel(sh_.cfg, p, out.boxes, callback);
      out.reads_policy = reader_.count;
      const std::vector<size_t> &top = out.outcome.top;
      const size_t kk = std::min<size_t>(k, K);
      out.returned.resize(kk);
      for (size_t i = 0; i < kk; ++i) {
        const size_t pos = top[i];
        out.returned[i] = p.ids[pos];
        double d;
        if (read[pos])
          d = exact[pos];
        else if (out.boxes.feature_valid && std::isfinite(out.boxes.lower[pos]) && std::isfinite(out.boxes.upper[pos]))
          d = 0.5 * out.boxes.lower[pos] + 0.5 * out.boxes.upper[pos];
        else
          d = out.op[pos].score;
        res_ids[i] = p.ids[pos];
        if (res_dists)
          res_dists[i] = float(d);
      }
      *returned = kk;
      return true;
    }

    static constexpr size_t kGatherPages = 512, kGatherSubmit = 128;
    bool broken_ = false;
    void add_fail(const char *why) {
      if (!out.fail.empty())
        out.fail += ';';
      out.fail += why;
    }
    void gather() {
      std::vector<size_t> missing;
      for (size_t k = 0; k < have_.size(); ++k)
        if (!have_[k])
          missing.push_back(k);
      if (missing.empty())
        return;
      const uint32_t slot = sh_.code.slot;
      constexpr uint64_t page = fold::kPage;
      std::vector<uint64_t> pages;
      for (size_t k : missing) {
        const uint64_t off = fold::codes_slot_offset(out.ids[k], slot);
        for (uint64_t pg = off / page; pg <= (off + slot - 1) / page; ++pg)
          pages.push_back(pg);
      }
      std::sort(pages.begin(), pages.end());
      pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
      need(pages.size() <= kGatherPages, "fetch batch larger than the buffer");
      need(ring_ != nullptr, "no io_uring ring for the fetch");
      for (size_t first = 0; first < pages.size(); first += kGatherSubmit) {
        const size_t last = std::min(pages.size(), first + kGatherSubmit);
        for (size_t i = first; i < last; ++i) {
          io_uring_sqe *sqe = io_uring_get_sqe(ring_);
          need(sqe != nullptr, "io_uring sqe");
          io_uring_prep_read(sqe, sh_.codes_fd, gather_buf_ + i * page, page, pages[i] * page);
          sqe->user_data = 0;
        }
        const int submitted = io_uring_submit(ring_);
        need(submitted >= 0, "io_uring submit");
#ifdef PIPEANN_IO_COUNT
        for (int i = 0; i < submitted; ++i)
          pipeann::ioc::submitted(pipeann::ioc::Code, page, false);
#endif
        bool ok = submitted == int(last - first);
        for (int i = 0; i < submitted; ++i) {
          io_uring_cqe *cqe = nullptr;
          int rc;
          do {
            rc = io_uring_wait_cqe(ring_, &cqe);
          } while (rc == -EINTR);
          if (rc != 0) {
            ok = false;
            break;
          }
#ifdef PIPEANN_IO_COUNT
          pipeann::ioc::completed(pipeann::ioc::Code, cqe->res, false);
#endif
          ok = ok && cqe->res == int(page);
          io_uring_cqe_seen(ring_, cqe);
        }
        need(ok, "fetch read");
      }
      for (size_t k : missing) {
        const uint64_t off = fold::codes_slot_offset(out.ids[k], slot);
        uint8_t *dst = slot_store_.data() + k * slot;
        for (uint64_t b = 0; b < slot; ++b) {
          const uint64_t at = off + b, pg = at / page;
          const size_t i = size_t(std::lower_bound(pages.begin(), pages.end(), pg) - pages.begin());
          dst[b] = uint8_t(gather_buf_[i * page + (at % page)]);
        }
        have_[k] = 1;
        out.from_gather[k] = 1;
        out.op[k] = operand(dst, out.adc[k]);
      }
      out.gather_pages = pages.size();
    }

    const Shared &sh_;
    Reader reader_;
    residual::QueryCtx ctx_;
    std::array<double, fold::kCentroids> centroid_s2_{};
    std::vector<float> query_copy_ = std::vector<float>(rt_dim());
    const float *query_ = nullptr;
    io_uring *ring_ = nullptr;
    std::vector<uint8_t> slot_store_, have_;
    char *gather_buf_ = nullptr;
  };

  struct Engine {
    std::shared_ptr<AlignedFileReader> reader;
    std::unique_ptr<pipeann::SSDIndex<float>> index;
    pipeann::AbstractNeighbor<float> *nbr = nullptr;
    Engine(const std::string &prefix, uint32_t threads, bool tags, bool writes = false,
           const pipeann::IndexBuildParameters *insert_params = nullptr, uint32_t pq_rows = 0) {
      reader.reset(new LinuxAlignedFileReader());
      auto *pq = new pipeann::PQNeighbor<float>(pipeann::Metric::L2);
      pq->reserve(pq_rows);
      nbr = pq;
      pipeann::IndexBuildParameters params;
      if (insert_params != nullptr)
        params = *insert_params;
      params.max_nthreads = threads;
      index = std::make_unique<pipeann::SSDIndex<float>>(pipeann::Metric::L2, reader, nbr, tags, &params);
      need(index->load(prefix.c_str(), writes) == 0, "index load");
    }
  };

  inline fold::NodeLayout check_layout(const fold::Descriptor &d, const pipeann::SSDIndexMetadata<float> &meta) {
    need(meta.npoints == d.npoints && meta.data_dim == d.dim && meta.split, "graph geometry vs descriptor");
    need((meta.payload_len() > 0) == (d.layout == "piggyback"), "the graph and the descriptor name different layouts");
    if (d.layout != "piggyback")
      return fold::NodeLayout();
    const fold::NodeLayout l = fold::node_layout(d);
    need(meta.max_node_len == d.node_len && meta.nnodes_per_sector == d.nodes_per_page &&
             meta.payload_len() == d.slot_len && meta.adjacency_offset == l.adjacency_offset &&
             meta.payload_offset == l.slot_offset,
         std::string("record geometry vs descriptor (the descriptor declares ") + fold::order_name(d.record_order) +
             ")");
    return l;
  }
  inline std::string node_json(const fold::NodeLayout &l) {
    std::ostringstream s;
    s << "{\"record_order\":" << quote(fold::order_name(l.order)) << ",\"adjacency_offset\":" << l.adjacency_offset
      << ",\"slot_offset\":" << l.slot_offset << ",\"slot_len\":" << l.slot_len << ",\"node_len\":" << l.node_len
      << '}';
    return s.str();
  }

  inline std::vector<uint32_t> select_rows(uint32_t nrows, uint64_t begin, uint64_t limit) {
    need(begin < nrows, "query begin");
    const uint64_t end = limit ? std::min<uint64_t>(nrows, begin + limit) : nrows;
    std::vector<uint32_t> rows;
    for (uint64_t r = begin; r < end; ++r)
      rows.push_back(uint32_t(r));
    return rows;
  }

  inline std::vector<int> parse_cpus(const std::string &s) {
    std::vector<int> c;
    std::istringstream in(s);
    std::string x;
    while (std::getline(in, x, ',')) {
      const auto dash = x.find('-');
      if (dash == std::string::npos)
        c.push_back(std::stoi(x));
      else
        for (int i = std::stoi(x.substr(0, dash)); i <= std::stoi(x.substr(dash + 1)); ++i)
          c.push_back(i);
    }
    return c;
  }

  struct Truth {
    std::vector<uint32_t> ids;
    size_t n = 0, k = 0;
    explicit Truth(const std::string &path) {
      uint32_t *ids_raw = nullptr;
      float *dists = nullptr;
      pipeann::load_truthset(path, ids_raw, dists, n, k);
      ids.assign(ids_raw, ids_raw + n * k);
      delete[] ids_raw;
      delete[] dists;
      need(k >= K, "ground truth of fewer than 10 neighbors: " + path);
    }
    double recall(uint32_t row, const std::vector<uint32_t> &returned) const {
      need(row < n, "query row outside the ground truth");
      const auto first = ids.begin() + size_t(row) * k;
      size_t hit = 0;
      for (uint32_t id : returned)
        hit += std::count(first, first + K, id) != 0;
      return double(hit) / double(K);
    }
  };

  inline std::vector<QueryOut> run_queries(Engine &e, const Shared &sh, const std::vector<uint32_t> &rows,
                                           uint32_t threads, const std::vector<int> &cpus, rusage *usage_timed,
                                           double *wall_timed) {
    const Traversal tr = sh.traversal;
    need(tr.L >= kMinL && tr.L <= kMaxL && tr.width >= 1 && tr.width <= kMaxWidth,
         "traversal settings (--L, --width-cap) are not set");
    std::vector<QueryOut> outs(rows.size());
    std::vector<std::string> errors(rows.size());
    std::atomic<bool> pin_failed(false), ring_failed(false);
    Clock::time_point begin, end;
    rusage u0{}, u1{};
#pragma omp parallel num_threads(int(threads))
    {
      const int worker = omp_get_thread_num();
      if (!pin(cpus, worker))
        pin_failed = true;
      {
        const auto *ring = static_cast<const io_uring *>(e.reader->get_ctx(0));
        if (ring == nullptr || (ring->flags & IORING_SETUP_SQPOLL) != 0)
          ring_failed = true;
      }
      Sink sink(sh);
      pipeann::bind_thread_sink(&sink);
      std::vector<uint32_t> ids(K);
      std::vector<float> dists(K);
#pragma omp barrier
#pragma omp single
      {
        getrusage(RUSAGE_SELF, &u0);
        begin = Clock::now();
      }
#pragma omp for schedule(dynamic, 1)
      for (int64_t i = 0; i < int64_t(rows.size()); ++i) {
        try {
          sink.current_row = rows[size_t(i)];
          pipeann::QueryStats st;
          const auto t0 = Clock::now();
          e.index->pipe_search(sh.queries + size_t(rows[size_t(i)]) * rt_dim(), K, 0, tr.L, ids.data(), dists.data(),
                               tr.width, &st);
          const auto t1 = Clock::now();
          QueryOut q = std::move(sink.out);
          q.row = rows[size_t(i)];
          q.e2e_us = us_since(t0, t1);
          q.stats = st;
          outs[size_t(i)] = std::move(q);
        } catch (const std::exception &ex) {
          errors[size_t(i)] = ex.what();
        }
      }
#pragma omp single
      {
        end = Clock::now();
        getrusage(RUSAGE_SELF, &u1);
      }
      pipeann::bind_thread_sink(nullptr);
    }
    for (size_t i = 0; i < errors.size(); ++i)
      need(errors[i].empty(), "query row " + std::to_string(rows[i]) + ": " + errors[i]);
    need(!pin_failed, "worker pinning failed");
    need(!ring_failed, "worker io_uring ring missing or opened with SQPOLL");
    if (usage_timed)
      *usage_timed = usage_delta(u0, u1);
    if (wall_timed)
      *wall_timed = std::chrono::duration<double>(end - begin).count();
    return outs;
  }

  inline uint64_t bounded(const Args &args, const char *k, uint64_t lo, uint64_t hi) {
    const std::string v = args.req(k);
    need(!v.empty() && v.size() <= 19 && std::all_of(v.begin(), v.end(), [](char c) { return c >= '0' && c <= '9'; }),
         std::string(k) + " takes a whole number, got " + v);
    const uint64_t x = std::stoull(v);
    need(x >= lo && x <= hi,
         std::string(k) + " " + v + " is outside [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return x;
  }
  inline Traversal traversal_args(const Args &args) {
    Traversal t;
    t.L = uint32_t(bounded(args, "--L", kMinL, kMaxL));
    t.width = uint32_t(bounded(args, "--width-cap", 1, kMaxWidth));
    return t;
  }
  struct PolicyChoice {
    resolver::Config cfg;
    std::string policy = "resolver";
    uint32_t depth = 0;
    ScoreSource score = ScoreSource::Refined;
  };
  inline PolicyChoice policy_args(const Args &args, double delta) {
    PolicyChoice p;
    p.policy = args.str("--rerank", "resolver");
    need(p.policy == "resolver" || p.policy == "fixed-depth", "--rerank resolver|fixed-depth");
    const std::string score = args.str("--estimate", "refined");
    need(score == "refined" || score == "pq", "--estimate refined|pq");
    p.score = score == "pq" ? ScoreSource::Pq : ScoreSource::Refined;
    if (p.policy == "fixed-depth") {
      p.depth = uint32_t(bounded(args, "--depth", uint64_t(K), 65535));
      p.cfg.kernel = resolver::Kernel::FixedDepth;
      p.cfg.prefix = p.depth;
    } else {
      need(!args.has("--depth"), "--depth needs --rerank fixed-depth");
      need(p.score == ScoreSource::Refined,
           "--estimate pq needs --rerank fixed-depth (the resolver needs the residual codes)");
      need(delta > 0 && delta < 1, "--delta outside (0, 1)");
      p.cfg.kernel = resolver::Kernel::DistanceBox;
    }
    return p;
  }
  inline std::string policy_json(const PolicyChoice &pc) {
    std::ostringstream s;
    s << ",\"rerank\":" << quote(pc.policy)
      << ",\"depth\":" << (pc.policy == "fixed-depth" ? std::to_string(pc.depth) : "null")
      << ",\"estimate\":" << quote(score_source_name(pc.score));
    return s.str();
  }

  struct RunInputs {
    CodeSpec code;
    fold::Descriptor desc;
    fold::Digests digests;
    Matrix queries, centroids;
    std::unique_ptr<File> raw, codes;
  };

  inline std::string dump_query_line(const QueryOut &o, double recall) {
    std::ostringstream s;
    s << std::setprecision(17);
    s << o.row << '\t' << o.ids.size() << '\t' << (std::isnan(o.tau) ? "NA" : number(o.tau)) << '\t' << o.stats.n_ios
      << '\t' << o.gather_pages << '\t' << o.reads_policy << '\t' << o.outcome.resolved << '\t' << o.outcome.read_all
      << '\t' << o.outcome.failed_interval << '\t' << o.boxes.feature_valid << '\t' << (o.fail.empty() ? "-" : o.fail)
      << '\t';
    for (size_t i = 0; i < o.returned.size(); ++i)
      s << (i ? ";" : "") << o.returned[i];
    s << '\t' << number(o.e2e_us) << '\t' << (std::isnan(recall) ? "NA" : number(recall)) << '\n';
    return s.str();
  }
  constexpr const char *kQueryHeader =
      "query_row\tn_q\ttau\ttraversal_sectors\tfetch_pages\traw_reads\tresolved\tread_all\tfailed_interval\t"
      "intervals_valid\tfail\treturned_ids\te2e_us\trecall10\n";

  inline double margin_arg(const Args &args) {
    const double m = args.f("--margin", 1e-5);
    need(std::isfinite(m) && m > 0, "--margin takes a positive value");
    return m;
  }
  inline Matrix centroids_arg(const Args &args, int anchor) {
    if (!args.has("--centroids")) {
      need(anchor == fold::PQ, "the centroid anchor needs --centroids");
      return Matrix();
    }
    Matrix m = load_fbin(args.req("--centroids"), rt_dim());
    need(m.rows == fold::kCentroids, "16 centroids");
    return m;
  }
  inline void check_digests(const fold::Digests &g, const std::string &prefix, const Args &args, int anchor) {
    need(sha256(read_text(prefix + "_pq_pivots.bin")) == g.pq_pivots,
         prefix + "_pq_pivots.bin is not the PQ pivot file the index was built with");
    need(anchor == fold::PQ || sha256(read_text(args.req("--centroids"))) == g.centroids,
         "--centroids is not the centroid file the index was built with");
  }
  inline void check_rotation(const rotation::Rotation &r, const fold::Descriptor &d, const fold::Digests &g) {
    need(sha256(fold::code_header(r, d.npoints, int(d.bits))) == g.code_header,
         "the rotation this build makes from rotation_seed is not the one in the index's code header");
  }
  inline void load_run_inputs(const Args &args, RunInputs &in, const std::string &prefix) {
    in.desc = fold::read_descriptor(prefix + ".frugalann.json");
    in.digests = fold::read_digests(prefix + ".frugalann.json");
    set_dim(in.desc.dim);
    in.code = CodeSpec::make(in.desc.anchor, int(in.desc.bits), margin_arg(args));
    in.queries = load_fbin(args.req("--queries"), rt_dim());
    in.centroids = centroids_arg(args, in.desc.anchor);
    check_digests(in.digests, prefix, args, in.desc.anchor);
  }
  inline void open_run_payload(RunInputs &in, const std::string &prefix, const pipeann::SSDIndexMetadata<float> &meta) {
    in.raw = std::make_unique<File>(prefix + "_vec.index", O_RDONLY | O_DIRECT);
    need(in.raw->bytes == kRawHeader + meta.npoints * rt_raw_slot(), "raw vector file extent");
    if (in.desc.layout == "separate") {
      in.codes = std::make_unique<File>(prefix + ".codes.bin", O_RDONLY | O_DIRECT);
      need(in.codes->bytes == fold::codes_file_bytes(meta.npoints, in.code.slot), "codes extent");
    }
  }
  inline PolicyChoice configure_shared(const Args &args, RunInputs &in, Shared &sh) {
    sh.code = in.code;
    sh.rotation = rotation::make_rotation(rt_dim(), in.desc.rotation_seed);
    check_rotation(sh.rotation, in.desc, in.digests);
    sh.centroids = in.centroids.values;
    sh.queries = in.queries.values.data();
    sh.source = in.desc.layout == "piggyback" ? Source::Page : Source::Codes;
    sh.raw_fd = in.raw->fd;
    sh.codes_fd = in.codes ? in.codes->fd : -1;
    sh.delta = args.f("--delta", 0.001);
    const PolicyChoice pc = policy_args(args, sh.delta);
    sh.cfg = pc.cfg;
    sh.score = pc.score;
    return pc;
  }

}  // namespace query
