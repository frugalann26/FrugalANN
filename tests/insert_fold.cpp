#include "search_core.h"

#include "fold_encode.h"
#include "insert_core.h"
#include "insert_encoder.h"
#include "pause.h"
#include "pq_prune.h"

namespace insert {
  using namespace query;
  constexpr const char *VERSION = "insert_frugalann 1";

#ifdef READ_ONLY_TESTS
  constexpr bool kUpdateProfile = false;
#else
  constexpr bool kUpdateProfile = true;
#endif

  inline std::unique_ptr<Sink> &thread_sink() {
    thread_local std::unique_ptr<Sink> holder;
    return holder;
  }

  struct Context {
    std::string prefix;
    fold::Descriptor desc;
    CodeSpec code;
    Matrix queries, centroids;
    std::unique_ptr<Engine> engine;
    std::unique_ptr<File> raw;
    const pipeann::FixedChunkPQTable<float> *pq = nullptr;
    Shared sh;
    PolicyChoice pc;
    uint64_t n0 = 0;
  };

  void open_context(Context &c, const Args &a, const fold::Descriptor &desc, bool writes,
                    const pipeann::IndexBuildParameters *ip, uint32_t threads, uint32_t pq_rows = 0) {
    c.prefix = a.req("--index");
    c.desc = desc;
    set_dim(c.desc.dim);
    need(c.desc.dim == fold::kDim && c.desc.layout == "piggyback",
         "insert_frugalann takes the piggyback layout of 4096-dimensional vectors");
    c.code = CodeSpec::make(c.desc.anchor, int(c.desc.bits), margin_arg(a));
    c.queries = load_fbin(a.req("--queries"), rt_dim());
    c.centroids = centroids_arg(a, c.desc.anchor);
    const fold::Digests digests = fold::read_digests(c.prefix + ".frugalann.json");
    check_digests(digests, c.prefix, a, c.desc.anchor);
    Shared &sh = c.sh;
    sh.code = c.code;
    sh.rotation = rotation::make_rotation(rt_dim(), c.desc.rotation_seed);
    check_rotation(sh.rotation, c.desc, digests);
    sh.centroids = c.centroids.values;
    sh.queries = c.queries.values.data();
    sh.delta = a.f("--delta", 0.001);
    c.pc = policy_args(a, sh.delta);
    sh.cfg = c.pc.cfg;
    sh.score = c.pc.score;
    sh.traversal = traversal_args(a);
    const uint64_t n = c.desc.npoints, pages = (n + c.desc.nodes_per_page - 1) / c.desc.nodes_per_page;
    need(
        File(c.prefix + "_vec.index").bytes == kRawHeader + n * rt_raw_slot() &&
            File(c.prefix + "_disk.index").bytes == fold::kPage * (1 + pages),
        "_vec.index or _disk.index does not match npoints: grow writes into --index, so restore it before another run");
    c.engine = std::make_unique<Engine>(c.prefix, threads, true, writes, ip, pq_rows);
    const auto &meta = c.engine->index->meta_;
    c.n0 = meta.npoints;
    sh.node = check_layout(c.desc, meta);
    c.raw = std::make_unique<File>(c.prefix + "_vec.index", O_RDONLY | O_DIRECT);
    sh.raw_fd = c.raw->fd;
    c.pq = c.engine->nbr->pq_table_ref();
    need(c.pq != nullptr && c.pq->ndims == uint64_t(rt_dim()) && c.pq->n_chunks == kChunks, "PQ table of the index");
  }

  class FoldEncoder final : public pipeann::InsertEncoder {
   public:
    explicit FoldEncoder(const Context &c) {
      rotated_.resize(c.centroids.values.size());
      for (uint32_t p = 0; p < c.centroids.rows; ++p)
        rotation::rotate_one(c.centroids.values.data() + size_t(p) * rt_dim(), c.sh.rotation,
                             rotated_.data() + size_t(p) * rt_dim());
      in_.rotation = &c.sh.rotation;
      in_.pivots = c.centroids.values.data();
      in_.rotated_pivots = rotated_.data();
      in_.pq = fold::PqView{c.pq->tables, c.pq->centroid, c.pq->chunk_offsets, c.pq->ndims, c.pq->n_chunks};
      in_.bits = int(c.desc.bits);
      in_.anchor = c.desc.anchor;
    }
    bool encode(const float *x, const uint8_t *code, uint8_t *slot) noexcept override {
      try {
        thread_local std::unique_ptr<fold::RowScratch> s;
        thread_local int s_bits = -1;
        if (!s || s_bits != in_.bits) {
          s.reset(new fold::RowScratch(in_.bits));
          s_bits = in_.bits;
        }
        return fold::encode_row(in_, x, code, *s, slot).status == fold::ROW_OK;
      } catch (...) {
        return false;
      }
    }

   private:
    std::vector<float> rotated_;
    fold::EncodeInputs in_;
  };

  std::unique_ptr<WorkerPool> make_search_pool(Context &c, uint32_t threads) {
    return std::make_unique<WorkerPool>(
        threads,
        [&c](uint32_t) {
          const auto *ring = static_cast<const io_uring *>(c.engine->reader->get_ctx(0));
          need(ring != nullptr && (ring->flags & IORING_SETUP_SQPOLL) == 0,
               "query worker ring missing or opened with SQPOLL");
          thread_sink().reset(new Sink(c.sh));
          pipeann::bind_thread_sink(thread_sink().get());
        },
        [&c](uint32_t) {
          pipeann::bind_thread_sink(nullptr);
          thread_sink().reset();
          c.engine->reader->deregister_thread();
        });
  }

  inline size_t search_once(Context &c, const Traversal &tr, const float *query, uint32_t *ids, float *dists,
                            pipeann::QueryStats *st) {
    return c.engine->index->pipe_search(query, K, 0, tr.L, ids, dists, tr.width, st);
  }

  std::vector<QueryOut> eval_queries(Context &c, WorkerPool &pool, const std::vector<uint32_t> &rows,
                                     const Traversal &tr, double *wall_s) {
    std::vector<QueryOut> outs(rows.size());
    const auto t0 = Clock::now();
    const WorkerPool::ItemFn fn = [&](uint32_t w, uint64_t i) {
      Sink &sink = *thread_sink();
      std::vector<uint32_t> ids(K);
      std::vector<float> dists(K);
      sink.current_row = rows[i];
      pipeann::QueryStats st;
      const auto a = Clock::now();
      search_once(c, tr, c.sh.queries + size_t(rows[i]) * rt_dim(), ids.data(), dists.data(), &st);
      const auto b = Clock::now();
      QueryOut q = std::move(sink.out);
      q.row = rows[i];
      q.e2e_us = us_since(a, b);
      q.stats = st;
      outs[i] = std::move(q);
    };
    pool.parallel_for(rows.size(), fn);
    if (wall_s)
      *wall_s = std::chrono::duration<double>(Clock::now() - t0).count();
    return outs;
  }

  void write_eval(Context &c, const std::vector<QueryOut> &outs, const std::string &dir, double wall_s) {
    fs::create_directories(dir);
    std::ofstream q(dir + "/queries.tsv"), t(dir + "/returned_tags.tsv");
    q << kQueryHeader;
    t << "query_row\treturned_tags\n";
    size_t failed = 0, reads = 0;
    for (const QueryOut &o : outs) {
      q << dump_query_line(o, kNaN);
      failed += !o.fail.empty();
      reads += o.reads_policy;
      t << o.row << '\t';
      for (size_t i = 0; i < o.returned.size(); ++i)
        t << (i ? ";" : "") << c.engine->index->id2tag(o.returned[i]);
      t << '\n';
    }
    need(q.good() && t.good(), "write queries.tsv and returned_tags.tsv");
    std::ostringstream s;
    s << "{\"queries\":" << outs.size() << ",\"failed\":" << failed << ",\"raw_reads\":" << reads
      << ",\"wall_s\":" << number(wall_s) << "}\n";
    write_text(dir + "/eval.json", s.str());
  }

  std::vector<uint32_t> query_rows(const Context &c, const Args &a) {
    return select_rows(c.queries.rows, a.u("--query-begin", 0), a.u("--query-limit", 0));
  }
  std::string traversal_json(const Traversal &tr) {
    std::ostringstream s;
    s << "\"query_L\":" << tr.L << ",\"query_width_cap\":" << tr.width;
    return s.str();
  }

  int mode_grow(const Args &a) {
    need(kUpdateProfile, "grow needs a build without READ_ONLY_TESTS");
    a.allow({"--index",         "--queries",       "--query-begin",    "--query-limit",  "--L",
             "--width-cap",     "--centroids",     "--margin",         "--delta",        "--rerank",
             "--depth",         "--estimate",      "--eval-workers",   "--output",       "--source",
             "--source-header", "--begin",         "--count",          "--step",         "--checkpoint-every",
             "--insert-L",      "--insert-width",  "--insert-workers", "--prune",        "--query-workers",
             "--window-gap-ms", "--settle-max-ms", "--pause-dir",      "--pause-idle-s", "--pause-steps"});
    const std::string out = a.req("--output");
    need(!fs::exists(out), "output must be new");
    fs::create_directories(out);
    const uint64_t n = a.u("--count", 0), begin = a.u("--begin", 0), step = a.u("--step", 10000),
                   every = a.u("--checkpoint-every", 10);
    const uint32_t ins = uint32_t(a.u("--insert-workers", 16)), srch = uint32_t(a.u("--query-workers", 64)),
                   evalt = uint32_t(a.u("--eval-workers", srch != 0 ? srch : 64));
    const uint32_t gap = uint32_t(a.u("--window-gap-ms", 0)), settle_max = uint32_t(a.u("--settle-max-ms", 120000));
    need(n >= 1 && step >= 1 && every >= 1 && ins >= 1 && evalt >= 1,
         "--count, --step, --checkpoint-every, --insert-workers and --eval-workers take positive numbers");
    pause::Options pz;
    pz.dir = a.str("--pause-dir", "");
    pz.steps = pause::parse_steps(a.str("--pause-steps", ""));
    pz.idle_s = a.f("--pause-idle-s", 7200);
    need(pz.idle_s > 0, "--pause-idle-s takes a positive number of seconds");
#ifdef PIPEANN_PQ_PRUNE
    const std::string prune = a.str("--prune", "pq");
    need(prune == "raw" || prune == "pq", "--prune raw|pq");
#else
    const std::string prune = a.str("--prune", "raw");
    need(prune == "raw", "--prune raw (pq needs the build with PIPEANN_PQ_PRUNE)");
#endif
    const fold::Descriptor desc = fold::read_descriptor(a.req("--index") + ".frugalann.json");
    pipeann::IndexBuildParameters ip;
    ip.L = uint32_t(bounded(a, "--insert-L", kMinL, kMaxL));
    ip.beam_width = uint32_t(a.u("--insert-width", 8));
    need(ip.beam_width >= 1 && ip.beam_width <= kMaxWidth, "--insert-width outside [1, 128]");
    Context c;
    open_context(c, a, desc, true, &ip, 2 * (ins + srch) + evalt + 8, uint32_t(desc.npoints + n));
    const Traversal tr = c.sh.traversal;
    FoldEncoder enc(c);
    c.engine->index->prune = prune == "pq" ? pipeann::Prune::Pq : pipeann::Prune::Raw;
    c.engine->index->encoder = &enc;
    RowSource src(a.req("--source"), a.u("--source-header", kRawHeader), uint32_t(rt_dim()));
    need(src.rows() >= begin + n, "--source holds fewer rows than --begin plus --count");
    auto &index = *c.engine->index;
    const auto t0 = Clock::now();
    const std::string device = device_of(c.prefix + "_disk.index");
    const std::function<uint64_t()> count = [&index]() { return uint64_t(index.cur_id.load()); };
    const std::vector<uint32_t> rows = query_rows(c, a);
    {
      std::ostringstream s;
      s << "{\"schema\":\"insert_frugalann.run 1\",\"version\":" << quote(VERSION) << ",\"index\":" << quote(c.prefix)
        << ",\"n0\":" << c.n0 << ",\"insert_begin_row\":" << begin << ",\"insert_count\":" << n << ",\"step\":" << step
        << ",\"checkpoint_every\":" << every << ",\"insert_workers\":" << ins << ",\"query_workers\":" << srch
        << ",\"eval_workers\":" << evalt << ",\"insert_L\":" << ip.L << ",\"insert_width\":" << ip.beam_width << ','
        << traversal_json(tr) << ",\"prune\":" << quote(prune)
        << ",\"anchor\":" << quote(fold::anchor_name(c.desc.anchor)) << ",\"bits\":" << c.desc.bits << policy_json(c.pc)
        << ",\"delta\":" << number(c.sh.delta) << ",\"margin\":" << number(c.code.margin)
        << ",\"node\":" << node_json(c.sh.node) << ",\"nodes_per_page\":" << index.meta_.nnodes_per_sector
        << ",\"window_gap_ms\":" << gap << ",\"settle_max_ms\":" << settle_max << ",\"device\":" << quote(device)
        << ",\"output_device\":" << quote(device_of(out)) << ",\"query_rows\":" << rows.size()
        << ",\"pq_capacity_rows\":" << (desc.npoints + n) << "}\n";
      write_text(out + "/run.json", s.str());
    }
    std::unique_ptr<WorkerPool> search_pool;
    if (srch != 0)
      search_pool = make_search_pool(c, srch);
    std::unique_ptr<WorkerPool> eval_pool_owned;
    if (evalt != srch)
      eval_pool_owned = make_search_pool(c, evalt);
    WorkerPool &eval_pool = eval_pool_owned ? *eval_pool_owned : *search_pool;
    WorkerPool insert_pool(ins, nullptr, [&c](uint32_t) {
      c.engine->reader->get_ctx();
      c.engine->reader->deregister_thread();
    });
    InsertRunner runner(src, insert_pool, t0, out);
    std::ofstream steps(out + "/steps.tsv");
    steps << "step\tfirst_row\trows\tinsert_wall_s\tinserts_per_s\twindows\twindow_queries\tbg_wait_ms\tsettle_ms\t"
             "dev_writes\tdev_sectors_written\tdev_reads\tdev_sectors_read\tcount\t"
             "proc_read_bytes\tproc_write_bytes\tt_start_us\tt_end_us\n";
#ifdef PIPEANN_IO_COUNT
    pipeann::ioc::Log io_log(out + "/io.tsv");
    io_log.row("load", 0, pipeann::ioc::Counts());
#endif
    auto checkpoint = [&](uint64_t k) {
#ifdef PIPEANN_IO_COUNT
      const pipeann::ioc::Counts io_e = pipeann::ioc::snapshot();
#endif
      double wall = 0;
      const auto outs = eval_queries(c, eval_pool, rows, tr, &wall);
      write_eval(c, outs, out + "/checkpoints/" + std::to_string(k), wall);
#ifdef PIPEANN_IO_COUNT
      io_log.row("eval", k, io_e);
#endif
    };
    checkpoint(0);
    const std::function<SearchOut(uint32_t, uint32_t)> search = [&](uint32_t, uint32_t row) {
      Sink &sink = *thread_sink();
      SearchOut o;
      uint32_t ids[K];
      float dists[K];
      sink.current_row = row;
      const size_t got = search_once(c, tr, c.sh.queries + size_t(row) * rt_dim(), ids, dists, nullptr);
      o.fail = !sink.out.fail.empty();
      o.nret = uint32_t(std::min<size_t>(got, 10));
      for (uint32_t k = 0; k < o.nret; ++k)
        o.ids[k] = index.id2tag(ids[k]);
      return o;
    };
    const InsertRunner::Fn insert = [&](const float *x, uint64_t row, uint32_t) {
      return uint32_t(index.insert_in_place(x, uint32_t(row)));
    };
    uint64_t seq = 0;
    double insert_wall_total = 0;
    const uint64_t nsteps = (n + step - 1) / step;
    for (uint64_t s = 0; s < nsteps; ++s) {
      const uint64_t r0 = begin + s * step, r1 = std::min(begin + n, r0 + step);
      const DiskStat d_a = disk_stat(device);
      const ProcIo p_a = proc_io();
#ifdef PIPEANN_IO_COUNT
      const pipeann::ioc::Counts io_a = pipeann::ioc::snapshot();
#endif
      std::atomic<bool> stop{false};
      std::vector<Window> windows;
      std::string search_error;
      std::thread searcher([&] {
        try {
          if (search_pool)
            windows = run_windows(*search_pool, rows, tr.L, gap, s + 1, seq, stop, search, count, t0);
        } catch (const std::exception &e) {
          search_error = e.what();
        }
      });
      const auto ia = Clock::now();
      std::vector<InsertRec> recs;
      std::string insert_error;
      try {
        recs = runner.run(r0, r1, insert);
      } catch (const std::exception &e) {
        insert_error = e.what();
      }
      const auto ie = Clock::now();
      const double insert_wall = std::chrono::duration<double>(ie - ia).count();
      insert_wall_total += insert_wall;
      stop = true;
      searcher.join();
      need(insert_error.empty(), insert_error);
      need(search_error.empty(), "query windows: " + search_error);
      const auto ba = Clock::now();
      index.wait_bg_idle();
      const double bg_ms = std::chrono::duration<double, std::milli>(Clock::now() - ba).count();
      const double settle_ms = settle(device, 2000, settle_max);
      const DiskStat d_b = disk_stat(device);
      const ProcIo p_b = proc_io();
#ifdef PIPEANN_IO_COUNT
      io_log.row("step", s + 1, io_a);
#endif
      append_inserts(out, recs);
      append_windows(out, windows);
      size_t wq = 0;
      for (const auto &w : windows)
        wq += w.queries.size();
      seq += windows.size();
      steps << (s + 1) << '\t' << r0 << '\t' << (r1 - r0) << '\t' << number(insert_wall) << '\t'
            << number(double(r1 - r0) / insert_wall) << '\t' << windows.size() << '\t' << wq << '\t' << number(bg_ms)
            << '\t' << number(settle_ms) << '\t' << (d_b.writes - d_a.writes) << '\t'
            << (d_b.sectors_written - d_a.sectors_written) << '\t' << (d_b.reads - d_a.reads) << '\t'
            << (d_b.sectors_read - d_a.sectors_read) << '\t' << count() << '\t' << (p_b.read_bytes - p_a.read_bytes)
            << '\t' << (p_b.write_bytes - p_a.write_bytes) << '\t' << uint64_t(us_since(t0, ia)) << '\t'
            << uint64_t(us_since(t0, ie)) << std::endl;
      if ((s + 1) % every == 0 || s + 1 == nsteps)
        checkpoint(s + 1);
      if (pz.at(s + 1))
        pause::serve(
            pz, s + 1, count(),
            [&](uint32_t L, const std::string &dir) {
              need(L >= kMinL && L <= kMaxL,
                   "pause evaluation at L " + std::to_string(L) + " outside the driver's L bounds");
              Traversal at = tr;
              at.L = L;
              double wall = 0;
              write_eval(c, eval_queries(c, eval_pool, rows, at, &wall), dir, wall);
              return wall;
            },
            [&]() { return us_since(t0, Clock::now()); });
    }
    need(steps.good(), "write steps.tsv");
#ifdef PIPEANN_IO_COUNT
    need(io_log.good(), "write io.tsv");
#endif
    std::ostringstream s;
    s << "{\"schema\":\"insert_frugalann.summary 1\",\"status\":\"COMPLETE\",\"count\":" << count()
      << ",\"inserted\":" << n << ",\"insert_wall_s\":" << number(insert_wall_total)
      << ",\"inserts_per_s\":" << number(double(n) / insert_wall_total) << policy_json(c.pc)
      << ",\"wall_s\":" << number(std::chrono::duration<double>(Clock::now() - t0).count());
    s << ",\"prune\":" << quote(prune);
#ifdef PIPEANN_PQ_PRUNE
    s << ",\"pq_prune\":{\"active\":" << (prune == "pq" ? "true" : "false")
      << ",\"raw_reads\":" << pipeann::pq_prune::g_raw_reads.load() << "}";
#endif
    s << "}\n";
    write_text(out + "/summary.json", s.str());
    eval_pool_owned.reset();
    search_pool.reset();
    return 0;
  }

  int mode_eval(const Args &a) {
    a.allow({"--output", "--index", "--margin", "--centroids", "--queries", "--query-begin", "--query-limit", "--delta",
             "--L", "--width-cap", "--eval-workers", "--rerank", "--depth", "--estimate"});
    const std::string out = a.req("--output");
    need(!fs::exists(out), "output must be new");
    const uint32_t threads = uint32_t(a.u("--eval-workers", 64));
    need(threads >= 1, "--eval-workers takes a positive number");
    Context c;
    open_context(c, a, fold::read_descriptor(a.req("--index") + ".frugalann.json"), false, nullptr, 2 * threads + 4);
    const Traversal tr = c.sh.traversal;
    auto pool = make_search_pool(c, threads);
    double wall = 0;
    const auto outs = eval_queries(c, *pool, query_rows(c, a), tr, &wall);
    write_eval(c, outs, out, wall);
    std::ostringstream s;
    s << "{\"schema\":\"insert_frugalann.eval 1\",\"version\":" << quote(VERSION)
      << ",\"profile\":" << quote(kUpdateProfile ? "update" : "search-only") << ",\"index\":" << quote(c.prefix)
      << ",\"npoints\":" << c.n0 << ',' << traversal_json(tr) << policy_json(c.pc) << ",\"eval_workers\":" << threads
      << ",\"anchor\":" << quote(fold::anchor_name(c.desc.anchor)) << ",\"bits\":" << c.desc.bits
      << ",\"margin\":" << number(c.code.margin) << ",\"node\":" << node_json(c.sh.node) << "}\n";
    write_text(out + "/run.json", s.str());
    pool.reset();
    return 0;
  }
}  // namespace insert

int main(int argc, char **argv) {
  using namespace insert;
  try {
    need(argc >= 2,
         "usage: insert_frugalann grow --index PREFIX --queries FILE --L L --width-cap W --source FILE --begin ROW "
         "--count N --insert-L L --output DIR [--option value ...]\n"
         "       insert_frugalann eval --index PREFIX --queries FILE --L L --width-cap W --output DIR [--option value "
         "...]\n"
         "grow writes its inserts into the files of --index");
    const std::string mode = argv[1];
    if (mode == "--version") {
      std::cout << "{\"version\":\"" << insert::VERSION << "\",\"profile\":\""
                << (kUpdateProfile ? "update" : "search-only") << "\"}\n";
      return 0;
    }
    const Args args(argc, argv);
    if (mode == "grow")
      return mode_grow(args);
    if (mode == "eval")
      return mode_eval(args);
    throw std::runtime_error("unknown mode " + mode);
  } catch (const std::exception &e) {
    std::cerr << "insert_frugalann: " << e.what() << '\n';
    return 1;
  }
}
