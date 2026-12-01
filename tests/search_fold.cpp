#include "search_core.h"

namespace query {
  std::string pool_header(uint32_t n_queries, uint32_t L, uint32_t beam, uint64_t N, uint32_t m, uint64_t entry,
                          uint32_t range, uint32_t npp, uint32_t begin) {
    std::string h(64, '\0');
    auto *p = reinterpret_cast<uint8_t *>(h.data());
    std::memcpy(p, "RFPOOL1", 8);
    put<uint32_t>(p + 8, 64);
    put(p + 12, n_queries);
    put(p + 16, L);
    put(p + 20, beam);
    put(p + 24, N);
    put<uint32_t>(p + 32, uint32_t(rt_dim()));
    put(p + 36, begin);
    put(p + 40, n_queries);
    put(p + 44, m);
    put(p + 48, entry);
    put(p + 56, range);
    put(p + 60, npp);
    return h;
  }
  std::string pool_record(uint32_t row, const std::vector<uint32_t> &ids, const std::vector<float> &adc) {
    need(ids.size() == adc.size() && ids.size() <= 65535,
         "pool record of query row " + std::to_string(row) + " does not fit the u16 count");
    std::string rec(6 + 8 * ids.size(), '\0');
    auto *p = reinterpret_cast<uint8_t *>(rec.data());
    put(p, row);
    put<uint16_t>(p + 4, uint16_t(ids.size()));
    for (size_t j = 0; j < ids.size(); ++j) {
      put(p + 6 + 4 * j, ids[j]);
      put(p + 6 + 4 * ids.size() + 4 * j, adc[j]);
    }
    return rec;
  }

  constexpr uint32_t kOperandRecordBytes = 52;
  std::string operands_header(uint32_t n_queries, uint64_t n_candidates, const Traversal &tr, const CodeSpec &code,
                              ScoreSource score) {
    std::string h(64, '\0');
    auto *p = reinterpret_cast<uint8_t *>(h.data());
    std::memcpy(p, "RFOPER1", 8);
    put<uint32_t>(p + 8, 64);
    put(p + 12, n_queries);
    put(p + 16, n_candidates);
    put(p + 24, tr.L);
    put(p + 28, tr.width);
    p[32] = 1;
    p[33] = uint8_t(code.anchor);
    p[34] = uint8_t(code.bits);
    p[35] = score == ScoreSource::Pq ? 1 : 0;
    put(p + 36, kOperandRecordBytes);
    return h;
  }
  std::string operand_records(const QueryOut &o) {
    need(o.ids.size() <= 65535, "operand record of query row " + std::to_string(o.row) + " does not fit the u16 count");
    std::string r(6 + size_t(kOperandRecordBytes) * o.ids.size(), '\0');
    auto *p = reinterpret_cast<uint8_t *>(r.data());
    put(p, o.row);
    put<uint16_t>(p + 4, uint16_t(o.ids.size()));
    for (size_t k = 0; k < o.ids.size(); ++k) {
      const resolver::Operand x = k < o.op.size() ? o.op[k] : resolver::Operand();
      uint8_t *q = p + 6 + size_t(kOperandRecordBytes) * k;
      const double v[6] = {x.score, x.f_add, x.f_rescale, x.g_add, x.rho2, x.w2};
      std::memcpy(q, v, sizeof v);
      q[48] = x.valid;
      q[49] = k < o.loc_in_page.size() ? o.loc_in_page[k] : 0;
      q[50] = k < o.from_gather.size() ? o.from_gather[k] : 0;
      q[51] = 0;
    }
    return r;
  }
  std::string run_head(const char *schema, const std::string &prefix, const RunInputs &in, const Shared &sh,
                       const PolicyChoice &pc) {
    std::ostringstream s;
    s << std::setprecision(17);
    s << "{\"schema\":" << quote(schema) << ",\"version\":" << quote(VERSION) << ",\"index\":" << quote(prefix)
      << ",\"layout\":" << quote(in.desc.layout) << ",\"node\":" << node_json(sh.node)
      << ",\"anchor\":" << quote(fold::anchor_name(in.desc.anchor)) << ",\"bits\":" << in.desc.bits << policy_json(pc)
      << ",\"margin\":" << number(sh.code.margin) << ",\"delta\":" << number(sh.delta);
    return s.str();
  }

  int mode_run(const Args &args) {
    args.allow({"--output", "--index", "--margin", "--queries", "--centroids", "--workers", "--delta", "--query-begin",
                "--query-limit", "--cpus", "--gt", "--L", "--width-cap", "--rerank", "--depth", "--estimate",
                "--write-pools"});
    const std::string out = args.req("--output");
    need(!fs::exists(out), "output must be new");
    fs::create_directories(out);
    const Traversal tr = traversal_args(args);
    const std::string write_pools = args.str("--write-pools", "0");
    need(write_pools == "0" || write_pools == "1", "--write-pools 0|1");
    const std::string prefix = args.req("--index");
    RunInputs in;
    load_run_inputs(args, in, prefix);
    const uint32_t threads = uint32_t(args.u("--workers", 64));
    need(threads >= 1, "--workers takes a positive number");
    Engine e(prefix, threads, false);
    const auto &meta = e.index->meta_;
    Shared sh;
    sh.node = check_layout(in.desc, meta);
    open_run_payload(in, prefix, meta);
    const PolicyChoice pc = configure_shared(args, in, sh);
    sh.traversal = tr;
    const uint64_t begin = args.u("--query-begin", 0);
    const std::vector<uint32_t> rows = select_rows(in.queries.rows, begin, args.u("--query-limit", 0));
    rusage usage{};
    double wall = 0;
#ifdef PIPEANN_IO_COUNT
    const pipeann::ioc::Counts io0 = pipeann::ioc::snapshot();
#endif
    auto outs = run_queries(e, sh, rows, threads, parse_cpus(args.str("--cpus")), &usage, &wall);
#ifdef PIPEANN_IO_COUNT
    need(pipeann::ioc::write_window(out + "/io-query.json", io0, outs.size()), "write io-query.json");
#endif
    std::unique_ptr<Truth> gt;
    if (args.has("--gt"))
      gt = std::make_unique<Truth>(args.req("--gt"));
    std::ofstream tsv(out + "/queries.tsv");
    tsv << kQueryHeader;
    double recall_sum = 0;
    size_t recall_n = 0, failed = 0, reads_policy = 0, gather_pages = 0;
    double sectors = 0;
    std::vector<double> e2e;
    for (const QueryOut &o : outs) {
      double recall = kNaN;
      if (gt) {
        recall = gt->recall(o.row, o.returned);
        recall_sum += recall;
        ++recall_n;
      }
      failed += !o.fail.empty();
      reads_policy += o.reads_policy;
      gather_pages += o.gather_pages;
      sectors += o.stats.n_ios;
      e2e.push_back(o.e2e_us);
      tsv << dump_query_line(o, recall);
    }
    tsv.close();
    need(!tsv.fail(), "write queries.tsv");
    std::string pools_json = "null";
    if (write_pools == "1") {
      uint64_t candidates = 0;
      for (const QueryOut &o : outs)
        candidates += o.ids.size();
      std::string pools = pool_header(uint32_t(outs.size()), tr.L, tr.width, meta.npoints, kChunks, meta.entry_point,
                                      uint32_t(meta.range), uint32_t(meta.nnodes_per_sector), uint32_t(begin));
      std::string ops = operands_header(uint32_t(outs.size()), candidates, tr, in.code, pc.score);
      for (const QueryOut &o : outs) {
        pools += pool_record(o.row, o.ids, o.adc);
        ops += operand_records(o);
      }
      write_text(out + "/pools.bin", pools);
      write_text(out + "/operands.bin", ops);
      std::ostringstream w;
      w << "{\"pools\":" << quote(out + "/pools.bin") << ",\"operands\":" << quote(out + "/operands.bin")
        << ",\"queries\":" << outs.size() << ",\"candidates\":" << candidates << '}';
      pools_json = w.str();
    }
    std::sort(e2e.begin(), e2e.end());
    auto pct = [&](double p) {
      if (e2e.empty())
        return kNaN;
      const double at = (e2e.size() - 1) * p;
      const size_t lo = size_t(std::floor(at)), hi = size_t(std::ceil(at));
      return e2e[lo] + (e2e[hi] - e2e[lo]) * (at - lo);
    };
    std::ostringstream s;
    s << std::setprecision(17);
    s << run_head("search_frugalann.run 1", prefix, in, sh, pc) << ",\"L\":" << tr.L << ",\"width_cap\":" << tr.width
      << ",\"workers\":" << threads << ",\"cpus\":" << quote(args.str("--cpus")) << ",\"timed_queries\":" << outs.size()
      << ",\"failed_queries\":" << failed << ",\"wall_seconds\":" << wall
      << ",\"qps\":" << (wall > 0 ? double(outs.size()) / wall : 0.0)
      << ",\"process_cpu_seconds_timed\":" << cpu_seconds(usage) << ",\"max_rss_bytes\":" << usage.ru_maxrss * 1024ll
      << ",\"latency_us\":{\"mean\":"
      << (e2e.empty() ? kNaN : std::accumulate(e2e.begin(), e2e.end(), 0.0) / double(e2e.size()))
      << ",\"p50\":" << pct(0.5) << ",\"p99\":" << pct(0.99) << ",\"p99_9\":" << pct(0.999) << '}'
      << ",\"requested_bytes\":{\"traversal\":" << number(sectors * 4096) << ",\"fetch\":" << gather_pages * fold::kPage
      << ",\"raw\":" << reads_policy * rt_raw_slot() << '}' << ",\"raw_reads\":" << reads_policy
      << ",\"recall10\":" << (recall_n ? number(recall_sum / double(recall_n)) : "null")
      << ",\"write_pools\":" << pools_json << "}\n";
    write_text(out + "/summary.json", s.str());
    std::cout << s.str();
    return failed == 0 ? 0 : 2;
  }

}  // namespace query

int main(int argc, char **argv) {
  using namespace query;
  try {
    if (argc == 2 && std::string(argv[1]) == "--version") {
      std::cout << VERSION << '\n';
      return 0;
    }
    need(argc >= 2,
         "usage: search_frugalann run --index PREFIX --queries FILE --L L --width-cap W --output DIR [--option value "
         "...]");
    const std::string mode = argv[1];
    const Args args(argc, argv);
    if (mode == "run")
      return mode_run(args);
    throw std::runtime_error("unknown mode " + mode);
  } catch (const std::exception &e) {
    std::cerr << "search_frugalann: " << e.what() << '\n';
    return 1;
  }
}
