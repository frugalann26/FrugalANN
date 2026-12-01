#include "search_core.h"

#include "fold_encode.h"
#include "nbr/pq_table.h"

namespace accuracy {
  using namespace query;
  constexpr const char *kVersion = "accuracy_frugalann 1";
  constexpr std::array<double, 7> kDeltas{1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1};
  constexpr uint32_t kOperandBytes = 52;

  // pools.bin and operands.bin from search_frugalann run --write-pools 1
  struct Capture {
    std::string pools, operands;
    uint64_t n = 0;
    uint32_t dim = 0;
    int anchor = 0, bits = 0;
    std::vector<uint32_t> rows;
    std::vector<std::vector<uint32_t>> ids;
    std::vector<std::vector<float>> pq;
    std::vector<const uint8_t *> ops;
  };
  Capture load_capture(const std::string &pool_path, const std::string &op_path) {
    Capture c;
    c.pools = read_text(pool_path);
    c.operands = read_text(op_path);
    const auto *p = reinterpret_cast<const uint8_t *>(c.pools.data());
    const auto *o = reinterpret_cast<const uint8_t *>(c.operands.data());
    const size_t np = c.pools.size(), no = c.operands.size();
    need(np >= 64 && std::memcmp(p, "RFPOOL1", 8) == 0 && get<uint32_t>(p + 8) == 64, pool_path + ": not a pool file");
    need(no >= 64 && std::memcmp(o, "RFOPER1", 8) == 0 && get<uint32_t>(o + 8) == 64 &&
             get<uint32_t>(o + 36) == kOperandBytes,
         op_path + ": not an operand file");
    need(o[35] == 0, op_path + " holds PQ distances (--estimate pq), not the refined estimates");
    c.n = get<uint64_t>(p + 24);
    c.dim = get<uint32_t>(p + 32);
    c.anchor = o[33];
    c.bits = o[34];
    need((c.anchor == fold::PQ || c.anchor == fold::CENTROID) && c.bits >= 1 && c.bits <= 4, "operand anchor or bits");
    std::map<uint32_t, std::pair<const uint8_t *, uint16_t>> by_row;
    size_t at = 64;
    for (uint32_t q = 0, nq = get<uint32_t>(o + 12); q < nq; ++q) {
      need(at + 6 <= no, "operand record header");
      const uint16_t k = get<uint16_t>(o + at + 4);
      need(at + 6 + size_t(kOperandBytes) * k <= no, "operand record extent");
      need(by_row.emplace(get<uint32_t>(o + at), std::make_pair(o + at + 6, k)).second, "duplicate operand row");
      at += 6 + size_t(kOperandBytes) * k;
    }
    need(at == no, "operand file trailing bytes");
    at = 64;
    for (uint32_t q = 0, nq = get<uint32_t>(p + 12); q < nq; ++q) {
      need(at + 6 <= np, "pool record header");
      const uint32_t row = get<uint32_t>(p + at);
      const uint16_t k = get<uint16_t>(p + at + 4);
      need(at + 6 + 8ull * k <= np, "pool record extent");
      const auto it = by_row.find(row);
      need(it != by_row.end() && it->second.second == k,
           "the operand file has no record of " + std::to_string(k) + " members for query row " + std::to_string(row));
      c.rows.push_back(row);
      c.ids.emplace_back(k);
      c.pq.emplace_back(k);
      for (uint32_t j = 0; j < k; ++j) {
        c.ids.back()[j] = get<uint32_t>(p + at + 6 + 4 * j);
        c.pq.back()[j] = get<float>(p + at + 6 + 4ull * k + 4 * j);
      }
      c.ops.push_back(it->second.first);
      by_row.erase(it);
      at += 6 + 8ull * k;
    }
    need(at == np && by_row.empty(), "the pool and operand files hold different query rows");
    return c;
  }

  bool same(const resolver::Operand &o, const uint8_t *saved) {
    const double v[6] = {o.score, o.f_add, o.f_rescale, o.g_add, o.rho2, o.w2};
    for (int i = 0; i < 6; ++i)
      if (dbits(v[i]) != dbits(get<double>(saved + 8 * i)))
        return false;
    return o.valid == saved[48];
  }
  bool usable(const resolver::Boxes &b, size_t i) {
    return std::isfinite(b.negative[i]) && b.negative[i] >= 0 && std::isfinite(b.positive[i]) && b.positive[i] >= 0 &&
           std::isfinite(b.lower[i]) && std::isfinite(b.upper[i]) && b.lower[i] <= b.upper[i];
  }
  std::string label(double delta) {
    std::ostringstream s;
    s << delta;
    return s.str();
  }
  template<class T>
  void join(std::ostream &s, const std::vector<T> &v) {
    for (size_t i = 0; i < v.size(); ++i)
      s << (i ? ";" : "") << v[i];
  }

  int run(const Args &args) {
    args.allow({"--index", "--queries", "--centroids", "--pools", "--operands", "--margin", "--workers", "--output"});
    const auto t0 = Clock::now();
    const std::string out = args.req("--output"), prefix = args.req("--index");
    need(!fs::exists(out), "output must be new");
    const Capture cap = load_capture(args.req("--pools"), args.req("--operands"));
    set_dim(cap.dim);
    const uint32_t D = uint32_t(rt_dim());
    const int bits = cap.bits, workers = int(args.u("--workers", 8));
    need(workers >= 1, "--workers takes a positive number");
    const double margin = margin_arg(args);
    const std::array<CodeSpec, 2> code{CodeSpec::make(fold::PQ, bits, margin),
                                       CodeSpec::make(fold::CENTROID, bits, margin)};
    const Matrix queries = load_fbin(args.req("--queries"), D), centroids = load_fbin(args.req("--centroids"), D);
    need(centroids.rows == fold::kCentroids, "16 centroids");
    const auto rot = rotation::make_rotation(int(D), fold::kRotationSeed);
    std::vector<float> rotated(centroids.values.size());
    for (uint32_t p = 0; p < fold::kCentroids; ++p)
      rotation::rotate_one(centroids.values.data() + size_t(p) * D, rot, rotated.data() + size_t(p) * D);
    pipeann::FixedChunkPQTable<float> pq(pipeann::Metric::L2);
    pq.load_pq_centroid_bin((prefix + "_pq_pivots.bin").c_str(), kChunks);
    need(pq.ndims == D, "PQ pivots of another dimension");
    const fold::PqView view{pq.tables, pq.centroid, pq.chunk_offsets, pq.ndims, pq.n_chunks};
    const File raw(prefix + "_vec.index", O_RDONLY | O_DIRECT), codes(prefix + "_pq_compressed.bin");
    const uint64_t slot = rt_raw_slot();
    need(raw.bytes == kRawHeader + cap.n * slot, "raw vector file extent");
    uint32_t shape[2]{};
    codes.read(0, shape, 8);
    need(codes.bytes == 8 + cap.n * kChunks && shape[0] == cap.n && shape[1] == kChunks, "PQ codes shape");

    std::vector<uint32_t> ids;
    for (size_t q = 0; q < cap.rows.size(); ++q) {
      need(cap.rows[q] < queries.rows && cap.ids[q].size() >= K,
           "query row " + std::to_string(cap.rows[q]) + ": outside --queries or a pool below K");
      ids.insert(ids.end(), cap.ids[q].begin(), cap.ids[q].end());
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    need(!ids.empty() && ids.back() < cap.n, "a pool member outside the index");
    const size_t nu = ids.size();
    std::vector<float> x(nu * D), rx(nu * D);
    std::vector<uint8_t> pqc(nu * kChunks);
    std::array<std::vector<uint8_t>, 2> slots;
    std::array<std::vector<double>, 2> rho2, alpha;
    for (int a = 0; a < 2; ++a) {
      slots[a].resize(nu * code[a].slot);
      rho2[a].resize(nu);
      alpha[a].resize(nu);
    }
    const auto encode = D == fold::kDim ? fold::encode_row : fold::encode_any;
    const double center = double(1U << (bits - 1)) - 0.5;
    std::vector<std::string> errors(workers);
#pragma omp parallel num_threads(workers)
    {
      std::string &error = errors[size_t(omp_get_thread_num())];
      uint8_t *buf = nullptr;
      if (posix_memalign(reinterpret_cast<void **>(&buf), 4096, slot) != 0)
        error = "aligned buffer";
      fold::RowScratch s(bits, D);
      fold::EncodeInputs in;
      in.rotation = &rot;
      in.pivots = centroids.values.data();
      in.rotated_pivots = rotated.data();
      in.pq = view;
      in.bits = bits;
#pragma omp for schedule(static)
      for (int64_t r = 0; r < int64_t(nu); ++r) {
        if (!error.empty())
          continue;
        try {
          raw.read(kRawHeader + ids[r] * slot, buf, slot);
          float *v = x.data() + r * D;
          std::memcpy(v, buf, size_t(D) * 4);
          uint8_t *c = pqc.data() + r * kChunks;
          codes.read(8 + uint64_t(ids[r]) * kChunks, c, kChunks);
          for (int a = 0; a < 2; ++a) {
            in.anchor = a;
            uint8_t *dst = slots[a].data() + r * code[a].slot;
            const fold::RowResult st = encode(in, v, c, s, dst);
            need(st.status == fold::ROW_OK, "raw vector " + std::to_string(ids[r]) + " does not encode");
            if (a == fold::PQ)
              std::copy(s.rx.begin(), s.rx.end(), rx.begin() + r * D);
            const float *base = a == fold::CENTROID ? rotated.data() + size_t(st.pivot) * D : s.rp.data();
            double r2 = 0, rz = 0, z2 = 0;
            for (uint32_t j = 0; j < D; ++j) {
              const double d = double(s.rx[j]) - double(base[j]);
              const double z = double(residual::unpack_one(dst, int(j), bits)) - center;
              r2 = std::fma(d, d, r2);
              rz = std::fma(d, z, rz);
              z2 = std::fma(z, z, z2);
            }
            rho2[a][r] = r2;
            alpha[a][r] = r2 > 0 ? rz / std::sqrt(r2 * z2) : kNaN;
          }
        } catch (const std::exception &e) {
          error = e.what();
        }
      }
      free(buf);
    }
    for (const std::string &e : errors)
      need(e.empty(), e);

    const size_t nq = cap.rows.size();
    std::vector<std::string> cand(nq), rows(nq), failures(nq);
    std::vector<uint64_t> mismatches(nq), unexplained(nq);
    auto one = [&](size_t qi, std::vector<float> &ref, std::vector<float> &rref) {
      const uint32_t row = cap.rows[qi];
      const std::vector<uint32_t> &pid = cap.ids[qi];
      const size_t n = pid.size();
      const float *q = queries.values.data() + size_t(row) * D;
      residual::QueryCtx ctx;
      residual::prepare_query(rotation::rot_params(rot), q, &ctx);
      std::array<double, fold::kCentroids> cs2{};
      for (uint32_t p = 0; p < fold::kCentroids; ++p)
        cs2[p] = residual::l2_scalar(q, centroids.values.data() + size_t(p) * D, D);
      std::vector<size_t> at(n), rank(n);
      std::vector<double> exact(n);
      for (size_t i = 0; i < n; ++i) {
        at[i] = size_t(std::lower_bound(ids.begin(), ids.end(), pid[i]) - ids.begin());
        exact[i] = residual::l2_scalar(q, x.data() + at[i] * D, D);
        need(std::isfinite(exact[i]) && exact[i] >= 0, "nonfinite exact distance");
      }
      const auto order = resolver::ranking(exact, pid);
      for (size_t i = 0; i < n; ++i)
        rank[order[i]] = i + 1;
      std::vector<size_t> truth(order.begin(), order.begin() + K);
      std::sort(truth.begin(), truth.end());
      std::ostringstream c, r;
      c << std::setprecision(17);
      r << std::setprecision(17);
      const size_t nd = kDeltas.size();
      for (int a = 0; a < 2; ++a) {
        const CodeSpec &cs = code[a];
        resolver::Pool pool;
        pool.n_q = uint16_t(n);
        pool.dim = D;
        pool.ids = pid;
        pool.op.resize(n);
        std::vector<double> s2(n), gamma(n), scale(n), lower(n * nd), upper(n * nd);
        std::vector<uint8_t> ok(n * nd), miss(n * nd);
        for (size_t i = 0; i < n; ++i) {
          const uint8_t *sl = slots[a].data() + at[i] * cs.slot;
          const fold::Trailer t = fold::read_trailer(sl, cs.rec_len, a);
          pool.op[i] = operand_of(ctx, sl, cs, t, a == fold::PQ ? cap.pq[qi][i] : float(cs2[t.pivot]));
          if (a == cap.anchor)
            mismatches[qi] += !same(pool.op[i], cap.ops[qi] + i * kOperandBytes);
          const float *base = rotated.data() + size_t(t.pivot) * D;
          if (a == fold::PQ) {
            residual::pq_inflate(pqc.data() + at[i] * kChunks, view, ref.data());
            rotation::rotate_one(ref.data(), rot, rref.data());
            base = rref.data();
          }
          const float *v = rx.data() + at[i] * D;
          double t2 = 0, rt = 0;
          for (uint32_t j = 0; j < D; ++j) {
            const double d = double(v[j]) - double(base[j]);
            const double e = double(ctx.rotated_q[j]) - double(base[j]);
            t2 = std::fma(e, e, t2);
            rt = std::fma(d, e, rt);
          }
          const double r2 = rho2[a][at[i]], al = alpha[a][at[i]];
          s2[i] = t2;
          gamma[i] = r2 > 0 && t2 > 0 ? rt / std::sqrt(r2 * t2) : kNaN;
          if (r2 == 0)
            scale[i] = 0;
          else if (r2 > 0 && t2 > 0 && al > 0 && al <= 1 && std::isfinite(gamma[i]))
            scale[i] = 2 * std::sqrt(r2 * t2) * std::sqrt(std::max(0.0, 1 - gamma[i] * gamma[i])) *
                       std::sqrt(std::max(0.0, 1 - al * al)) / al / std::sqrt(double(D - 1));
          else
            scale[i] = kNaN;
        }
        for (size_t di = 0; di < nd; ++di) {
          const double tau = resolver::upper_tail_quantile(kDeltas[di] / double(n));
          const resolver::Boxes b = resolver::make_boxes(pool, resolver::Kernel::DistanceBox, tau, cs.margin);
          size_t lm = 0, un = 0, la = 0, ua = 0, unavailable = 0;
          for (size_t i = 0; i < n; ++i) {
            const size_t k = i * nd + di;
            const bool v = usable(b, i);
            lower[k] = b.lower[i];
            upper[k] = b.upper[i];
            ok[k] = v;
            miss[k] = !v ? 0 : b.lower[i] > exact[i] ? 1 : b.upper[i] < exact[i] ? 2 : 0;
            unavailable += !v;
            if (v) {
              la += b.lower[i] > exact[i];
              ua += b.upper[i] < exact[i];
              lm += rank[i] <= K && b.lower[i] > exact[i];
              un += rank[i] > K && b.upper[i] < exact[i];
            }
          }
          std::vector<uint32_t> reads;
          const resolver::Outcome o = resolver::run_kernel(resolver::Config(), pool, b, [&](size_t i, uint32_t id) {
            need(i < n && pid[i] == id, "the resolver read outside the pool");
            reads.push_back(id);
            return exact[i];
          });
          need(o.top.size() == K && o.reads == reads.size(), "resolver outcome");
          std::vector<size_t> top = o.top;
          std::sort(top.begin(), top.end());
          std::vector<uint32_t> returned;
          size_t wrong = 0;
          for (size_t pos : o.top) {
            returned.push_back(pid[pos]);
            wrong += rank[pos] > K;
          }
          const bool error = top != truth;
          unexplained[qi] += error && lm + un == 0;
          r << row << '\t' << fold::anchor_name(a) << '\t' << label(kDeltas[di]) << '\t' << n << '\t' << lm << '\t'
            << un << '\t' << la << '\t' << ua << '\t' << unavailable << '\t' << b.feature_valid << '\t' << tau << '\t'
            << o.reads << '\t' << o.resolved << '\t' << o.read_all << '\t' << o.failed_interval << '\t' << error << '\t'
            << wrong << '\t';
          join(r, returned);
          r << '\t';
          join(r, reads);
          r << '\n';
        }
        for (size_t i = 0; i < n; ++i) {
          const resolver::Operand &o = pool.op[i];
          const double record_alpha = o.rho2 > 0 && o.w2 > 0 && o.f_rescale < 0
                                          ? -2 * std::sqrt(o.rho2) / (o.f_rescale * std::sqrt(o.w2))
                                          : kNaN;
          c << row << '\t' << pid[i] << '\t' << fold::anchor_name(a) << '\t' << rank[i] << '\t' << exact[i] << '\t'
            << o.score << '\t' << scale[i] << '\t' << std::sqrt(rho2[a][at[i]]) << '\t' << alpha[a][at[i]] << '\t'
            << s2[i] << '\t' << gamma[i] << '\t' << o.rho2 << '\t' << o.g_add << '\t' << record_alpha;
          for (size_t di = 0; di < nd; ++di) {
            const size_t k = i * nd + di;
            c << '\t' << lower[k] << '\t' << upper[k] << '\t' << int(ok[k]) << '\t' << int(miss[k]);
          }
          c << '\n';
        }
      }
      cand[qi] = c.str();
      rows[qi] = r.str();
    };
#pragma omp parallel num_threads(workers)
    {
      std::vector<float> ref(D), rref(D);
#pragma omp for schedule(dynamic, 1)
      for (int64_t qi = 0; qi < int64_t(nq); ++qi) {
        try {
          one(size_t(qi), ref, rref);
        } catch (const std::exception &e) {
          failures[size_t(qi)] = e.what();
        }
      }
    }
    for (size_t qi = 0; qi < nq; ++qi)
      need(failures[qi].empty(), "query row " + std::to_string(cap.rows[qi]) + ": " + failures[qi]);

    fs::create_directories(out);
    std::ofstream ct(out + "/candidates.tsv"), qt(out + "/queries.tsv");
    ct << "query_row\tid\tanchor\trank\texact\testimate\tscale\trho\talpha\ts2\tgamma\trecord_rho2\trecord_s2\t"
          "record_alpha";
    for (double d : kDeltas)
      for (const char *k : {"lower", "upper", "valid", "miss"})
        ct << '\t' << k << "_d" << label(d);
    ct << '\n';
    qt << "query_row\tanchor\tdelta\tn_q\tlower_member_failures\tupper_nonmember_failures\tlower_failures_all\t"
          "upper_failures_all\tunavailable\tintervals_valid\ttau\traw_reads\tresolved\tread_all\tfailed_interval\t"
          "selection_error\twrong_ids\treturned_ids\tread_ids\n";
    uint64_t candidates = 0, bad = 0, without = 0;
    for (size_t qi = 0; qi < nq; ++qi) {
      ct << cand[qi];
      qt << rows[qi];
      candidates += cap.ids[qi].size();
      bad += mismatches[qi];
      without += unexplained[qi];
    }
    ct.close();
    qt.close();
    need(!ct.fail() && !qt.fail(), "write " + out);
    std::ostringstream s;
    s << std::setprecision(17) << "{\"version\":" << quote(kVersion) << ",\"index\":" << quote(prefix)
      << ",\"pools\":" << quote(args.req("--pools")) << ",\"operands\":" << quote(args.req("--operands"))
      << ",\"queries\":" << nq << ",\"candidates\":" << candidates << ",\"vectors\":" << nu << ",\"dim\":" << D
      << ",\"bits\":" << bits << ",\"operand_anchor\":" << quote(fold::anchor_name(cap.anchor))
      << ",\"margin\":" << number(code[0].margin) << ",\"deltas\":[";
    for (size_t di = 0; di < kDeltas.size(); ++di)
      s << (di ? "," : "") << label(kDeltas[di]);
    s << "],\"operand_mismatches\":" << bad << ",\"errors_without_failure\":" << without << ",\"workers\":" << workers
      << ",\"seconds\":" << us_since(t0, Clock::now()) / 1e6 << "}\n";
    write_text(out + "/summary.json", s.str());
    std::cout << s.str();
    return bad == 0 && without == 0 ? 0 : 2;
  }

}  // namespace accuracy

int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--version") {
      std::cout << accuracy::kVersion << '\n';
      return 0;
    }
    need(argc >= 2 && std::string(argv[1]) == "run",
         "usage: accuracy_frugalann run --index PREFIX --queries FILE --centroids FILE --pools FILE --operands FILE "
         "--output DIR [--margin M] [--workers N]");
    return accuracy::run(Args(argc, argv));
  } catch (const std::exception &e) {
    std::cerr << "accuracy_frugalann: " << e.what() << '\n';
    return 1;
  }
}
