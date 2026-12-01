#include "common.h"
#include "fold_encode.h"
#include "rotation.h"
#include "nbr/pq_nbr.h"
#include "nbr/pq_table.h"

#include <array>
#include <filesystem>
#include <iostream>
#include <memory>

namespace {
  namespace fold = pipeann::fold;
  namespace rotation = pipeann::rotation;
  constexpr uint32_t CHUNKS = fold::kChunks, R = fold::kRange, PAGE = fold::kPage, ADJ = fold::kAdjacencyBytes,
                     PER = fold::kGraphNodesPerPage;

  std::array<uint8_t, PAGE> disk_header(const std::array<uint8_t, PAGE> &source, uint64_t N, uint32_t D,
                                        uint32_t record, uint32_t slots, fold::RecordOrder order) {
    std::array<uint8_t, PAGE> h{};
    need(get<uint32_t>(source.data()) >= 11 && get<uint32_t>(source.data() + 4) == 1, "graph metadata header");
    auto field = [&](int i) { return get<uint64_t>(source.data() + 8 + 8 * i); };
    need(field(0) == N && field(1) == D && field(3) == ADJ && field(4) == PER && field(9) == 1 && field(10) == D,
         "graph N/D/record/packing/split");
    need(field(6) == 0 && field(11) == 0, "graph attr/code length not zero");
    need(field(7) == R, "the graph's range is not 192");
    put<uint32_t>(h.data(), 13);
    put<uint32_t>(h.data() + 4, 1);
    const std::array<uint64_t, 13> v{N,        D, field(2), uint64_t(record),       slots, N, 0, R,
                                     field(8), 1, D,        uint64_t(record - ADJ), 0};
    for (size_t i = 0; i < v.size(); ++i)
      put<uint64_t>(h.data() + 8 + 8 * i, v[i]);
    fold::declare_record_order(h.data(), order, record - ADJ);
    return h;
  }
  // Writes the slots to their own file (OUT_PREFIX.codes.bin) next to a copy of the graph.
  int codes(const std::string &fold_prefix, const std::string &graph, const std::string &out) {
    fold::Descriptor d = fold::read_descriptor(fold_prefix + ".frugalann.json");
    need(d.layout == "piggyback", "the index is not of the piggyback layout");
    const fold::NodeLayout l = fold::node_layout(d);
    const uint64_t n = d.npoints, per = d.nodes_per_page, pages = (n + per - 1) / per, chunk = 4096;
    const File src(fold_prefix + "_disk.index");
    need(src.bytes == PAGE * (1 + pages), "index extent");
    File dst(out + ".codes.bin", O_CREAT | O_EXCL | O_WRONLY);
    std::vector<uint8_t> buf(chunk * PAGE), slots(chunk * per * d.slot_len);
    std::memcpy(buf.data(), "RFCODES1", 8);
    put<uint32_t>(buf.data() + 8, PAGE);
    put<uint32_t>(buf.data() + 12, d.slot_len);
    put<uint64_t>(buf.data() + 16, n);
    put<uint32_t>(buf.data() + 24, d.bits);
    put<uint32_t>(buf.data() + 28, uint32_t(d.anchor));
    put<uint32_t>(buf.data() + 32, d.dim);
    put<uint32_t>(buf.data() + 36, d.record_len);
    std::memset(buf.data() + 40, 0, PAGE - 40);
    dst.write(0, buf.data(), PAGE);
    for (uint64_t first = 0; first < pages; first += chunk) {
      const uint64_t count = std::min(chunk, pages - first), ids = std::min(count * per, n - first * per);
      src.read(PAGE * (1 + first), buf.data(), count * PAGE);
      for (uint64_t i = 0; i < ids; ++i)
        std::memcpy(slots.data() + i * d.slot_len,
                    buf.data() + (i / per) * PAGE + (i % per) * l.node_len + l.slot_offset, d.slot_len);
      dst.write(fold::codes_slot_offset(first * per, d.slot_len), slots.data(), ids * d.slot_len);
    }
    const uint64_t end = fold::codes_slot_offset(n, d.slot_len), total = fold::codes_file_bytes(n, d.slot_len);
    std::fill(buf.begin(), buf.end(), 0);
    dst.write(end, buf.data(), total - end);
    dst.sync();
    std::filesystem::copy_file(graph, out + "_disk.index");
    for (const char *suffix : {"_vec.index", "_pq_pivots.bin", "_pq_compressed.bin"})
      need(::link((fold_prefix + suffix).c_str(), (out + suffix).c_str()) == 0, std::string("link ") + suffix);
    d.layout = "separate";
    d.record_order = fold::RecordOrder::AdjacencyFirst;
    d.node_len = d.nodes_per_page = 0;
    write_text(out + ".frugalann.json", fold::to_json(d, fold::read_digests(fold_prefix + ".frugalann.json")));
    std::cout << "CODES n=" << n << " slot=" << d.slot_len << " bytes=" << total << "\n";
    return 0;
  }
  // copies ROWS (a 4 KiB header, then the rows) into OUT_PREFIX_vec.index, one 4 KiB-aligned slot per row
  int slots(const std::string &rows, const std::string &graph_path, const std::string &out) {
    const File src(rows), graph(graph_path);
    std::array<uint8_t, PAGE> h{};
    graph.read(0, h.data(), PAGE);
    const uint64_t n = get<uint64_t>(h.data() + 8), d = get<uint64_t>(h.data() + 16), row = d * 4,
                   slot = fold::raw_slot(d);
    need(n >= 1 && d >= 2 && d <= fold::kMaxDim && src.bytes == PAGE + n * row,
         rows + " is not a 4096-byte header and the graph's " + std::to_string(n) + " rows of " + std::to_string(d) +
             " floats");
    File dst(out + "_vec.index", O_CREAT | O_EXCL | O_WRONLY);
    constexpr uint64_t chunk = 1024;
    std::vector<uint8_t> in(chunk * row), buf(chunk * slot);
    src.read(0, buf.data(), PAGE);
    dst.write(0, buf.data(), PAGE);
    for (uint64_t first = 0; first < n; first += chunk) {
      const uint64_t c = std::min(chunk, n - first);
      src.read(PAGE + first * row, in.data(), c * row);
      std::fill(buf.begin(), buf.end(), 0);
      for (uint64_t i = 0; i < c; ++i)
        std::memcpy(buf.data() + i * slot, in.data() + i * row, row);
      dst.write(PAGE + first * slot, buf.data(), c * slot);
    }
    dst.sync();
    std::cout << "SLOTS n=" << n << " dim=" << d << " slot=" << slot << " bytes=" << dst.bytes << "\n";
    return 0;
  }
  int pq(const std::string &rows, const std::string &pivots, const std::string &out) {
    size_t n = 0, d = 0;
    pipeann::get_bin_metadata(rows, n, d);
    pipeann::FixedChunkPQTable<float> t(pipeann::Metric::L2);
    t.load_pq_centroid_bin(pivots.c_str(), CHUNKS);
    need(t.ndims == d, "PQ pivots of another dimension");
    pipeann::PQNeighbor<float> nbr(pipeann::Metric::L2);
    need(nbr.encode_file(rows, 256, CHUNKS, pivots, out) == 0, "PQ encoding");
    std::cout << "PQ n=" << n << " dim=" << d << " chunks=" << CHUNKS << "\n";
    return 0;
  }
}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 5 && std::string(argv[1]) == "codes")
      return codes(argv[2], argv[3], argv[4]);
    if (argc == 5 && std::string(argv[1]) == "slots")
      return slots(argv[2], argv[3], argv[4]);
    if (argc == 5 && std::string(argv[1]) == "pq")
      return pq(argv[2], argv[3], argv[4]);
    need(argc == 10 || argc == 11,
         "usage: build_frugalann RAW PQ_PIVOTS PQ_CODES CENTROIDS|- GRAPH OUT_PREFIX pq|centroid BITS "
         "code_first|adjacency_first [THREADS]\n       build_frugalann codes INDEX_PREFIX GRAPH OUT_PREFIX"
         "\n       build_frugalann slots ROWS GRAPH OUT_PREFIX\n       build_frugalann pq ROWS_BIN PQ_PIVOTS "
         "OUT_PQ_CODES");
    const std::string anchor_s = argv[7];
    need(anchor_s == "pq" || anchor_s == "centroid", "anchor pq|centroid");
    const int anchor = anchor_s == "centroid" ? fold::CENTROID : fold::PQ, bits = std::stoi(argv[8]);
    need(bits >= 1 && bits <= 4, "bits");
    const fold::RecordOrder order = fold::order_of(argv[9]);
    const int thread_count = argc == 11 ? std::stoi(argv[10]) : 1;
    need(thread_count >= 1, "THREADS must be positive");
    const bool have_centroids = std::string(argv[4]) != "-";
    need(have_centroids || anchor == fold::PQ, "the centroid anchor needs CENTROIDS");
    const File raw(argv[1]), pq_file(argv[3]), graph(argv[5]);
    std::array<uint8_t, PAGE> source_header{};
    graph.read(0, source_header.data(), PAGE);
    const uint64_t N = get<uint64_t>(source_header.data() + 8), dim = get<uint64_t>(source_header.data() + 16);
    need(N >= 1 && N <= 0x7fffffffULL, "graph npoints");
    need(dim >= 2 && dim <= fold::kMaxDim, "graph dimension");
    const uint32_t D = uint32_t(dim);
    const uint64_t row = fold::raw_slot(D) / 4;
    need(raw.bytes == PAGE + N * row * 4, "the raw vector file is not a 4096-byte header and one " +
                                              std::to_string(row * 4) +
                                              "-byte slot per graph point (build_frugalann slots writes it from rows)");
    need(pq_file.bytes == 8 + N * uint64_t(CHUNKS), "PQ codes extent");
    uint32_t shape[2]{};
    pq_file.read(0, shape, 8);
    need(shape[0] == N && shape[1] == CHUNKS, "PQ codes shape");
    need(graph.bytes == PAGE + ((N + PER - 1) / PER) * uint64_t(PAGE), "graph extent");
    pipeann::FixedChunkPQTable<float> pq(pipeann::Metric::L2);
    pq.load_pq_centroid_bin(argv[2], CHUNKS);
    need(pq.ndims == D, "PQ pivots of another dimension");
    std::vector<float> centroids(size_t(fold::kCentroids) * D), rotated(centroids.size());
    const auto rot = rotation::make_rotation(D, fold::kRotationSeed);
    if (have_centroids) {
      const File f(argv[4]);
      need(f.bytes == 8 + uint64_t(fold::kCentroids) * D * 4, "centroid extent");
      f.read(0, shape, 8);
      need(shape[0] == fold::kCentroids && shape[1] == D, "centroid shape");
      f.read(8, centroids.data(), centroids.size() * 4);
      for (uint32_t p = 0; p < fold::kCentroids; ++p)
        rotation::rotate_one(centroids.data() + size_t(p) * D, rot, rotated.data() + size_t(p) * D);
    }
    const int core = rotation::record_len(D, bits), trailer = int(fold::trailer_len(anchor)),
              node = ADJ + core + trailer;
    const int slots = PAGE / node;
    need(slots >= 1, "records per page");
    const std::string prefix = argv[6], disk_final = prefix + "_disk.index", hdr_final = prefix + ".code_header.bin",
                      desc_final = prefix + ".frugalann.json";
    File disk(disk_final + ".partial", O_CREAT | O_EXCL | O_WRONLY);
    File hdr(hdr_final + ".partial", O_CREAT | O_EXCL | O_WRONLY);
    File desc(desc_final + ".partial", O_CREAT | O_EXCL | O_WRONLY);
    const fold::NodeLayout layout = fold::node_layout(order, uint32_t(core + trailer));
    auto out_header = disk_header(source_header, N, D, uint32_t(node), uint32_t(slots), order);
    disk.write(0, out_header.data(), PAGE);
    const std::string rot_header = fold::code_header(rot, N, bits);
    hdr.write(0, rot_header.data(), rot_header.size());
    fold::EncodeInputs in;
    in.rotation = &rot;
    in.pivots = centroids.data();
    in.rotated_pivots = rotated.data();
    in.bits = bits;
    in.anchor = anchor;
    in.pq = fold::PqView{pq.tables, pq.centroid, pq.chunk_offsets, pq.ndims, pq.n_chunks};
    const auto encode = D == fold::kDim ? fold::encode_row : fold::encode_any;
    constexpr uint64_t BATCH = 1024;
    std::vector<float> x(BATCH * row);
    std::vector<uint8_t> codes(BATCH * uint64_t(CHUNKS)), graph_pages(((BATCH + PER - 1) / PER + 1) * uint64_t(PAGE));
    const size_t slot_len = size_t(core + trailer);
    std::vector<uint8_t> encoded(BATCH * slot_len), row_error(BATCH), row_invalid(BATCH), row_degenerate(BATCH);
    std::array<uint8_t, PAGE> page{};
    uint64_t page_no = 1, slot = 0, invalid = 0, degenerate = 0;
    for (uint64_t start = 0; start < N; start += BATCH) {
      const uint64_t count = std::min<uint64_t>(BATCH, N - start);
      raw.read(PAGE + start * row * 4, x.data(), count * row * 4);
      pq_file.read(8 + start * uint64_t(CHUNKS), codes.data(), count * CHUNKS);
      const uint64_t first = start / PER, last = (start + count - 1) / PER, npages = last - first + 1;
      graph.read(PAGE + first * PAGE, graph_pages.data(), npages * PAGE);
      std::fill(row_error.begin(), row_error.begin() + count, 0);
#pragma omp parallel num_threads(thread_count)
      {
        fold::RowScratch scratch(bits, D);
#pragma omp for schedule(static)
        for (int64_t ii = 0; ii < int64_t(count); ++ii) {
          const uint64_t i = uint64_t(ii);
          const fold::RowResult r =
              encode(in, x.data() + i * row, codes.data() + i * CHUNKS, scratch, encoded.data() + i * slot_len);
          row_error[i] = r.status;
          row_invalid[i] = r.invalid;
          row_degenerate[i] = r.degenerate;
        }
      }
      for (uint64_t i = 0; i < count; ++i) {
        const uint64_t id = start + i;
        need(row_error[i] == fold::ROW_OK, "nonfinite raw vector id=" + std::to_string(id));
        const uint8_t *adj = graph_pages.data() + (id / PER - first) * PAGE + (id % PER) * ADJ;
        need(get<uint16_t>(adj) <= R, "adjacency degree exceeds 192 id=" + std::to_string(id));
        invalid += row_invalid[i];
        degenerate += row_degenerate[i];
        fold::write_node(page.data() + slot * uint64_t(node), layout, adj, encoded.data() + i * slot_len);
        if (++slot == uint64_t(slots)) {
          disk.write(page_no * PAGE, page.data(), PAGE);
          ++page_no;
          slot = 0;
          page.fill(0);
        }
      }
      if ((start / BATCH) % 1024 == 1023 || start + count == N)
        std::cout << "encoded=" << start + count << "/" << N << "\n";
    }
    if (slot) {
      disk.write(page_no * PAGE, page.data(), PAGE);
      ++page_no;
    }
    const uint64_t expected = PAGE + ((N + slots - 1) / slots) * uint64_t(PAGE);
    need(disk.bytes == expected && page_no == 1 + (N + slots - 1) / slots, "index extent");
    fold::Descriptor d;
    d.record_order = order;
    d.anchor = anchor;
    d.bits = uint32_t(bits);
    d.dim = D;
    d.code_stride = uint32_t(rotation::code_stride(D, bits));
    d.record_len = uint32_t(core);
    d.trailer_len = uint32_t(trailer);
    d.slot_len = uint32_t(core + trailer);
    d.adjacency_bytes = ADJ;
    d.node_len = uint32_t(node);
    d.nodes_per_page = uint32_t(slots);
    d.npoints = N;
    d.encoder = "build_frugalann; threads=" + std::to_string(thread_count);
    fold::validate(d);
    const fold::Digests g{sha256(rot_header), anchor == fold::CENTROID ? sha256(read_text(argv[4])) : "",
                          sha256(read_text(argv[2]))};
    const auto descriptor = fold::to_json(d, g);
    desc.write(0, descriptor.data(), descriptor.size());
    disk.sync();
    hdr.sync();
    desc.sync();
    need(::rename((disk_final + ".partial").c_str(), disk_final.c_str()) == 0, "publish disk");
    need(::rename((hdr_final + ".partial").c_str(), hdr_final.c_str()) == 0, "publish header");
    need(::rename((desc_final + ".partial").c_str(), desc_final.c_str()) == 0, "publish descriptor");
    std::cout << "BUILD anchor=" << anchor_s << " bits=" << bits << " record_order=" << fold::order_name(order)
              << " n=" << N << " node=" << node << " nodes_per_page=" << slots << " threads=" << thread_count
              << " disk_bytes=" << expected << " invalid=" << invalid << " degenerate=" << degenerate << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "build_frugalann: " << e.what() << "\n";
    return 1;
  }
}
