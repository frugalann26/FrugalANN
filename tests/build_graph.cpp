#include <string>

#include "nbr/nbr.h"
#include "utils/index_build_utils.h"
#include "utils.h"

int main(int argc, char **argv) {
  if (argc != 8) {
    std::cout << "Usage: " << argv[0] << " <data.bin (float)> <index_prefix> <R> <L> <PQ_bytes> <M (GB)> <T>"
              << std::endl;
    return 1;
  }
  pipeann::AbstractNeighbor<float> *nbr = pipeann::get_nbr_handler<float>(pipeann::Metric::L2, "pq");
  const bool ok = pipeann::build_disk_index<float>(argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4]),
                                                   std::stoi(argv[6]), std::stoi(argv[7]), std::stoi(argv[5]),
                                                   pipeann::Metric::L2, nullptr, nbr, nullptr, 0, 0, "", 0, 1500, true);
  delete nbr;
  return ok ? 0 : 1;
}
