#include "kmer_cpp.h"

#include <cstdint>

void kmer_position_frequency(
    const std::int8_t* codes, std::int32_t chrom_len,
    const std::int32_t* starts, const std::int8_t* strands, std::int32_t n_pos,
    std::int32_t k, std::int32_t window,
    std::int32_t* out) {
    if (k < 1 || k > 15) return;
    std::int64_t n_kmers = 1;
    for (std::int32_t i = 0; i < k; ++i) n_kmers *= 4;

    // Precompute powers of four for the base-4 k-mer index.
    std::int64_t pow4[16];
    pow4[0] = 1;
    for (std::int32_t i = 1; i <= k; ++i) pow4[i] = pow4[i - 1] * 4;

    for (std::int32_t p = 0; p < n_pos; ++p) {
        std::int32_t base = starts[p];
        bool minus = strands[p] == 1;

        // Rolling k-mer index across the window (base-4), with recomputation
        // whenever a window contains an N or runs past the chromosome end.
        std::int64_t idx = 0;
        bool valid = false;

        for (std::int32_t j = 0; j < window; ++j) {
            // recompute idx for offset j
            std::int64_t idx_j = 0;
            bool ok = true;
            for (std::int32_t t = 0; t < k; ++t) {
                std::int32_t pos = base + j + t;
                std::int32_t c = (pos < 0 || pos >= chrom_len) ? -1 : codes[pos];
                if (c < 0) { ok = false; break; }
                idx_j += c * pow4[k - 1 - t];
            }
            if (ok) {
                std::int32_t col = minus ? (window - 1 - j) : j;
                out[idx_j * window + col] += 1;
            }
            // keep idx_j as the running value for the next offset
            idx = idx_j;
            valid = ok;
        }
        (void)idx;
        (void)valid;
    }
}
