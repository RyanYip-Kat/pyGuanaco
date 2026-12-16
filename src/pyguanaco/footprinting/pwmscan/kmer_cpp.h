#pragma once

#include <cstdint>

// K-mer position frequency table (port of ArchR's kmerPositionFrequencyCpp).
//
// codes   : (chrom_len,) int8 nucleotide codes (0=A,1=C,2=G,3=T, -1=N).
// starts  : (n_pos,) int32 window start positions (motif centre - flank - k/2).
// strands : (n_pos,) int8  (0 = '+', 1 = '-').
// k       : k-mer length.
// window  : number of window offsets (2*flank + 1).
//
// Returns a (4^k × window) table: table[kmer, j] = # motifs with that k-mer at
// window offset j (strand-aware, '-' offsets reversed).
void kmer_position_frequency(
    const std::int8_t* codes, std::int32_t chrom_len,
    const std::int32_t* starts, const std::int8_t* strands, std::int32_t n_pos,
    std::int32_t k, std::int32_t window,
    std::int32_t* out);  // (4^k * window), zeroed by caller
