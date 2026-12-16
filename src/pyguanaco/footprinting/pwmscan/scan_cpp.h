#pragma once

#include <cstdint>
#include <vector>

// One (peak, PWM) match record.
struct PwmMatch {
    std::uint32_t peak;  // peak index
    std::uint32_t pwm;   // PWM index
};

// One motif-match *position* record (both strands are scanned).
struct PwmPos {
    std::uint32_t peak;    // peak index
    std::uint32_t pwm;     // PWM index
    std::int32_t offset;   // motif start relative to the peak start (bp)
    std::int8_t strand;    // 0 = '+', 1 = '-'
};

// Fast PWM scanning of peak sequences against a set of PWM log-odds matrices.
//
// seq     : (n_peaks * L) int8 codes, row-major.  0=A, 1=C, 2=G, 3=T, -1=N/out.
// seq_len : (n_peaks) int32 — number of valid bases in each row of `seq`.
// n_peaks : number of peak sequences.
// L       : padded width of each row in `seq`.
// pwm     : flattened log-odds matrices, each (4 x w) in A/C/G/T row order,
//           concatenated back-to-back.
// pwm_off : (n_pwms) int32 — starting index of each PWM inside `pwm`.
// pwm_w   : (n_pwms) int32 — width (number of columns) of each PWM.
// thr     : (n_pwms) float64 — score threshold per PWM.
// n_pwms  : number of PWMs.
// n_threads : number of worker threads (peaks are partitioned across threads).
//
// Returns a vector of (peak, pwm) pairs where the max sliding-window score of
// that PWM on that peak is >= its threshold. Windows containing an N (code -1)
// are treated as invalid and skipped, matching the numpy fallback semantics.
std::vector<PwmMatch> scan_pwms(
    const std::int8_t* seq,
    const std::int32_t* seq_len,
    std::int32_t n_peaks,
    std::int32_t L,
    const double* pwm,
    const std::int32_t* pwm_off,
    const std::int32_t* pwm_w,
    const double* thr,
    std::int32_t n_pwms,
    std::int32_t n_threads);

// Like scan_pwms but additionally returns the best-scoring motif position
// (offset within the peak, both strands) for every match.
std::vector<PwmPos> scan_pwms_positions(
    const std::int8_t* seq,
    const std::int32_t* seq_len,
    std::int32_t n_peaks,
    std::int32_t L,
    const double* pwm,
    const std::int32_t* pwm_off,
    const std::int32_t* pwm_w,
    const double* thr,
    std::int32_t n_pwms,
    std::int32_t n_threads);
