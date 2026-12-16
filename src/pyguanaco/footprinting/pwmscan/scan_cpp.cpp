#include "scan_cpp.h"

#include <algorithm>
#include <thread>

namespace {

// Fast forward-strand scan with early exit on match (binary peak × PWM).
void scan_peak_range(
    const std::int8_t* seq,
    const std::int32_t* seq_len,
    std::int32_t n_peaks,
    std::int32_t L,
    const double* pwm,
    const std::int32_t* pwm_off,
    const std::int32_t* pwm_w,
    const double* thr,
    std::int32_t n_pwms,
    std::int32_t p_start,
    std::int32_t p_end,
    std::vector<PwmMatch>& out) {
    constexpr double kNEG = -1e300;
    for (std::int32_t pi = p_start; pi < p_end; ++pi) {
        std::int32_t sl = seq_len[pi];
        if (sl < 5) continue;
        const std::int8_t* s = seq + (std::int64_t)pi * (std::int64_t)L;
        for (std::int32_t m = 0; m < n_pwms; ++m) {
            std::int32_t w = pwm_w[m];
            if (w > sl) continue;
            const double* lo = pwm + (std::int64_t)pwm_off[m];
            double best = kNEG;
            bool matched = false;
            for (std::int32_t j = 0; j + w <= sl; ++j) {
                double sc = 0.0;
                bool bad = false;
                for (std::int32_t k = 0; k < w; ++k) {
                    std::int32_t c = s[j + k];
                    if (c < 0) { bad = true; break; }
                    sc += lo[(std::int64_t)c * w + k];
                }
                if (!bad) {
                    if (sc > best) best = sc;
                    if (best >= thr[m]) { matched = true; break; }
                }
            }
            if (matched) out.push_back({(std::uint32_t)pi, (std::uint32_t)m});
        }
    }
}

// Sliding-window best score of one PWM against one sequence (codes, length sl).
inline void best_window(const std::int8_t* s, std::int32_t sl,
                        const double* lo, std::int32_t w,
                        double& best, std::int32_t& best_j) {
    best = -1e300;
    best_j = -1;
    for (std::int32_t j = 0; j + w <= sl; ++j) {
        double sc = 0.0;
        bool bad = false;
        for (std::int32_t k = 0; k < w; ++k) {
            std::int32_t c = s[j + k];
            if (c < 0) { bad = true; break; }
            sc += lo[(std::int64_t)c * w + k];
        }
        if (!bad && sc > best) {
            best = sc;
            best_j = j;
        }
    }
}

// Both-strand scan writing the best-scoring motif position per match.
void scan_peak_range_positions(
    const std::int8_t* seq,
    const std::int32_t* seq_len,
    std::int32_t n_peaks,
    std::int32_t L,
    const double* pwm,
    const std::int32_t* pwm_off,
    const std::int32_t* pwm_w,
    const double* thr,
    std::int32_t n_pwms,
    std::int32_t p_start,
    std::int32_t p_end,
    std::vector<PwmPos>& out) {
    std::vector<std::int8_t> rc;  // reverse-complement scratch
    for (std::int32_t pi = p_start; pi < p_end; ++pi) {
        std::int32_t sl = seq_len[pi];
        if (sl < 5) continue;
        const std::int8_t* s = seq + (std::int64_t)pi * (std::int64_t)L;

        rc.assign(s, s + sl);
        std::reverse(rc.begin(), rc.end());
        for (std::int32_t k = 0; k < sl; ++k) {
            std::int8_t c = rc[k];
            rc[k] = (c < 0) ? -1 : static_cast<std::int8_t>(3 - c);
        }

        for (std::int32_t m = 0; m < n_pwms; ++m) {
            std::int32_t w = pwm_w[m];
            if (w > sl) continue;
            const double* lo = pwm + (std::int64_t)pwm_off[m];
            double thr_m = thr[m];

            double best = -1e300, best_r = -1e300;
            std::int32_t best_j = -1, best_jr = -1;
            best_window(s, sl, lo, w, best, best_j);
            best_window(rc.data(), sl, lo, w, best_r, best_jr);
            if (best >= thr_m && best_j >= 0) {
                out.push_back({(std::uint32_t)pi, (std::uint32_t)m,
                               best_j, 0});  // '+'
            }
            if (best_r >= thr_m && best_jr >= 0) {
                std::int32_t off = sl - best_jr - w;  // '-' strand start
                out.push_back({(std::uint32_t)pi, (std::uint32_t)m,
                               off, 1});
            }
        }
    }
}

}  // namespace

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
    std::int32_t n_threads) {
    std::vector<PwmMatch> all;
    if (n_peaks <= 0 || n_pwms <= 0 || L <= 0) return all;
    std::int32_t nthread = std::min<std::int32_t>(std::max(1, n_threads), n_peaks);
    if (nthread <= 1) {
        scan_peak_range(seq, seq_len, n_peaks, L, pwm, pwm_off, pwm_w, thr,
                        n_pwms, 0, n_peaks, all);
        return all;
    }
    std::vector<std::vector<PwmMatch>> parts(static_cast<size_t>(nthread));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nthread));
    std::int32_t chunk = (n_peaks + nthread - 1) / nthread;
    for (std::int32_t t = 0; t < nthread; ++t) {
        std::int32_t ps = t * chunk;
        std::int32_t pe = std::min(ps + chunk, n_peaks);
        if (ps >= pe) break;
        threads.emplace_back(scan_peak_range, seq, seq_len, n_peaks, L, pwm,
                             pwm_off, pwm_w, thr, n_pwms, ps, pe,
                             std::ref(parts[t]));
    }
    for (auto& th : threads) th.join();
    for (auto& p : parts) all.insert(all.end(), p.begin(), p.end());
    return all;
}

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
    std::int32_t n_threads) {
    std::vector<PwmPos> all;
    if (n_peaks <= 0 || n_pwms <= 0 || L <= 0) return all;
    std::vector<std::vector<PwmPos>> parts(static_cast<size_t>(std::max(1, n_threads)));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(std::max(1, n_threads)));
    std::int32_t nthread = std::min<std::int32_t>(std::max(1, n_threads), n_peaks);
    if (nthread <= 1) {
        scan_peak_range_positions(seq, seq_len, n_peaks, L, pwm, pwm_off,
                                  pwm_w, thr, n_pwms, 0, n_peaks, all);
        return all;
    }
    std::int32_t chunk = (n_peaks + nthread - 1) / nthread;
    for (std::int32_t t = 0; t < nthread; ++t) {
        std::int32_t ps = t * chunk;
        std::int32_t pe = std::min(ps + chunk, n_peaks);
        if (ps >= pe) break;
        threads.emplace_back(scan_peak_range_positions, seq, seq_len, n_peaks,
                             L, pwm, pwm_off, pwm_w, thr, n_pwms, ps, pe,
                             std::ref(parts[t]));
    }
    for (auto& th : threads) th.join();
    for (auto& p : parts) all.insert(all.end(), p.begin(), p.end());
    return all;
}
