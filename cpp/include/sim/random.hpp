#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>

inline std::uint64_t derive_seed(std::uint64_t master_seed, std::uint64_t stream_id) {
    // SplitMix64 mixer to produce independent, well-distributed seeds per replica/block.
    std::uint64_t z = master_seed + (stream_id + 1ULL) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline bool draw_ln_p(double ln_p, std::mt19937_64& rng) {
    if (std::isnan(ln_p)) {
        return false;
    }
    if (ln_p >= 0.0) {
        return true;
    }
    if (ln_p < -745.0) {
        return false;
    }
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    return dist(rng) < std::exp(ln_p);
}

inline bool metropolis_criterion(double dE, double beta, std::mt19937_64& rng) {
    if (std::isnan(dE)) {
        return false;
    }
    if (dE <= 0.0) {
        return true;
    }
    if (!std::isfinite(dE)) {
        return false;
    }
    return draw_ln_p(-beta * dE, rng);
}
