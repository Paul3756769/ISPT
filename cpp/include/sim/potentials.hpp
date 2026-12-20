#pragma once

#include <cstddef>
#include <limits>

// Minimum allowed squared pair distance before hard-core rejection (avoids Inf - Inf).
inline constexpr double LJ_MIN_R_SQ = 0.04; // r = 0.2 sigma -> V_LJ ~ 9.8e8

template <std::size_t EXPONENT>
constexpr double power(double base) {
    if constexpr (EXPONENT == 0) {
        return 1.0;
    } else if constexpr (EXPONENT % 2 == 0) {
        const double half = power<EXPONENT / 2>(base);
        return half * half;
    } else {
        return base * power<EXPONENT - 1>(base);
    }
}

inline double box_potential(double center_distance_sq, double box_size) {
    const double box_size_sq = box_size * box_size;
    const double ratio = center_distance_sq / box_size_sq;
    if (ratio > 1e6) {
        return 1e60;
    }
    return power<10>(ratio); // (r / box_size)^20
}

inline double lennard_jones_potential(double r_sq) {
    if (r_sq < LJ_MIN_R_SQ) {
        return std::numeric_limits<double>::infinity();
    }
    if (r_sq > 1e100) {
        return 0.0;
    }
    const double inv_r2 = 1.0 / r_sq;
    const double inv_r6 = inv_r2 * inv_r2 * inv_r2;
    return 4.0 * inv_r6 * (inv_r6 - 1.0);
}
