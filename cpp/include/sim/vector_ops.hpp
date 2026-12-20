#pragma once

#include <array>
#include <cstddef>

template <std::size_t DIM>
inline void add_inplace(std::array<double, DIM>& a, const std::array<double, DIM>& b) {
    for (std::size_t i = 0; i < DIM; ++i) {
        a[i] += b[i];
    }
}

template <std::size_t DIM>
inline std::array<double, DIM> add(
    const std::array<double, DIM>& a,
    const std::array<double, DIM>& b) {
    std::array<double, DIM> result = a;
    add_inplace(result, b);
    return result;
}

template <std::size_t DIM>
inline void divide_inplace(std::array<double, DIM>& a, double b) {
    const double inv = 1.0 / b;
    for (std::size_t i = 0; i < DIM; ++i) {
        a[i] *= inv;
    }
}

template <std::size_t DIM>
inline std::array<double, DIM> scalar_divide(const std::array<double, DIM>& a, double b) {
    std::array<double, DIM> result = a;
    divide_inplace(result, b);
    return result;
}

template <std::size_t DIM>
inline void subtract_inplace(std::array<double, DIM>& a, const std::array<double, DIM>& b) {
    for (std::size_t i = 0; i < DIM; ++i) {
        a[i] -= b[i];
    }
}

template <std::size_t DIM>
inline std::array<double, DIM> subtract(
    const std::array<double, DIM>& a,
    const std::array<double, DIM>& b) {
    std::array<double, DIM> result = a;
    subtract_inplace(result, b);
    return result;
}

template <std::size_t DIM>
inline void multiply_inplace(std::array<double, DIM>& a, double b) {
    for (std::size_t i = 0; i < DIM; ++i) {
        a[i] *= b;
    }
}

template <std::size_t DIM>
inline std::array<double, DIM> multiply(const std::array<double, DIM>& a, double b) {
    std::array<double, DIM> result = a;
    multiply_inplace(result, b);
    return result;
}

template <std::size_t DIM>
inline double distance_squared(
    const std::array<double, DIM>& a,
    const std::array<double, DIM>& b) {
    double dist_sq = 0.0;
    for (std::size_t i = 0; i < DIM; ++i) {
        const double d = a[i] - b[i];
        dist_sq += d * d;
    }
    return dist_sq;
}
