#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

inline constexpr std::size_t factorial(std::size_t n) {
    return n <= 1 ? 1 : n * factorial(n - 1);
}

namespace detail {

template <std::size_t K>
constexpr bool next_perm_constexpr(std::array<std::uint8_t, K>& a) {
    if constexpr (K <= 1) {
        return false;
    }
    std::size_t i = K - 1;
    while (i > 0 && a[i - 1] >= a[i]) {
        --i;
    }
    if (i == 0) {
        return false;
    }
    std::size_t j = K - 1;
    while (a[j] <= a[i - 1]) {
        --j;
    }
    const std::uint8_t tmp = a[i - 1];
    a[i - 1] = a[j];
    a[j] = tmp;
    std::size_t l = i;
    std::size_t r = K - 1;
    while (l < r) {
        const std::uint8_t t = a[l];
        a[l] = a[r];
        a[r] = t;
        ++l;
        --r;
    }
    return true;
}

template <std::size_t K>
constexpr std::array<std::array<std::uint8_t, K>, factorial(K)> make_permutation_table() {
    static_assert(K <= 7, "Compile-time permutation table limited to K <= 7 (7! = 5040).");
    std::array<std::array<std::uint8_t, K>, factorial(K)> table{};
    std::array<std::uint8_t, K> cur{};
    for (std::size_t i = 0; i < K; ++i) {
        cur[i] = static_cast<std::uint8_t>(i);
    }
    for (std::size_t p = 0; p < factorial(K); ++p) {
        table[p] = cur;
        next_perm_constexpr(cur);
    }
    return table;
}

} // namespace detail

template <std::size_t K>
inline constexpr auto PERM_TABLE = detail::make_permutation_table<K>();

template <std::size_t N>
class Permutation {
    std::array<std::size_t, N> permutation{};

public:
    std::size_t operator[](std::size_t index) const { return permutation[index]; }
    std::size_t& operator[](std::size_t index) { return permutation[index]; }

    std::size_t get_permutation_index() const {
        std::size_t index = 0;
        for (std::size_t i = 0; i < N; ++i) {
            std::size_t count = 0;
            for (std::size_t j = i + 1; j < N; ++j) {
                if (permutation[i] > permutation[j]) {
                    ++count;
                }
            }
            index += count * factorial(N - i - 1);
        }
        return index;
    }

    static Permutation init(std::size_t permutation_index = 0) {
        Permutation p;
        for (std::size_t i = 0; i < N; ++i) {
            p.permutation[i] = i;
        }
        for (std::size_t i = 0; i < permutation_index; ++i) {
            p.next();
        }
        return p;
    }

    void swap(std::size_t i, std::size_t j) { std::swap(permutation[i], permutation[j]); }
    void next() { std::next_permutation(permutation.begin(), permutation.end()); }
    void prev() { std::prev_permutation(permutation.begin(), permutation.end()); }

    bool verify_bijection() const {
        std::array<bool, N> seen{};
        for (std::size_t i = 0; i < N; ++i) {
            if (permutation[i] >= N || seen[permutation[i]]) {
                return false;
            }
            seen[permutation[i]] = true;
        }
        return true;
    }

    class SubPermutation {
        std::span<std::size_t> sub_permutation;

    public:
        const std::size_t start;
        const std::size_t end;
        const std::size_t length;

        void next() { std::next_permutation(sub_permutation.begin(), sub_permutation.end()); }
        void prev() { std::prev_permutation(sub_permutation.begin(), sub_permutation.end()); }
        std::size_t operator[](std::size_t index) const { return sub_permutation[index]; }
        std::size_t& operator[](std::size_t index) { return sub_permutation[index]; }

        SubPermutation(std::span<std::size_t> perm, std::size_t s, std::size_t e)
            : sub_permutation(perm.subspan(s, e - s)), start(s), end(e), length(e - s) {}
    };

    SubPermutation create_subpermutation(std::size_t start, std::size_t end) {
        return SubPermutation(permutation, start, end);
    }
};
