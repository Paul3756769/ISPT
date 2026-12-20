#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>

#include "sim/random.hpp"

inline constexpr std::size_t int_pow(std::size_t base, std::size_t exponent) {
    std::size_t result = 1;
    for (std::size_t i = 0; i < exponent; ++i) {
        result *= base;
    }
    return result;
}

inline double potts_bond_energy(double J, std::uint8_t q1, std::uint8_t q2) {
    return (q1 == q2) ? -J : 0.0;
}

template <std::size_t L, std::size_t DIM>
inline std::array<std::size_t, DIM> to_point(std::size_t index) {
    std::array<std::size_t, DIM> point{};
    for (std::size_t dim = 0; dim < DIM; ++dim) {
        point[dim] = index % L;
        index /= L;
    }
    return point;
}

template <std::size_t L, std::size_t DIM>
inline std::size_t to_index(const std::array<std::size_t, DIM>& point) {
    std::size_t index = 0;
    for (std::size_t dim = 0; dim < DIM; ++dim) {
        index += point[dim] * int_pow(L, dim);
    }
    return index;
}

template <std::size_t L, std::size_t DIM>
inline std::size_t move_one_step(std::size_t start, std::size_t dim, bool forward) {
    std::array<std::size_t, DIM> point = to_point<L, DIM>(start);
    if (forward) {
        point[dim] = (point[dim] + 1) % L;
    } else {
        point[dim] = (point[dim] + L - 1) % L;
    }
    return to_index<L, DIM>(point);
}

template <std::size_t L, std::size_t DIM>
inline std::array<std::uint8_t, int_pow(L, DIM)> initialize_spins(
    std::size_t Q,
    std::mt19937_64& rng) {
    std::uniform_int_distribution<std::size_t> dist(0, Q - 1);
    std::array<std::uint8_t, int_pow(L, DIM)> spins{};
    for (std::size_t i = 0; i < spins.size(); ++i) {
        spins[i] = static_cast<std::uint8_t>(dist(rng));
    }
    return spins;
}

template <std::size_t Q, std::size_t L, std::size_t DIM>
inline double potts_total_energy(
    const std::array<std::uint8_t, int_pow(L, DIM)>& spins,
    double J) {
    constexpr std::size_t N = int_pow(L, DIM);
    double E = 0.0;
    for (std::size_t site = 0; site < N; ++site) {
        const std::uint8_t q_site = spins[site];
        for (std::size_t dim = 0; dim < DIM; ++dim) {
            const std::size_t fwd = move_one_step<L, DIM>(site, dim, true);
            E += potts_bond_energy(J, q_site, spins[fwd]);
        }
    }
    return E;
}

template <std::size_t Q, std::size_t L, std::size_t DIM>
inline std::array<double, Q> potts_calculate_dEs(
    const std::array<std::uint8_t, int_pow(L, DIM)>& spins,
    std::size_t site,
    double J) {
    std::array<std::size_t, Q> neighbor_counts{};
    for (std::size_t dim = 0; dim < DIM; ++dim) {
        const std::size_t fwd = move_one_step<L, DIM>(site, dim, true);
        const std::size_t bwd = move_one_step<L, DIM>(site, dim, false);
        neighbor_counts[spins[fwd]]++;
        neighbor_counts[spins[bwd]]++;
    }
    const double E_0 = -J * static_cast<double>(neighbor_counts[spins[site]]);
    std::array<double, Q> dEs{};
    for (std::size_t q = 0; q < Q; ++q) {
        dEs[q] = -J * static_cast<double>(neighbor_counts[q]) - E_0;
    }
    return dEs;
}

template <std::size_t Q>
inline std::uint8_t heat_bath_criterion(
    const std::array<double, Q>& dEs,
    double beta,
    std::mt19937_64& rng) {
    // Log-sum-exp stabilized heat-bath draw (safe at large beta).
    std::array<double, Q> ln_w{};
    double max_lw = -beta * dEs[0];
    ln_w[0] = max_lw;
    for (std::size_t q = 1; q < Q; ++q) {
        ln_w[q] = -beta * dEs[q];
        if (ln_w[q] > max_lw) {
            max_lw = ln_w[q];
        }
    }
    std::array<double, Q> weights{};
    double Z = 0.0;
    for (std::size_t q = 0; q < Q; ++q) {
        weights[q] = std::exp(ln_w[q] - max_lw);
        Z += weights[q];
    }
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double target = dist(rng) * Z;
    double cumulative = 0.0;
    for (std::size_t q = 0; q < Q; ++q) {
        cumulative += weights[q];
        if (target < cumulative) {
            return static_cast<std::uint8_t>(q);
        }
    }
    return static_cast<std::uint8_t>(Q - 1);
}

template <std::size_t Q, std::size_t L, std::size_t DIM>
inline double potts_order_parameter(const std::array<std::size_t, Q>& state_counts) {
    constexpr double N = static_cast<double>(int_pow(L, DIM));
    const std::size_t max_count = *std::max_element(state_counts.begin(), state_counts.end());
    return (static_cast<double>(Q * max_count) - N) / (static_cast<double>(Q - 1) * N);
}

template <std::size_t Q, std::size_t L, std::size_t DIM, std::size_t MOVES_PER_UPDATE = 1>
class Potts {
    static_assert(Q >= 2, "Potts model requires Q >= 2.");
    static_assert(L >= 2, "Potts model requires L >= 2.");
    static_assert(DIM >= 1, "Potts model requires DIM >= 1.");
    static constexpr std::size_t N = int_pow(L, DIM);
    static constexpr std::size_t RESYNC_INTERVAL_MOVES = 1000 * N;

public:
    struct State {
        std::array<std::uint8_t, N> spins{};
        std::array<std::size_t, Q> state_counts{};
        double E = 0.0;
        double max_energy_drift = 0.0;

        struct Parameters {
            double J;
        };
        Parameters p{};

        static State init(Parameters& parameters, std::uint64_t seed) {
            State state;
            state.p = parameters;
            std::mt19937_64 rng(seed);
            state.spins = initialize_spins<L, DIM>(Q, rng);
            state.state_counts.fill(0);
            for (std::uint8_t s : state.spins) {
                state.state_counts[s]++;
            }
            state.E = potts_total_energy<Q, L, DIM>(state.spins, parameters.J);
            state.max_energy_drift = 0.0;
            return state;
        }

        double get_energy() const { return E; }
    };

    struct Ensemble {
        std::size_t time = 0;
        std::mt19937_64 rng;

        struct Parameters {
            double beta;
        };
        Parameters p{};

        static Ensemble init(Parameters& parameters, std::uint64_t seed) {
            Ensemble ensemble;
            ensemble.time = 0;
            ensemble.rng = std::mt19937_64(seed);
            ensemble.p = parameters;
            return ensemble;
        }

        double get_beta() const { return p.beta; }
    };

    static void single_flip(State& state, Ensemble& ensemble) {
        std::uniform_int_distribution<std::size_t> site_dist(0, N - 1);
        const std::size_t site = site_dist(ensemble.rng);
        const std::uint8_t q_old = state.spins[site];

        const auto dEs = potts_calculate_dEs<Q, L, DIM>(state.spins, site, state.p.J);
        const std::uint8_t q_new = heat_bath_criterion<Q>(dEs, ensemble.p.beta, ensemble.rng);

        state.spins[site] = q_new;
        state.E += dEs[q_new];
        state.state_counts[q_old]--;
        state.state_counts[q_new]++;
        ensemble.time++;

        if (ensemble.time % RESYNC_INTERVAL_MOVES == 0) {
            const double E_exact = potts_total_energy<Q, L, DIM>(state.spins, state.p.J);
            const double drift = std::abs(state.E - E_exact);
            if (drift > state.max_energy_drift) {
                state.max_energy_drift = drift;
            }
            state.E = E_exact;
        }
    }

    static void update(State& state, Ensemble& ensemble) {
        for (std::size_t i = 0; i < MOVES_PER_UPDATE; ++i) {
            single_flip(state, ensemble);
        }
    }

    static std::string get_header(const std::string& delimiter) {
        return "time" + delimiter + "E" + delimiter + "order_param";
    }

    static std::string get_measurement(
        State& state,
        Ensemble& ensemble,
        const std::string& delimiter) {
        const double order = potts_order_parameter<Q, L, DIM>(state.state_counts);
        return std::to_string(ensemble.time) + delimiter + std::to_string(state.E) + delimiter +
               std::to_string(order);
    }
};
