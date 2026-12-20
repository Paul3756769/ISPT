#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>

#include "sim/concepts.hpp"
#include "sim/permutation.hpp"
#include "sim/random.hpp"
#include "sim/replica_exchange.hpp"

template <std::size_t N_PERMUTATIONS>
inline double maximum_log_weight(const std::array<double, N_PERMUTATIONS>& log_weights) {
    double max_val = log_weights[0];
    for (std::size_t i = 1; i < N_PERMUTATIONS; ++i) {
        if (log_weights[i] > max_val) {
            max_val = log_weights[i];
        }
    }
    return max_val;
}

template <std::size_t N_PERMUTATIONS>
inline std::size_t draw_index_from_weights(
    const std::array<double, N_PERMUTATIONS>& weights,
    std::mt19937_64& rng) {
    double Z = 0.0;
    for (std::size_t i = 0; i < N_PERMUTATIONS; ++i) {
        Z += weights[i];
    }
    if (Z <= 0.0 || !std::isfinite(Z)) {
        return 0;
    }
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double target = dist(rng) * Z;
    double cumulative = 0.0;
    for (std::size_t i = 0; i < N_PERMUTATIONS; ++i) {
        cumulative += weights[i];
        if (target < cumulative) {
            return i;
        }
    }
    return N_PERMUTATIONS - 1;
}

template <std::size_t N_PERMUTATIONS>
inline std::array<double, N_PERMUTATIONS> log_weights_to_weights(
    const std::array<double, N_PERMUTATIONS>& ln_weights) {
    const double max_w = maximum_log_weight(ln_weights);
    std::array<double, N_PERMUTATIONS> weights{};
    for (std::size_t i = 0; i < N_PERMUTATIONS; ++i) {
        weights[i] = std::exp(ln_weights[i] - max_w);
    }
    return weights;
}

template <std::size_t N_PERMUTATIONS>
inline std::size_t select_permutation(
    const std::array<double, N_PERMUTATIONS>& ln_weights,
    std::mt19937_64& rng) {
    return draw_index_from_weights(log_weights_to_weights(ln_weights), rng);
}

template <std::size_t N, std::size_t N_SUB>
inline std::size_t select_starting_point(std::mt19937_64& rng) {
    static_assert(N >= N_SUB, "N_SUB must be <= N.");
    if constexpr (N == N_SUB) {
        return 0;
    } else {
        std::uniform_int_distribution<std::size_t> dist(0, N - N_SUB);
        return dist(rng);
    }
}

template <LocalReplicaModel Chain, std::size_t N, std::size_t SUB_SIZE>
inline void ispt_swap(
    Replicas<Chain, N>& replicas,
    const GeneralizedEnsemble<Chain, N>& ensemble,
    std::size_t start,
    std::mt19937_64& rng) {
    if constexpr (SUB_SIZE <= 1) {
        (void)replicas;
        (void)ensemble;
        (void)start;
        (void)rng;
        return;
    } else {
        if (start + SUB_SIZE > N) {
            throw std::invalid_argument("ISPT subchain out of bounds.");
        }
        constexpr std::size_t N_PERMS = factorial(SUB_SIZE);
        const auto& table = PERM_TABLE<SUB_SIZE>;

        // Snapshot current energies, betas, and replica indices in this block.
        std::array<double, SUB_SIZE> energies{};
        std::array<double, SUB_SIZE> betas{};
        std::array<std::size_t, SUB_SIZE> orig_ids{};
        for (std::size_t k = 0; k < SUB_SIZE; ++k) {
            const std::size_t slot = start + k;
            orig_ids[k] = replicas.permutation[slot];
            energies[k] = replicas.replicas[orig_ids[k]].get_energy();
            betas[k] = ensemble.get_beta(slot);
        }

        // Compute log-weights over precomputed permutation table (no next_permutation in hot loop).
        std::array<double, N_PERMS> ln_weights{};
        for (std::size_t p = 0; p < N_PERMS; ++p) {
            const auto& perm = table[p];
            double lw = 0.0;
            for (std::size_t k = 0; k < SUB_SIZE; ++k) {
                lw -= betas[k] * energies[perm[k]];
            }
            ln_weights[p] = lw;
        }

        const std::size_t chosen = select_permutation(ln_weights, rng);
        const auto& chosen_perm = table[chosen];
        for (std::size_t k = 0; k < SUB_SIZE; ++k) {
            replicas.permutation[start + k] = orig_ids[chosen_perm[k]];
        }
        replicas.update_rtc();
    }
}

template <LocalReplicaModel Chain, std::size_t N, std::size_t N_SUB>
inline void ispt_floating(
    Replicas<Chain, N>& replicas,
    const GeneralizedEnsemble<Chain, N>& ensemble,
    std::mt19937_64& rng) {
    const std::size_t start = select_starting_point<N, N_SUB>(rng);
    ispt_swap<Chain, N, N_SUB>(replicas, ensemble, start, rng);
}

template <LocalReplicaModel Chain, std::size_t N_REPLICAS, std::size_t CHAIN_LENGTH>
class PINS {
public:
    static_assert(CHAIN_LENGTH >= 2 && CHAIN_LENGTH <= N_REPLICAS, "Invalid PINS CHAIN_LENGTH.");
    static_assert(CHAIN_LENGTH <= 7, "Compile-time permutation table supports CHAIN_LENGTH <= 7.");
    using State = Replicas<Chain, N_REPLICAS>;

    struct Ensemble {
        GeneralizedEnsemble<Chain, N_REPLICAS> ensemble;
        std::mt19937_64 rng;
        std::size_t time = 0;

        struct Parameters {
            typename GeneralizedEnsemble<Chain, N_REPLICAS>::Parameters ensemble_parameters;
        };

        static Ensemble init(Parameters& parameters, std::uint64_t seed) {
            Ensemble e;
            e.ensemble = GeneralizedEnsemble<Chain, N_REPLICAS>::init(
                parameters.ensemble_parameters, seed);
            e.rng = std::mt19937_64(derive_seed(seed, 60000ULL));
            e.time = 0;
            return e;
        }
    };

    static void update(State& state, Ensemble& ensemble) {
        local_updates<Chain, N_REPLICAS>(state, ensemble.ensemble);
        ispt_floating<Chain, N_REPLICAS, CHAIN_LENGTH>(state, ensemble.ensemble, ensemble.rng);
        ensemble.time++;
    }

    static std::string get_header(const std::string& delimiter) {
        return local_header<Chain, N_REPLICAS>(delimiter) + delimiter + "time";
    }

    static std::string get_measurement(
        State& state,
        Ensemble& ensemble,
        const std::string& delimiter) {
        return local_measurements<Chain, N_REPLICAS>(state, ensemble.ensemble, delimiter) +
               delimiter + std::to_string(ensemble.time);
    }
};

template <LocalReplicaModel Chain, std::size_t N_REPLICAS, std::size_t BIG_SIZE>
class PINS_DUAL {
public:
    static_assert(BIG_SIZE >= 2 && BIG_SIZE <= N_REPLICAS, "Invalid PINS_DUAL BIG_SIZE.");
    static_assert(BIG_SIZE <= 7, "Compile-time permutation table supports BIG_SIZE <= 7.");
    static constexpr std::size_t N_BIG = N_REPLICAS / BIG_SIZE;
    static constexpr std::size_t SMALL_SIZE = N_REPLICAS - N_BIG * BIG_SIZE;
    static constexpr std::size_t HALF_PREFIX = (SMALL_SIZE == 0) ? (BIG_SIZE / 2) : SMALL_SIZE;
    static constexpr std::size_t HALF_SUFFIX =
        (SMALL_SIZE == 0) ? (BIG_SIZE - HALF_PREFIX) : 0;
    // Maximum number of disjoint blocks executed in parallel in one dual-chain step.
    static constexpr std::size_t N_BLOCK_RNGS = N_BIG + 2;

    using State = Replicas<Chain, N_REPLICAS>;

    struct Ensemble {
        GeneralizedEnsemble<Chain, N_REPLICAS> ensemble;
        std::array<std::mt19937_64, N_BLOCK_RNGS> block_rngs;
        std::size_t time = 0;
        bool chain_state = true;

        struct Parameters {
            typename GeneralizedEnsemble<Chain, N_REPLICAS>::Parameters ensemble_parameters;
        };

        static Ensemble init(Parameters& parameters, std::uint64_t seed) {
            Ensemble e;
            e.ensemble = GeneralizedEnsemble<Chain, N_REPLICAS>::init(
                parameters.ensemble_parameters, seed);
            for (std::size_t b = 0; b < N_BLOCK_RNGS; ++b) {
                e.block_rngs[b] = std::mt19937_64(derive_seed(seed, 70000ULL + b));
            }
            e.time = 0;
            e.chain_state = true;
            return e;
        }
    };

    static void dual_chain_swap(State& state, Ensemble& ensemble) {
        if (ensemble.chain_state) {
            // Partition A: [0..BIG), [BIG..2*BIG), ..., optional tail [N_BIG*BIG..N)
            #pragma omp parallel for schedule(static) if(N_BIG >= 2)
            for (std::size_t i = 0; i < N_BIG; ++i) {
                ispt_swap<Chain, N_REPLICAS, BIG_SIZE>(
                    state, ensemble.ensemble, i * BIG_SIZE, ensemble.block_rngs[i]);
            }
            if constexpr (SMALL_SIZE > 1) {
                ispt_swap<Chain, N_REPLICAS, SMALL_SIZE>(
                    state, ensemble.ensemble, N_BIG * BIG_SIZE, ensemble.block_rngs[N_BIG]);
            }
        } else {
            if constexpr (SMALL_SIZE == 0) {
                // Shift boundaries by BIG_SIZE/2 so every internal boundary mixes ergodically!
                if constexpr (HALF_PREFIX > 1) {
                    ispt_swap<Chain, N_REPLICAS, HALF_PREFIX>(
                        state, ensemble.ensemble, 0, ensemble.block_rngs[N_BIG]);
                }
                constexpr std::size_t N_MID = (N_BIG >= 1) ? (N_BIG - 1) : 0;
                #pragma omp parallel for schedule(static) if(N_MID >= 2)
                for (std::size_t i = 0; i < N_MID; ++i) {
                    ispt_swap<Chain, N_REPLICAS, BIG_SIZE>(
                        state,
                        ensemble.ensemble,
                        HALF_PREFIX + i * BIG_SIZE,
                        ensemble.block_rngs[i]);
                }
                if constexpr (HALF_SUFFIX > 1) {
                    ispt_swap<Chain, N_REPLICAS, HALF_SUFFIX>(
                        state,
                        ensemble.ensemble,
                        N_REPLICAS - HALF_SUFFIX,
                        ensemble.block_rngs[N_BIG + 1]);
                }
            } else {
                // Partition B: head [0..SMALL), then [SMALL..SMALL+BIG), ...
                if constexpr (SMALL_SIZE > 1) {
                    ispt_swap<Chain, N_REPLICAS, SMALL_SIZE>(
                        state, ensemble.ensemble, 0, ensemble.block_rngs[N_BIG]);
                }
                #pragma omp parallel for schedule(static) if(N_BIG >= 2)
                for (std::size_t i = 0; i < N_BIG; ++i) {
                    ispt_swap<Chain, N_REPLICAS, BIG_SIZE>(
                        state,
                        ensemble.ensemble,
                        SMALL_SIZE + i * BIG_SIZE,
                        ensemble.block_rngs[i]);
                }
            }
        }
        ensemble.chain_state = !ensemble.chain_state;
    }

    static void update(State& state, Ensemble& ensemble) {
        local_updates<Chain, N_REPLICAS>(state, ensemble.ensemble);
        dual_chain_swap(state, ensemble);
        ensemble.time++;
    }

    static std::string get_header(const std::string& delimiter) {
        return local_header<Chain, N_REPLICAS>(delimiter) + delimiter + "time";
    }

    static std::string get_measurement(
        State& state,
        Ensemble& ensemble,
        const std::string& delimiter) {
        return local_measurements<Chain, N_REPLICAS>(state, ensemble.ensemble, delimiter) +
               delimiter + std::to_string(ensemble.time);
    }
};
