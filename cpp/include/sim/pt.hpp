#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>

#include "sim/concepts.hpp"
#include "sim/random.hpp"
#include "sim/replica_exchange.hpp"

template <std::size_t N_REPLICAS>
struct Swap_Rates {
    std::array<std::size_t, N_REPLICAS - 1> acc_count{};
    std::array<std::size_t, N_REPLICAS - 1> trial_count{};
    std::size_t total_acc_count = 0;
    std::size_t total_trial_count = 0;

    static Swap_Rates init() {
        Swap_Rates sr;
        sr.acc_count.fill(0);
        sr.trial_count.fill(0);
        sr.total_acc_count = 0;
        sr.total_trial_count = 0;
        return sr;
    }

    void update(std::size_t index1, bool accepted) {
        trial_count[index1]++;
        total_trial_count++;
        if (accepted) {
            acc_count[index1]++;
            total_acc_count++;
        }
    }
};

template <LocalReplicaModel Chain, std::size_t N_REPLICAS, std::size_t SWAPS_PER_UPDATE = 1>
struct PT {
    static_assert(N_REPLICAS >= 2, "PT requires at least 2 replicas.");
    using State = Replicas<Chain, N_REPLICAS>;

    struct Ensemble {
        GeneralizedEnsemble<Chain, N_REPLICAS> ge;
        Swap_Rates<N_REPLICAS> sr;
        std::mt19937_64 rng;
        std::size_t time = 0;
        double swap_rate = 1.0;

        struct Parameters {
            typename GeneralizedEnsemble<Chain, N_REPLICAS>::Parameters ge_params;
            double swap_rate;
        };

        static Ensemble init(Parameters& p, std::uint64_t seed) {
            Ensemble e;
            e.sr = Swap_Rates<N_REPLICAS>::init();
            e.ge = GeneralizedEnsemble<Chain, N_REPLICAS>::init(p.ge_params, seed);
            e.time = 0;
            e.rng = std::mt19937_64(derive_seed(seed, 50000ULL));
            e.swap_rate = p.swap_rate;
            return e;
        }

        double get_beta(std::size_t index) const { return ge.get_beta(index); }
    };

    static void execute_swap(State& s, Ensemble& e, double probability = 1.0) {
        std::uniform_real_distribution<double> dist01(0.0, 1.0);
        const bool do_swap = (probability >= 1.0) || (dist01(e.rng) < probability);
        if (do_swap) {
            std::uniform_int_distribution<std::size_t> dist_pair(0, N_REPLICAS - 2);
            const std::size_t index1 = dist_pair(e.rng);
            const std::size_t index2 = index1 + 1;

            const double E1 = s.get_energy(index1);
            const double E2 = s.get_energy(index2);
            const double beta1 = e.get_beta(index1);
            const double beta2 = e.get_beta(index2);

            const double ln_p = (beta1 - beta2) * (E1 - E2);
            const bool accepted = draw_ln_p(ln_p, e.rng);
            if (accepted) {
                s.permutation.swap(index1, index2);
                s.update_rtc();
            }
            e.sr.update(index1, accepted);
        }
        e.time++;
    }

    static void swap(State& s, Ensemble& e, std::size_t n_trials = 1) {
        for (double sr = e.swap_rate * static_cast<double>(n_trials); sr > 0.0; sr -= 1.0) {
            execute_swap(s, e, sr);
        }
    }

    static void update(State& s, Ensemble& e) {
        local_updates(s, e.ge);
        swap(s, e, SWAPS_PER_UPDATE);
    }

    static std::string get_header(const std::string& delimiter) {
        std::string swap_counts;
        std::string trial_counts;
        for (std::size_t i = 0; i < N_REPLICAS - 1; ++i) {
            swap_counts += "swap_rate_" + std::to_string(i) + "_" + std::to_string(i + 1);
            trial_counts += "trial_count_" + std::to_string(i) + "_" + std::to_string(i + 1);
            if (i + 1 < N_REPLICAS - 1) {
                swap_counts += delimiter;
                trial_counts += delimiter;
            }
        }
        return local_header<Chain, N_REPLICAS>(delimiter) + delimiter + "time" +
               delimiter + swap_counts + delimiter + trial_counts;
    }

    static std::string get_measurement(State& s, Ensemble& e, const std::string& delimiter) {
        std::string swap_counts;
        std::string trial_counts;
        for (std::size_t i = 0; i < N_REPLICAS - 1; ++i) {
            swap_counts += std::to_string(e.sr.acc_count[i]);
            trial_counts += std::to_string(e.sr.trial_count[i]);
            if (i + 1 < N_REPLICAS - 1) {
                swap_counts += delimiter;
                trial_counts += delimiter;
            }
        }
        return local_measurements<Chain, N_REPLICAS>(s, e.ge, delimiter) + delimiter +
               std::to_string(e.time) + delimiter + swap_counts + delimiter + trial_counts;
    }
};
