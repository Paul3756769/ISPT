#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "sim/concepts.hpp"
#include "sim/permutation.hpp"
#include "sim/random.hpp"

template <std::size_t N>
class RT_Counter {
    std::array<std::size_t, N> top_counter{};
    std::array<bool, N> visited_bottom{};

public:
    static RT_Counter init() {
        RT_Counter r;
        r.top_counter.fill(0);
        r.visited_bottom.fill(false);
        return r;
    }

    void update(std::size_t top_index, std::size_t bottom_index) {
        if (visited_bottom[top_index]) {
            top_counter[top_index]++;
            visited_bottom[top_index] = false;
        }
        visited_bottom[bottom_index] = true;
    }

    std::size_t get_count(std::size_t index) const { return top_counter[index]; }

    std::size_t total_count() const {
        std::size_t sum = 0;
        for (std::size_t c : top_counter) {
            sum += c;
        }
        return sum;
    }
};

template <std::size_t N>
inline std::string get_rtc(const RT_Counter<N>& rtc, const std::string& delimiter) {
    std::string out;
    for (std::size_t i = 0; i < N; ++i) {
        out += std::to_string(rtc.get_count(i));
        if (i + 1 < N) {
            out += delimiter;
        }
    }
    return out;
}

template <std::size_t N>
inline std::string get_rtc_header(const std::string& delimiter) {
    std::string out;
    for (std::size_t i = 0; i < N; ++i) {
        out += "rtc_" + std::to_string(i);
        if (i + 1 < N) {
            out += delimiter;
        }
    }
    return out;
}

inline std::vector<std::string> split_string(std::string s, const std::string& delimiter) {
    std::vector<std::string> parts;
    std::size_t pos = 0;
    while ((pos = s.find(delimiter)) != std::string::npos) {
        parts.push_back(s.substr(0, pos));
        s.erase(0, pos + delimiter.size());
    }
    parts.push_back(s);
    return parts;
}

template <LocalReplicaModel Chain, std::size_t N_REPLICAS>
class Replicas {
public:
    Permutation<N_REPLICAS> permutation;
    std::array<typename Chain::State, N_REPLICAS> replicas;
    RT_Counter<N_REPLICAS> rtc;

    struct Parameters {
        std::array<typename Chain::State::Parameters, N_REPLICAS> params;
    };

    static Replicas init(Parameters& p, std::uint64_t seed) {
        Replicas r;
        for (std::size_t i = 0; i < N_REPLICAS; ++i) {
            r.replicas[i] = Chain::State::init(p.params[i], derive_seed(seed, i));
        }
        r.permutation = Permutation<N_REPLICAS>::init(0);
        r.rtc = RT_Counter<N_REPLICAS>::init();
        return r;
    }

    void update_rtc() {
        const std::size_t top_index = permutation[0];
        const std::size_t bottom_index = permutation[N_REPLICAS - 1];
        rtc.update(top_index, bottom_index);
    }

    typename Chain::State& operator[](std::size_t slot) { return replicas[permutation[slot]]; }
    const typename Chain::State& operator[](std::size_t slot) const {
        return replicas[permutation[slot]];
    }

    double get_energy(std::size_t slot) const { return replicas[permutation[slot]].get_energy(); }

    double get_max_energy_drift() const {
        double max_drift = 0.0;
        if constexpr (requires(const typename Chain::State& s) { s.max_energy_drift; }) {
            for (const auto& rep : replicas) {
                max_drift = std::max(max_drift, rep.max_energy_drift);
            }
        }
        return max_drift;
    }
};

template <LocalReplicaModel Chain, std::size_t N_REPLICAS>
class GeneralizedEnsemble {
public:
    std::array<typename Chain::Ensemble, N_REPLICAS> ensembles;

    struct Parameters {
        std::array<typename Chain::Ensemble::Parameters, N_REPLICAS> params;
    };

    static GeneralizedEnsemble init(Parameters& p, std::uint64_t seed) {
        GeneralizedEnsemble e;
        for (std::size_t i = 0; i < N_REPLICAS; ++i) {
            e.ensembles[i] = Chain::Ensemble::init(p.params[i], derive_seed(seed, i + 10000ULL));
        }
        return e;
    }

    typename Chain::Ensemble& operator[](std::size_t slot) { return ensembles[slot]; }
    const typename Chain::Ensemble& operator[](std::size_t slot) const { return ensembles[slot]; }

    double get_beta(std::size_t slot) const { return ensembles[slot].get_beta(); }
};

template <LocalReplicaModel LocalChain, std::size_t N_REPLICAS>
void local_updates(
    Replicas<LocalChain, N_REPLICAS>& s,
    GeneralizedEnsemble<LocalChain, N_REPLICAS>& e) {
    #pragma omp parallel for schedule(static) if(N_REPLICAS >= 4)
    for (std::size_t slot = 0; slot < N_REPLICAS; ++slot) {
        LocalChain::update(s[slot], e[slot]);
    }
    s.update_rtc();
}

template <LocalReplicaModel LocalChain, std::size_t N_REPLICAS, std::size_t N_UPDATES>
void local_updates_N(
    Replicas<LocalChain, N_REPLICAS>& s,
    GeneralizedEnsemble<LocalChain, N_REPLICAS>& e) {
    #pragma omp parallel for schedule(static) if(N_REPLICAS >= 4)
    for (std::size_t slot = 0; slot < N_REPLICAS; ++slot) {
        for (std::size_t i = 0; i < N_UPDATES; ++i) {
            LocalChain::update(s[slot], e[slot]);
        }
    }
    s.update_rtc();
}

template <LocalReplicaModel LocalChain, std::size_t N_REPLICAS>
std::string local_measurements(
    Replicas<LocalChain, N_REPLICAS>& s,
    GeneralizedEnsemble<LocalChain, N_REPLICAS>& e,
    const std::string& delimiter) {
    std::string out;
    out.reserve(N_REPLICAS * 48);
    for (std::size_t slot = 0; slot < N_REPLICAS; ++slot) {
        out += LocalChain::get_measurement(s[slot], e[slot], delimiter);
        out += delimiter;
    }
    out += get_rtc(s.rtc, delimiter);
    return out;
}

template <LocalReplicaModel LocalChain, std::size_t N_REPLICAS>
std::string local_header(const std::string& delimiter) {
    std::string header;
    const std::string base = LocalChain::get_header(delimiter);
    const std::vector<std::string> cols = split_string(base, delimiter);
    for (std::size_t slot = 0; slot < N_REPLICAS; ++slot) {
        for (const auto& col : cols) {
            header += col + "_" + std::to_string(slot) + delimiter;
        }
    }
    header += get_rtc_header<N_REPLICAS>(delimiter);
    return header;
}
