#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>

#include "sim/potentials.hpp"
#include "sim/random.hpp"
#include "sim/vector_ops.hpp"

template <std::size_t DIM, std::size_t C_SIZE>
inline std::array<double, DIM> calculate_center(
    const std::array<std::array<double, DIM>, C_SIZE>& positions) {
    std::array<double, DIM> center{};
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        add_inplace(center, positions[i]);
    }
    divide_inplace(center, static_cast<double>(C_SIZE));
    return center;
}

template <std::size_t DIM>
inline std::array<double, DIM> calculate_center_shift(
    const std::array<double, DIM>& new_position,
    const std::array<double, DIM>& old_position,
    std::size_t c_size) {
    return scalar_divide(subtract(new_position, old_position), static_cast<double>(c_size));
}

template <std::size_t DIM>
inline void update_center(
    std::array<double, DIM>& center,
    const std::array<double, DIM>& new_position,
    const std::array<double, DIM>& old_position,
    std::size_t c_size) {
    add_inplace(center, calculate_center_shift(new_position, old_position, c_size));
}

template <std::size_t DIM, std::size_t C_SIZE>
inline void centralize_positions(
    std::array<std::array<double, DIM>, C_SIZE>& positions,
    std::array<double, DIM>& center) {
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        subtract_inplace(positions[i], center);
    }
    center.fill(0.0);
}

template <std::size_t DIM, std::size_t C_SIZE>
inline double calculate_gyration_radius(
    const std::array<std::array<double, DIM>, C_SIZE>& positions,
    const std::array<double, DIM>& center) {
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        sum_sq += distance_squared(positions[i], center);
    }
    return std::sqrt(sum_sq / static_cast<double>(C_SIZE));
}

template <std::size_t DIM, std::size_t C_SIZE>
inline double total_energy(
    const std::array<std::array<double, DIM>, C_SIZE>& positions,
    double box_size,
    const std::array<double, DIM>& center) {
    double E = 0.0;
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        for (std::size_t j = i + 1; j < C_SIZE; ++j) {
            E += lennard_jones_potential(distance_squared(positions[i], positions[j]));
        }
        E += box_potential(distance_squared(positions[i], center), box_size);
    }
    return E;
}

template <std::size_t DIM, std::size_t C_SIZE>
inline double energy_difference(
    const std::array<std::array<double, DIM>, C_SIZE>& positions,
    std::size_t particle,
    const std::array<double, DIM>& new_position,
    double box_size,
    const std::array<double, DIM>& new_center,
    const std::array<double, DIM>& old_center) {
    const auto& old_position = positions[particle];
    double dE_lj = 0.0;
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        if (i == particle) {
            continue;
        }
        const double r_sq_new = distance_squared(new_position, positions[i]);
        if (r_sq_new < LJ_MIN_R_SQ) {
            return std::numeric_limits<double>::infinity(); // immediate hard-core reject
        }
        const double r_sq_old = distance_squared(old_position, positions[i]);
        dE_lj += lennard_jones_potential(r_sq_new) - lennard_jones_potential(r_sq_old);
    }

    double dE_box = 0.0;
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        const auto& pos_old = (i == particle) ? old_position : positions[i];
        const auto& pos_new = (i == particle) ? new_position : positions[i];
        dE_box += box_potential(distance_squared(pos_new, new_center), box_size) -
                  box_potential(distance_squared(pos_old, old_center), box_size);
    }
    return dE_lj + dE_box;
}

template <std::size_t DIM>
inline std::array<double, DIM> random_step(double step_size, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> dist(-step_size, step_size);
    std::array<double, DIM> step{};
    for (std::size_t i = 0; i < DIM; ++i) {
        step[i] = dist(rng);
    }
    return step;
}

template <std::size_t DIM, std::size_t C_SIZE>
inline std::array<std::array<double, DIM>, C_SIZE> initialize_positions(
    double box_size,
    std::uint64_t seed) {
    std::array<std::array<double, DIM>, C_SIZE> positions{};
    std::mt19937_64 rng(seed);
    const double init_radius = box_size * 0.9;
    std::uniform_real_distribution<double> coord_dist(-init_radius, init_radius);
    const double min_sep_sq = 0.49; // 0.7 sigma minimum initial spacing

    for (std::size_t i = 0; i < C_SIZE; ++i) {
        bool placed = false;
        for (int attempt = 0; attempt < 5000 && !placed; ++attempt) {
            std::array<double, DIM> cand{};
            double r2_origin = 0.0;
            for (std::size_t d = 0; d < DIM; ++d) {
                cand[d] = coord_dist(rng);
                r2_origin += cand[d] * cand[d];
            }
            if (r2_origin > init_radius * init_radius) {
                continue;
            }
            bool overlap = false;
            for (std::size_t j = 0; j < i; ++j) {
                if (distance_squared(cand, positions[j]) < min_sep_sq) {
                    overlap = true;
                    break;
                }
            }
            if (!overlap) {
                positions[i] = cand;
                placed = true;
            }
        }
        if (!placed) {
            // Deterministic fallback lattice inside box for very dense clusters.
            const std::size_t side = static_cast<std::size_t>(std::ceil(std::cbrt(C_SIZE)));
            const double spacing = std::min(1.05, (1.6 * init_radius) / std::max<std::size_t>(side, 1));
            const double offset = -0.5 * spacing * static_cast<double>(side - 1);
            std::size_t rem = i;
            for (std::size_t d = 0; d < DIM; ++d) {
                positions[i][d] = offset + spacing * static_cast<double>(rem % side);
                rem /= side;
            }
        }
    }
    return positions;
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t MOVES_PER_UPDATE = 1>
class LJC_Metropolis {
public:
    static constexpr std::size_t RESYNC_INTERVAL_MOVES = 1000 * C_SIZE;

    struct State {
        double E = 0.0;
        double max_energy_drift = 0.0;
        std::array<std::array<double, DIM>, C_SIZE> positions{};
        std::array<double, DIM> center{};

        struct Parameters {
            double box_size;
        };
        Parameters p{};

        static State init(Parameters& parameters, std::uint64_t seed) {
            State state;
            state.p = parameters;
            state.positions = initialize_positions<DIM, C_SIZE>(parameters.box_size, seed);
            state.center = calculate_center<DIM, C_SIZE>(state.positions);
            centralize_positions<DIM, C_SIZE>(state.positions, state.center);
            state.E = total_energy<DIM, C_SIZE>(state.positions, parameters.box_size, state.center);
            state.max_energy_drift = 0.0;
            return state;
        }

        double get_energy() const { return E; }
    };

    struct Ensemble {
        std::size_t time = 0;
        std::size_t accepted = 0;
        std::mt19937_64 rng;

        struct Parameters {
            double beta;
            double step_size;
        };
        Parameters p{};

        static Ensemble init(Parameters& parameters, std::uint64_t seed) {
            Ensemble ensemble;
            ensemble.time = 0;
            ensemble.accepted = 0;
            ensemble.rng = std::mt19937_64(seed);
            ensemble.p = parameters;
            return ensemble;
        }

        double get_beta() const { return p.beta; }
    };

    static void move(State& state, Ensemble& ensemble) {
        std::uniform_int_distribution<std::size_t> particle_dist(0, C_SIZE - 1);
        const std::size_t particle = particle_dist(ensemble.rng);
        const std::array<double, DIM> step = random_step<DIM>(ensemble.p.step_size, ensemble.rng);

        const std::array<double, DIM> old_position = state.positions[particle];
        const std::array<double, DIM> new_position = add(old_position, step);

        const std::array<double, DIM> old_center = state.center;
        const std::array<double, DIM> new_center =
            add(old_center, calculate_center_shift(new_position, old_position, C_SIZE));

        const double dE = energy_difference<DIM, C_SIZE>(
            state.positions, particle, new_position, state.p.box_size, new_center, old_center);

        if (std::isfinite(dE) && metropolis_criterion(dE, ensemble.p.beta, ensemble.rng)) {
            state.positions[particle] = new_position;
            state.center = new_center;
            state.E += dE;
            ensemble.accepted++;
        }
        ensemble.time++;

        if (ensemble.time % RESYNC_INTERVAL_MOVES == 0) {
            const double E_exact =
                total_energy<DIM, C_SIZE>(state.positions, state.p.box_size, state.center);
            const double drift = std::abs(state.E - E_exact);
            if (drift > state.max_energy_drift) {
                state.max_energy_drift = drift;
            }
            state.E = E_exact;
        }
    }

    static void update(State& state, Ensemble& ensemble) {
        for (std::size_t i = 0; i < MOVES_PER_UPDATE; ++i) {
            move(state, ensemble);
        }
        // Centralize once per update (matches thesis Sec. 3.1.1).
        centralize_positions<DIM, C_SIZE>(state.positions, state.center);
    }

    static std::string get_header(const std::string& delimiter) {
        return "time" + delimiter + "E" + delimiter + "gyration" + delimiter + "acceptance";
    }

    static std::string get_measurement(
        State& state,
        Ensemble& ensemble,
        const std::string& delimiter) {
        const double gyration = calculate_gyration_radius<DIM, C_SIZE>(state.positions, state.center);
        return std::to_string(ensemble.time) + delimiter + std::to_string(state.E) + delimiter +
               std::to_string(gyration) + delimiter + std::to_string(ensemble.accepted);
    }
};
