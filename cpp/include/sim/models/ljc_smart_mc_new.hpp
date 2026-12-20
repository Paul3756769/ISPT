#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

#include "sim/concepts.hpp"
#include "sim/models/ljc_langevin_new.hpp"
#include "sim/models/ljc_metropolis.hpp"
#include "sim/potentials.hpp"
#include "sim/random.hpp"
#include "sim/vector_ops.hpp"

// Strict O(N^2) LJ + COM-coupled soft-wall energy & force evaluation.
// Returns +inf immediately on hard-core overlap (r^2 < LJ_MIN_R_SQ) or extreme wall excursion
// so Smart MC rejects overlapping trials with exact detailed balance (zero bias).
template <std::size_t DIM, std::size_t C_SIZE>
inline double compute_ljc_forces_and_energy_strict(
    const std::array<std::array<double, DIM>, C_SIZE>& positions,
    const std::array<double, DIM>& center,
    double box_size,
    std::array<std::array<double, DIM>, C_SIZE>& forces) {
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        forces[i].fill(0.0);
    }

    double E_lj = 0.0;
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        for (std::size_t j = i + 1; j < C_SIZE; ++j) {
            std::array<double, DIM> dr{};
            double r_sq = 0.0;
            for (std::size_t d = 0; d < DIM; ++d) {
                dr[d] = positions[i][d] - positions[j][d];
                r_sq += dr[d] * dr[d];
            }
            if (r_sq < LJ_MIN_R_SQ) {
                return std::numeric_limits<double>::infinity();
            }
            if (r_sq > 1e100) {
                continue;
            }
            const double inv_r2 = 1.0 / r_sq;
            const double inv_r6 = inv_r2 * inv_r2 * inv_r2;
            E_lj += 4.0 * inv_r6 * (inv_r6 - 1.0);
            const double f_over_r = 24.0 * inv_r2 * inv_r6 * (2.0 * inv_r6 - 1.0);
            for (std::size_t d = 0; d < DIM; ++d) {
                const double f = f_over_r * dr[d];
                forces[i][d] += f;
                forces[j][d] -= f;
            }
        }
    }

    const double box_size_sq = box_size * box_size;
    const double inv_box_sq = 1.0 / box_size_sq;
    std::array<std::array<double, DIM>, C_SIZE> box_grad{};
    std::array<double, DIM> grad_mean{};
    double E_box = 0.0;
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        std::array<double, DIM> rel{};
        double r_cm_sq = 0.0;
        for (std::size_t d = 0; d < DIM; ++d) {
            rel[d] = positions[i][d] - center[d];
            r_cm_sq += rel[d] * rel[d];
        }
        const double ratio = r_cm_sq * inv_box_sq;
        if (ratio > 1e6) {
            return std::numeric_limits<double>::infinity();
        }
        const double r9 = power<9>(ratio);
        E_box += r9 * ratio; // ratio^10
        const double coeff = 20.0 * inv_box_sq * r9;
        for (std::size_t d = 0; d < DIM; ++d) {
            box_grad[i][d] = coeff * rel[d];
            grad_mean[d] += box_grad[i][d];
        }
    }

    divide_inplace(grad_mean, static_cast<double>(C_SIZE));
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        for (std::size_t d = 0; d < DIM; ++d) {
            forces[i][d] -= (box_grad[i][d] - grad_mean[d]);
        }
    }
    return E_lj + E_box;
}

// Rossky, Doll, & Friedman (1978) Smart Monte Carlo ("Brownian dynamics as smart Monte Carlo",
// J. Chem. Phys. 69, 4628): collective all-particle Brownian proposal with exact
// Metropolis-Hastings acceptance ratio (also known as MALA).
//
// Trial move (parameter A = D * dt > 0):
//   R_i ~ N(0, 2*A * I_d)
//   r'_i = r_i + beta * A * F_i + R_i
//
// Exact log acceptance ratio:
//   q_fwd = sum_{i,d} R_{i,d}^2 / (4*A)
//   q_rev = sum_{i,d} (R_{i,d} + beta * A * (F_{i,d} + F'_{i,d}))^2 / (4*A)
//   ln_p  = -beta * (U(r') - U(r)) + (q_fwd - q_rev)
//
// Zero time-discretization bias: exact canonical Boltzmann distribution for any A > 0.
template <std::size_t DIM, std::size_t C_SIZE, std::size_t MOVES_PER_UPDATE = 1>
class LJC_SmartMC {
public:
    struct State {
        double E = 0.0;
        double max_energy_drift = 0.0;
        std::array<std::array<double, DIM>, C_SIZE> positions{};
        std::array<std::array<double, DIM>, C_SIZE> forces{};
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
            minimize_ljc_positions<DIM, C_SIZE>(state.positions, state.center, parameters.box_size);
            state.E = compute_ljc_forces_and_energy_strict<DIM, C_SIZE>(
                state.positions, state.center, parameters.box_size, state.forces);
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
            double A; // Brownian step parameter A = D * dt (variance of Gaussian noise = 2*A)
        };
        Parameters p{};

        static Ensemble init(Parameters& parameters, std::uint64_t seed) {
            if (parameters.A <= 0.0 || !std::isfinite(parameters.A)) {
                throw std::invalid_argument("LJC_SmartMC requires finite step parameter A > 0.");
            }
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
        const double beta = ensemble.p.beta;
        const double A = ensemble.p.A;
        const double drift_coeff = beta * A;
        const double sigma = std::sqrt(2.0 * A);
        const double inv_4A = 1.0 / (4.0 * A);

        std::normal_distribution<double> normal(0.0, 1.0);
        std::array<std::array<double, DIM>, C_SIZE> noise{};
        std::array<std::array<double, DIM>, C_SIZE> trial_pos{};

        double q_fwd_num = 0.0;
        for (std::size_t i = 0; i < C_SIZE; ++i) {
            for (std::size_t d = 0; d < DIM; ++d) {
                const double r_val = sigma * normal(ensemble.rng);
                noise[i][d] = r_val;
                trial_pos[i][d] = state.positions[i][d] + drift_coeff * state.forces[i][d] + r_val;
                q_fwd_num += r_val * r_val;
            }
        }

        const std::array<double, DIM> trial_center = calculate_center<DIM, C_SIZE>(trial_pos);
        std::array<std::array<double, DIM>, C_SIZE> trial_forces{};
        const double E_trial = compute_ljc_forces_and_energy_strict<DIM, C_SIZE>(
            trial_pos, trial_center, state.p.box_size, trial_forces);

        if (std::isfinite(E_trial)) {
            bool forces_finite = true;
            double q_rev_num = 0.0;
            for (std::size_t i = 0; i < C_SIZE && forces_finite; ++i) {
                for (std::size_t d = 0; d < DIM; ++d) {
                    const double f_new = trial_forces[i][d];
                    if (!std::isfinite(f_new)) {
                        forces_finite = false;
                        break;
                    }
                    const double rev = noise[i][d] + drift_coeff * (state.forces[i][d] + f_new);
                    q_rev_num += rev * rev;
                }
            }
            if (forces_finite) {
                const double ln_p = -beta * (E_trial - state.E) + (q_fwd_num - q_rev_num) * inv_4A;
                if (std::isfinite(ln_p) && draw_ln_p(ln_p, ensemble.rng)) {
                    state.positions = trial_pos;
                    state.center = trial_center;
                    centralize_positions<DIM, C_SIZE>(state.positions, state.center);
                    state.forces = trial_forces;
                    state.E = E_trial;
                    ensemble.accepted++;
                }
            }
        }

        ensemble.time++;
    }

    static void update(State& state, Ensemble& ensemble) {
        for (std::size_t i = 0; i < MOVES_PER_UPDATE; ++i) {
            move(state, ensemble);
        }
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

static_assert(LocalReplicaModel<LJC_SmartMC<3, 4, 1>>);
