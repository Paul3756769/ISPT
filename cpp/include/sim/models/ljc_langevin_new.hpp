#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>

#include "sim/concepts.hpp"
#include "sim/models/ljc_metropolis.hpp"
#include "sim/potentials.hpp"
#include "sim/random.hpp"
#include "sim/vector_ops.hpp"

// Fused O(N^2) analytical energy + force evaluation for LJ clusters in a soft wall.
// Matches total_energy() in ljc_metropolis.hpp exactly, including the COM chain rule:
//   g_k = (20 / R_c^2) * (|q_k - q_cm|^2 / R_c^2)^9 * (q_k - q_cm)
//   F_box,i = -(g_i - mean_k(g_k))
// so sum_i F_i == 0 identically.
template <std::size_t DIM, std::size_t C_SIZE>
inline double compute_ljc_forces_and_energy(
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
                // Clamp repulsive force smoothly only if extreme overlap occurs
                const double r_safe = std::max(r_sq, 1e-6);
                const double inv_r2 = 1.0 / r_safe;
                const double inv_r6 = inv_r2 * inv_r2 * inv_r2;
                E_lj += 4.0 * inv_r6 * (inv_r6 - 1.0);
                const double f_over_r = std::min(1e12, 24.0 * inv_r2 * inv_r6 * (2.0 * inv_r6 - 1.0));
                for (std::size_t d = 0; d < DIM; ++d) {
                    const double f = f_over_r * dr[d];
                    forces[i][d] += f;
                    forces[j][d] -= f;
                }
                continue;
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

    // Exact confining box potential and COM-coupled gradient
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
            E_box += 1e60;
            const double coeff = 20.0 * inv_box_sq * 1e54;
            for (std::size_t d = 0; d < DIM; ++d) {
                box_grad[i][d] = coeff * rel[d];
                grad_mean[d] += box_grad[i][d];
            }
        } else {
            const double r9 = power<9>(ratio);
            E_box += r9 * ratio; // ratio^10
            const double coeff = 20.0 * inv_box_sq * r9;
            for (std::size_t d = 0; d < DIM; ++d) {
                box_grad[i][d] = coeff * rel[d];
                grad_mean[d] += box_grad[i][d];
            }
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

template <std::size_t DIM, std::size_t C_SIZE>
inline void remove_com_velocity(std::array<std::array<double, DIM>, C_SIZE>& velocities) {
    if constexpr (C_SIZE <= 1) {
        return;
    }
    std::array<double, DIM> v_cm{};
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        add_inplace(v_cm, velocities[i]);
    }
    divide_inplace(v_cm, static_cast<double>(C_SIZE));
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        subtract_inplace(velocities[i], v_cm);
    }
}

template <std::size_t DIM, std::size_t C_SIZE>
inline double kinetic_energy(const std::array<std::array<double, DIM>, C_SIZE>& velocities) {
    double K = 0.0;
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        for (std::size_t d = 0; d < DIM; ++d) {
            K += velocities[i][d] * velocities[i][d];
        }
    }
    return 0.5 * K; // reduced mass m = 1
}

template <std::size_t DIM, std::size_t C_SIZE>
inline void sample_maxwell_boltzmann(
    std::array<std::array<double, DIM>, C_SIZE>& velocities,
    double beta,
    std::mt19937_64& rng,
    bool zero_com = true) {
    const double sigma_v = (beta > 0.0) ? std::sqrt(1.0 / beta) : 0.0;
    std::normal_distribution<double> normal(0.0, 1.0);
    for (std::size_t i = 0; i < C_SIZE; ++i) {
        for (std::size_t d = 0; d < DIM; ++d) {
            velocities[i][d] = sigma_v * normal(rng);
        }
    }
    if (zero_com) {
        remove_com_velocity<DIM, C_SIZE>(velocities);
    }
}

// Gentle capped steepest-descent minimization to relax close initial contacts before MD starts.
template <std::size_t DIM, std::size_t C_SIZE>
inline void minimize_ljc_positions(
    std::array<std::array<double, DIM>, C_SIZE>& positions,
    std::array<double, DIM>& center,
    double box_size,
    std::size_t max_steps = 200,
    double max_disp = 0.02) {
    std::array<std::array<double, DIM>, C_SIZE> forces{};
    for (std::size_t step = 0; step < max_steps; ++step) {
        (void)compute_ljc_forces_and_energy<DIM, C_SIZE>(positions, center, box_size, forces);
        double max_f = 0.0;
        for (std::size_t i = 0; i < C_SIZE; ++i) {
            double f2 = 0.0;
            for (std::size_t d = 0; d < DIM; ++d) {
                f2 += forces[i][d] * forces[i][d];
            }
            max_f = std::max(max_f, std::sqrt(f2));
        }
        if (max_f < 1e-3 || !std::isfinite(max_f)) {
            break;
        }
        const double scale = std::min(1e-4, max_disp / max_f);
        for (std::size_t i = 0; i < C_SIZE; ++i) {
            for (std::size_t d = 0; d < DIM; ++d) {
                positions[i][d] += scale * forces[i][d];
            }
        }
        center = calculate_center<DIM, C_SIZE>(positions);
        centralize_positions<DIM, C_SIZE>(positions, center);
    }
}

// Classical BAOAB Langevin Molecular Dynamics model for Lennard-Jones clusters.
// Satisfies LocalReplicaModel so it drops directly into PT, PINS, and PINS_DUAL
// without modifying any existing replica-exchange code.
//
// Reduced LJ units: m = sigma = epsilon = k_B = 1.
// Under swap events, exact Sugita-Okamoto velocity rescaling v *= sqrt(beta_old / beta_new)
// is applied lazily inside sync_temperature() (unit Jacobian for arbitrary S_K permutations).
template <std::size_t DIM, std::size_t C_SIZE, std::size_t STEPS_PER_UPDATE = 1>
class LJC_Langevin {
public:
    static constexpr std::size_t N_DOF = (C_SIZE > 1) ? (DIM * (C_SIZE - 1)) : DIM;

    struct State {
        double E = 0.0;                 // Potential energy U(q)
        double K = 0.0;                 // Kinetic energy K(v)
        double last_beta = -1.0;        // Last thermostat beta seen (for lazy swap rescaling)
        double max_energy_drift = 0.0;  // Tracks |E_cached - E_exact| (or NVE total energy drift)
        std::array<std::array<double, DIM>, C_SIZE> positions{};
        std::array<std::array<double, DIM>, C_SIZE> velocities{};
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
            for (std::size_t i = 0; i < C_SIZE; ++i) {
                state.velocities[i].fill(0.0);
            }
            state.E = compute_ljc_forces_and_energy<DIM, C_SIZE>(
                state.positions, state.center, parameters.box_size, state.forces);
            state.K = 0.0;
            state.last_beta = -1.0;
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
            double dt;
            double gamma;
            bool resample_on_swap = false;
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

    static void sync_temperature(State& state, Ensemble& ensemble) {
        const double beta = ensemble.p.beta;
        if (state.last_beta <= 0.0) {
            sample_maxwell_boltzmann<DIM, C_SIZE>(
                state.velocities, beta, ensemble.rng, /*zero_com=*/true);
            state.K = kinetic_energy<DIM, C_SIZE>(state.velocities);
            state.last_beta = beta;
            return;
        }
        if (state.last_beta != beta) {
            if (ensemble.p.resample_on_swap) {
                sample_maxwell_boltzmann<DIM, C_SIZE>(
                    state.velocities, beta, ensemble.rng, /*zero_com=*/true);
            } else {
                // Exact Sugita-Okamoto velocity rescaling: preserves Maxwell-Boltzmann
                // statistics with unit Jacobian for any replica permutation in S_K.
                const double scale = std::sqrt(state.last_beta / beta);
                for (std::size_t i = 0; i < C_SIZE; ++i) {
                    multiply_inplace(state.velocities[i], scale);
                }
            }
            state.K = kinetic_energy<DIM, C_SIZE>(state.velocities);
            state.last_beta = beta;
        }
    }

    // One BAOAB Langevin integration step (reduces to symplectic Velocity Verlet when gamma == 0).
    static void step(State& state, Ensemble& ensemble) {
        const double dt = ensemble.p.dt;
        const double half_dt = 0.5 * dt;
        const double gamma = ensemble.p.gamma;
        const double beta = ensemble.p.beta;

        // B: half kick
        for (std::size_t i = 0; i < C_SIZE; ++i) {
            for (std::size_t d = 0; d < DIM; ++d) {
                state.velocities[i][d] += half_dt * state.forces[i][d];
            }
        }

        // A: half drift
        for (std::size_t i = 0; i < C_SIZE; ++i) {
            for (std::size_t d = 0; d < DIM; ++d) {
                state.positions[i][d] += half_dt * state.velocities[i][d];
            }
        }

        // O: exact Ornstein-Uhlenbeck velocity thermostat (skipped when gamma == 0 -> NVE)
        if (gamma > 0.0) {
            const double c1 = std::exp(-gamma * dt);
            const double c2 = std::sqrt((1.0 - c1 * c1) / beta);
            std::normal_distribution<double> normal(0.0, 1.0);
            for (std::size_t i = 0; i < C_SIZE; ++i) {
                for (std::size_t d = 0; d < DIM; ++d) {
                    state.velocities[i][d] = c1 * state.velocities[i][d] + c2 * normal(ensemble.rng);
                }
            }
            remove_com_velocity<DIM, C_SIZE>(state.velocities);
        }

        // A: half drift
        for (std::size_t i = 0; i < C_SIZE; ++i) {
            for (std::size_t d = 0; d < DIM; ++d) {
                state.positions[i][d] += half_dt * state.velocities[i][d];
            }
        }

        state.center = calculate_center<DIM, C_SIZE>(state.positions);
        if (gamma > 0.0) {
            centralize_positions<DIM, C_SIZE>(state.positions, state.center);
        }

        // Force + potential energy evaluation (single O(N^2) pass per step)
        state.E = compute_ljc_forces_and_energy<DIM, C_SIZE>(
            state.positions, state.center, state.p.box_size, state.forces);

        // B: half kick
        for (std::size_t i = 0; i < C_SIZE; ++i) {
            for (std::size_t d = 0; d < DIM; ++d) {
                state.velocities[i][d] += half_dt * state.forces[i][d];
            }
        }

        state.K = kinetic_energy<DIM, C_SIZE>(state.velocities);
        ensemble.time++;
    }

    static void update(State& state, Ensemble& ensemble) {
        sync_temperature(state, ensemble);
        for (std::size_t i = 0; i < STEPS_PER_UPDATE; ++i) {
            step(state, ensemble);
        }
    }

    static std::string get_header(const std::string& delimiter) {
        return "time" + delimiter + "E" + delimiter + "gyration" + delimiter +
               "K" + delimiter + "T_kin";
    }

    static std::string get_measurement(
        State& state,
        Ensemble& ensemble,
        const std::string& delimiter) {
        const double gyration = calculate_gyration_radius<DIM, C_SIZE>(state.positions, state.center);
        double K_eff = state.K;
        if (state.last_beta > 0.0 && state.last_beta != ensemble.p.beta) {
            K_eff = state.K * (state.last_beta / ensemble.p.beta);
        }
        const double t_kin = (2.0 * K_eff) / static_cast<double>(N_DOF);
        return std::to_string(ensemble.time) + delimiter + std::to_string(state.E) + delimiter +
               std::to_string(gyration) + delimiter + std::to_string(K_eff) + delimiter +
               std::to_string(t_kin);
    }
};

static_assert(LocalReplicaModel<LJC_Langevin<3, 4, 1>>);
