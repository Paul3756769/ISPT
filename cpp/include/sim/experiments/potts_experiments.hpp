#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "io/json_tools.hpp"
#include "sim/experiments/ljc_experiments.hpp"
#include "sim/ispt.hpp"
#include "sim/models/potts.hpp"
#include "sim/pt.hpp"
#include "sim/replica_exchange.hpp"
#include "sim/simulation.hpp"

namespace potts_experiments {

template <std::size_t Q, std::size_t L, std::size_t DIM, std::size_t N_REPLICAS, std::size_t MOVES_PER_UPDATE = 1>
inline typename Replicas<Potts<Q, L, DIM, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters
make_state_params(double J) {
    typename Replicas<Potts<Q, L, DIM, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters p;
    for (std::size_t i = 0; i < N_REPLICAS; ++i) {
        p.params[i] = {J};
    }
    return p;
}

template <std::size_t Q, std::size_t L, std::size_t DIM, std::size_t N_REPLICAS, std::size_t MOVES_PER_UPDATE = 1>
inline typename GeneralizedEnsemble<Potts<Q, L, DIM, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters
make_ge_params(const std::array<double, N_REPLICAS>& betas) {
    typename GeneralizedEnsemble<Potts<Q, L, DIM, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters p;
    for (std::size_t i = 0; i < N_REPLICAS; ++i) {
        p.params[i] = {betas[i]};
    }
    return p;
}

template <std::size_t Q, std::size_t L, std::size_t DIM, std::size_t N_REPLICAS, std::size_t BLOCK_SIZE, std::size_t MOVES_PER_UPDATE = 1>
inline void dispatch_equilibrium(int argc, char** argv, const std::string& algo_name) {
    const CommandArgs args = parse_command_args(argc, argv);
    const json j = read_json(args.json_path);
    const json parameters = get_json(j, "parameters");
    const json data_format = get_json(j, "data_format");
    const std::string delim = get_value_or<std::string>(data_format, "delimiter", ";");
    const std::string comment = get_value_or<std::string>(data_format, "comment", "#");

    check_parameter<std::size_t>(parameters, "dim", DIM);
    check_parameter<std::size_t>(parameters, "L", L);
    check_parameter<std::size_t>(parameters, "Q", Q);
    check_parameter<std::size_t>(parameters, "n_replicas", N_REPLICAS);
    if (parameters.contains("moves_per_update")) {
        check_parameter<std::size_t>(parameters, "moves_per_update", MOVES_PER_UPDATE);
    }

    const auto betas = get_array<double, N_REPLICAS>(parameters, "betas");
    const double J = get_value_or<double>(parameters, "J", 1.0);
    const int n_measurements = get_value<int>(parameters, "n_measurements");
    const int updates_per_measurement = get_value_or<int>(parameters, "updates_per_measurement", 1);

    using Model = Potts<Q, L, DIM, MOVES_PER_UPDATE>;
    auto sp = make_state_params<Q, L, DIM, N_REPLICAS, MOVES_PER_UPDATE>(J);
    auto gep = make_ge_params<Q, L, DIM, N_REPLICAS, MOVES_PER_UPDATE>(betas);

    std::vector<RunStats> stats;
    for (int i = 0; i < args.n_samples; ++i) {
        const std::uint64_t seed = detail_exp::next_sample_seed(args, parameters, i);
        const std::string filepath = generate_unique_filepath(args.json_path, args.data_dir, ".dat");
        if (algo_name == "pt") {
            using Algo = PT<Model, N_REPLICAS, (N_REPLICAS > 1 ? N_REPLICAS - 1 : 1)>;
            const double swap_rate = get_value<double>(parameters, "swap_rate");
            typename Algo::Ensemble::Parameters ep = {gep, swap_rate};
            stats.push_back(simulation<Algo>(
                sp, ep, filepath, delim, comment, updates_per_measurement, n_measurements, seed));
        } else if (algo_name == "pins" || algo_name == "full_ispt") {
            using Algo = PINS<Model, N_REPLICAS, BLOCK_SIZE>;
            typename Algo::Ensemble::Parameters ep = {gep};
            stats.push_back(simulation<Algo>(
                sp, ep, filepath, delim, comment, updates_per_measurement, n_measurements, seed));
        } else if (algo_name == "pins_dual") {
            using Algo = PINS_DUAL<Model, N_REPLICAS, BLOCK_SIZE>;
            typename Algo::Ensemble::Parameters ep = {gep};
            stats.push_back(simulation<Algo>(
                sp, ep, filepath, delim, comment, updates_per_measurement, n_measurements, seed));
        } else {
            throw std::runtime_error("Unknown algorithm: " + algo_name);
        }
    }
    detail_exp::maybe_write_run_meta(args, j, "potts", algo_name, "equilibrium", stats);
}

template <std::size_t Q, std::size_t L, std::size_t DIM, std::size_t N_REPLICAS, std::size_t BLOCK_SIZE, std::size_t MOVES_PER_UPDATE = 1>
inline void dispatch_relaxation(int argc, char** argv, const std::string& algo_name) {
    const CommandArgs args = parse_command_args(argc, argv);
    const json j = read_json(args.json_path);
    const json parameters = get_json(j, "parameters");
    const json data_format = get_json(j, "data_format");
    const std::string delim = get_value_or<std::string>(data_format, "delimiter", ";");
    const std::string comment = get_value_or<std::string>(data_format, "comment", "#");

    check_parameter<std::size_t>(parameters, "dim", DIM);
    check_parameter<std::size_t>(parameters, "L", L);
    check_parameter<std::size_t>(parameters, "Q", Q);
    check_parameter<std::size_t>(parameters, "n_replicas", N_REPLICAS);
    if (parameters.contains("moves_per_update")) {
        check_parameter<std::size_t>(parameters, "moves_per_update", MOVES_PER_UPDATE);
    }

    const auto betas1 = get_array<double, N_REPLICAS>(parameters, "betas_1");
    const auto betas2 = get_array<double, N_REPLICAS>(parameters, "betas_2");
    const double J = get_value_or<double>(parameters, "J", 1.0);
    const int n_cycles = get_value<int>(parameters, "n_cycles");
    const int n_meas_1 = get_value<int>(parameters, "n_measurements_1");
    const int n_meas_2 = get_value<int>(parameters, "n_measurements_2");
    const int upd_1 = get_value_or<int>(parameters, "updates_per_measurement_1", 1);
    const int upd_2 = get_value_or<int>(parameters, "updates_per_measurement_2", 1);
    const int upd_eq = get_value_or<int>(parameters, "updates_equilibration", 0);

    using Model = Potts<Q, L, DIM, MOVES_PER_UPDATE>;
    auto sp = make_state_params<Q, L, DIM, N_REPLICAS, MOVES_PER_UPDATE>(J);
    auto gep1 = make_ge_params<Q, L, DIM, N_REPLICAS, MOVES_PER_UPDATE>(betas1);
    auto gep2 = make_ge_params<Q, L, DIM, N_REPLICAS, MOVES_PER_UPDATE>(betas2);

    std::vector<RunStats> stats;
    for (int i = 0; i < args.n_samples; ++i) {
        const std::uint64_t seed = detail_exp::next_sample_seed(args, parameters, i);
        const std::string filepath = generate_unique_filepath(args.json_path, args.data_dir, ".dat");
        if (algo_name == "pt") {
            using Algo = PT<Model, N_REPLICAS, (N_REPLICAS > 1 ? N_REPLICAS - 1 : 1)>;
            const double swap_rate = get_value<double>(parameters, "swap_rate");
            typename Algo::Ensemble::Parameters ep1 = {gep1, swap_rate};
            typename Algo::Ensemble::Parameters ep2 = {gep2, swap_rate};
            stats.push_back(relaxation_simulation<Algo>(
                filepath, delim, comment, sp, ep1, ep2, upd_1, upd_2, n_meas_1, n_meas_2, n_cycles, seed, upd_eq));
        } else if (algo_name == "pins" || algo_name == "full_ispt") {
            using Algo = PINS<Model, N_REPLICAS, BLOCK_SIZE>;
            typename Algo::Ensemble::Parameters ep1 = {gep1};
            typename Algo::Ensemble::Parameters ep2 = {gep2};
            stats.push_back(relaxation_simulation<Algo>(
                filepath, delim, comment, sp, ep1, ep2, upd_1, upd_2, n_meas_1, n_meas_2, n_cycles, seed, upd_eq));
        } else if (algo_name == "pins_dual") {
            using Algo = PINS_DUAL<Model, N_REPLICAS, BLOCK_SIZE>;
            typename Algo::Ensemble::Parameters ep1 = {gep1};
            typename Algo::Ensemble::Parameters ep2 = {gep2};
            stats.push_back(relaxation_simulation<Algo>(
                filepath, delim, comment, sp, ep1, ep2, upd_1, upd_2, n_meas_1, n_meas_2, n_cycles, seed, upd_eq));
        } else {
            throw std::runtime_error("Unknown algorithm: " + algo_name);
        }
    }
    detail_exp::maybe_write_run_meta(args, j, "potts", algo_name, "relaxation", stats);
}

} // namespace potts_experiments
