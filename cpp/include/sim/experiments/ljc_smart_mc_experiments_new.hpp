#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "io/json_tools.hpp"
#include "sim/experiments/ljc_experiments.hpp"
#include "sim/ispt.hpp"
#include "sim/models/ljc_smart_mc_new.hpp"
#include "sim/pt.hpp"
#include "sim/replica_exchange.hpp"
#include "sim/simulation.hpp"

namespace ljc_smart_mc_experiments {

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t MOVES_PER_UPDATE = 1>
inline typename Replicas<LJC_SmartMC<DIM, C_SIZE, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters
make_state_params(double box_size) {
    typename Replicas<LJC_SmartMC<DIM, C_SIZE, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters p;
    for (std::size_t i = 0; i < N_REPLICAS; ++i) {
        p.params[i] = {box_size};
    }
    return p;
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t MOVES_PER_UPDATE = 1>
inline typename GeneralizedEnsemble<LJC_SmartMC<DIM, C_SIZE, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters
make_ge_params(
    const std::array<double, N_REPLICAS>& betas,
    const std::array<double, N_REPLICAS>& step_As) {
    typename GeneralizedEnsemble<LJC_SmartMC<DIM, C_SIZE, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters p;
    for (std::size_t i = 0; i < N_REPLICAS; ++i) {
        p.params[i] = {betas[i], step_As[i]};
    }
    return p;
}

template <std::size_t N_REPLICAS>
inline std::array<double, N_REPLICAS> read_step_As(const json& parameters) {
    if (parameters.contains("A") || parameters.contains("As")) {
        return get_scalar_or_array<double, N_REPLICAS>(parameters, "A", "As");
    }
    return get_scalar_or_array<double, N_REPLICAS>(parameters, "dt", "dts");
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t MOVES_PER_UPDATE = 1>
inline RunStats run_pt_equilibrium(
    const std::string& filepath,
    const std::array<double, N_REPLICAS>& betas,
    const std::array<double, N_REPLICAS>& step_As,
    double box_size,
    double swap_rate,
    int n_measurements,
    int updates_per_measurement,
    std::uint64_t seed,
    bool quiet = false) {
    using Model = LJC_SmartMC<DIM, C_SIZE, MOVES_PER_UPDATE>;
    using Algo = PT<Model, N_REPLICAS, (N_REPLICAS > 1 ? N_REPLICAS - 1 : 1)>;
    auto sp = make_state_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(box_size);
    auto gep = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas, step_As);
    typename Algo::Ensemble::Parameters ep = {gep, swap_rate};
    return simulation<Algo>(sp, ep, filepath, updates_per_measurement, n_measurements, seed, quiet);
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t BLOCK_SIZE, std::size_t MOVES_PER_UPDATE = 1>
inline RunStats run_pins_equilibrium(
    const std::string& filepath,
    const std::array<double, N_REPLICAS>& betas,
    const std::array<double, N_REPLICAS>& step_As,
    double box_size,
    int n_measurements,
    int updates_per_measurement,
    std::uint64_t seed,
    bool quiet = false) {
    using Model = LJC_SmartMC<DIM, C_SIZE, MOVES_PER_UPDATE>;
    using Algo = PINS<Model, N_REPLICAS, BLOCK_SIZE>;
    auto sp = make_state_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(box_size);
    auto gep = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas, step_As);
    typename Algo::Ensemble::Parameters ep = {gep};
    return simulation<Algo>(sp, ep, filepath, updates_per_measurement, n_measurements, seed, quiet);
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t BLOCK_SIZE, std::size_t MOVES_PER_UPDATE = 1>
inline RunStats run_pins_dual_equilibrium(
    const std::string& filepath,
    const std::array<double, N_REPLICAS>& betas,
    const std::array<double, N_REPLICAS>& step_As,
    double box_size,
    int n_measurements,
    int updates_per_measurement,
    std::uint64_t seed,
    bool quiet = false) {
    using Model = LJC_SmartMC<DIM, C_SIZE, MOVES_PER_UPDATE>;
    using Algo = PINS_DUAL<Model, N_REPLICAS, BLOCK_SIZE>;
    auto sp = make_state_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(box_size);
    auto gep = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas, step_As);
    typename Algo::Ensemble::Parameters ep = {gep};
    return simulation<Algo>(sp, ep, filepath, updates_per_measurement, n_measurements, seed, quiet);
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t BLOCK_SIZE, std::size_t MOVES_PER_UPDATE = 1>
inline void dispatch_equilibrium(int argc, char** argv, const std::string& algo_name) {
    const CommandArgs args = parse_command_args(argc, argv);
    const json j = read_json(args.json_path);
    const json parameters = get_json(j, "parameters");
    const json data_format = get_json(j, "data_format");
    const std::string delim = get_value_or<std::string>(data_format, "delimiter", ";");
    const std::string comment = get_value_or<std::string>(data_format, "comment", "#");

    check_parameter<std::size_t>(parameters, "dim", DIM);
    check_parameter<std::size_t>(parameters, "c_size", C_SIZE);
    check_parameter<std::size_t>(parameters, "n_replicas", N_REPLICAS);
    if (parameters.contains("moves_per_update")) {
        check_parameter<std::size_t>(parameters, "moves_per_update", MOVES_PER_UPDATE);
    }

    const auto betas = get_array<double, N_REPLICAS>(parameters, "betas");
    const auto step_As = read_step_As<N_REPLICAS>(parameters);
    const double box_size = get_value<double>(parameters, "box_size");
    const int n_measurements = get_value<int>(parameters, "n_measurements");
    const int updates_per_measurement = get_value_or<int>(parameters, "updates_per_measurement", 1);

    using Model = LJC_SmartMC<DIM, C_SIZE, MOVES_PER_UPDATE>;
    auto sp = make_state_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(box_size);
    auto gep = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas, step_As);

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
    detail_exp::maybe_write_run_meta(args, j, "ljc_smart_mc", algo_name, "equilibrium", stats);
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t BLOCK_SIZE, std::size_t MOVES_PER_UPDATE = 1>
inline void dispatch_relaxation(int argc, char** argv, const std::string& algo_name) {
    const CommandArgs args = parse_command_args(argc, argv);
    const json j = read_json(args.json_path);
    const json parameters = get_json(j, "parameters");
    const json data_format = get_json(j, "data_format");
    const std::string delim = get_value_or<std::string>(data_format, "delimiter", ";");
    const std::string comment = get_value_or<std::string>(data_format, "comment", "#");

    check_parameter<std::size_t>(parameters, "dim", DIM);
    check_parameter<std::size_t>(parameters, "c_size", C_SIZE);
    check_parameter<std::size_t>(parameters, "n_replicas", N_REPLICAS);
    if (parameters.contains("moves_per_update")) {
        check_parameter<std::size_t>(parameters, "moves_per_update", MOVES_PER_UPDATE);
    }

    const auto betas1 = get_array<double, N_REPLICAS>(parameters, "betas_1");
    const auto betas2 = get_array<double, N_REPLICAS>(parameters, "betas_2");
    const auto step_As1 = read_step_As<N_REPLICAS>(parameters);
    const auto step_As2 = parameters.contains("As_2")
        ? get_array<double, N_REPLICAS>(parameters, "As_2")
        : step_As1;
    const double box_size = get_value<double>(parameters, "box_size");
    const int n_cycles = get_value<int>(parameters, "n_cycles");
    const int n_meas_1 = get_value<int>(parameters, "n_measurements_1");
    const int n_meas_2 = get_value<int>(parameters, "n_measurements_2");
    const int upd_1 = get_value_or<int>(parameters, "updates_per_measurement_1", 1);
    const int upd_2 = get_value_or<int>(parameters, "updates_per_measurement_2", 1);
    const int upd_eq = get_value_or<int>(parameters, "updates_equilibration", 0);

    using Model = LJC_SmartMC<DIM, C_SIZE, MOVES_PER_UPDATE>;
    auto sp = make_state_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(box_size);
    auto gep1 = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas1, step_As1);
    auto gep2 = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas2, step_As2);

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
    detail_exp::maybe_write_run_meta(args, j, "ljc_smart_mc", algo_name, "relaxation", stats);
}

} // namespace ljc_smart_mc_experiments
