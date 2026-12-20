#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "io/json_tools.hpp"
#include "sim/ispt.hpp"
#include "sim/models/ljc_metropolis.hpp"
#include "sim/pt.hpp"
#include "sim/replica_exchange.hpp"
#include "sim/simulation.hpp"

namespace detail_exp {

inline std::uint64_t next_sample_seed(
    const CommandArgs& args,
    const json& parameters,
    int sample_idx) {
    if (args.has_seed_override) {
        return args.seed_override + static_cast<std::uint64_t>(sample_idx) * 10007ULL;
    }
    if (parameters.contains("seed")) {
        const auto base = parameters.at("seed").get<std::uint64_t>();
        return base + static_cast<std::uint64_t>(sample_idx) * 10007ULL;
    }
    std::random_device rd;
    return (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
}

inline void maybe_write_run_meta(
    const CommandArgs& args,
    const json& full_config,
    const std::string& model_name,
    const std::string& algo_name,
    const std::string& exp_name,
    const std::vector<RunStats>& sample_stats) {
    if (args.meta_path.empty()) {
        return;
    }
    json meta;
    meta["schema_version"] = "1.0";
    meta["model"] = model_name;
    meta["algorithm"] = algo_name;
    meta["experiment"] = exp_name;
    meta["config"] = full_config;
    meta["samples"] = json::array();
    double total_wall = 0.0;
    double max_drift = 0.0;
    for (const auto& st : sample_stats) {
        total_wall += st.wall_seconds;
        if (st.max_energy_drift > max_drift) {
            max_drift = st.max_energy_drift;
        }
        meta["samples"].push_back({
            {"filepath", st.filepath},
            {"seed", st.seed},
            {"wall_seconds", st.wall_seconds},
            {"total_updates", st.total_updates},
            {"n_measurements", st.n_measurements},
            {"max_energy_drift", st.max_energy_drift},
            {"updates_per_second", st.wall_seconds > 0.0 ? st.total_updates / st.wall_seconds : 0.0}
        });
    }
    meta["total_wall_seconds"] = total_wall;
    meta["max_energy_drift"] = max_drift;
    write_json(args.meta_path, meta);
}

} // namespace detail_exp

namespace ljc_experiments {

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t MOVES_PER_UPDATE = 1>
inline typename Replicas<LJC_Metropolis<DIM, C_SIZE, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters
make_state_params(double box_size) {
    typename Replicas<LJC_Metropolis<DIM, C_SIZE, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters p;
    for (std::size_t i = 0; i < N_REPLICAS; ++i) {
        p.params[i] = {box_size};
    }
    return p;
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t MOVES_PER_UPDATE = 1>
inline typename GeneralizedEnsemble<LJC_Metropolis<DIM, C_SIZE, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters
make_ge_params(
    const std::array<double, N_REPLICAS>& betas,
    const std::array<double, N_REPLICAS>& step_sizes) {
    typename GeneralizedEnsemble<LJC_Metropolis<DIM, C_SIZE, MOVES_PER_UPDATE>, N_REPLICAS>::Parameters p;
    for (std::size_t i = 0; i < N_REPLICAS; ++i) {
        p.params[i] = {betas[i], step_sizes[i]};
    }
    return p;
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t MOVES_PER_UPDATE = 1>
inline RunStats run_pt_equilibrium(
    const std::string& filepath,
    const std::array<double, N_REPLICAS>& betas,
    const std::array<double, N_REPLICAS>& step_sizes,
    double box_size,
    double swap_rate,
    int n_measurements,
    int updates_per_measurement,
    std::uint64_t seed,
    bool quiet = false) {
    using Model = LJC_Metropolis<DIM, C_SIZE, MOVES_PER_UPDATE>;
    using Algo = PT<Model, N_REPLICAS, (N_REPLICAS > 1 ? N_REPLICAS - 1 : 1)>;
    auto sp = make_state_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(box_size);
    auto gep = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas, step_sizes);
    typename Algo::Ensemble::Parameters ep = {gep, swap_rate};
    return simulation<Algo>(sp, ep, filepath, updates_per_measurement, n_measurements, seed, quiet);
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t BLOCK_SIZE, std::size_t MOVES_PER_UPDATE = 1>
inline RunStats run_pins_equilibrium(
    const std::string& filepath,
    const std::array<double, N_REPLICAS>& betas,
    const std::array<double, N_REPLICAS>& step_sizes,
    double box_size,
    int n_measurements,
    int updates_per_measurement,
    std::uint64_t seed,
    bool quiet = false) {
    using Model = LJC_Metropolis<DIM, C_SIZE, MOVES_PER_UPDATE>;
    using Algo = PINS<Model, N_REPLICAS, BLOCK_SIZE>;
    auto sp = make_state_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(box_size);
    auto gep = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas, step_sizes);
    typename Algo::Ensemble::Parameters ep = {gep};
    return simulation<Algo>(sp, ep, filepath, updates_per_measurement, n_measurements, seed, quiet);
}

template <std::size_t DIM, std::size_t C_SIZE, std::size_t N_REPLICAS, std::size_t BLOCK_SIZE, std::size_t MOVES_PER_UPDATE = 1>
inline RunStats run_pins_dual_equilibrium(
    const std::string& filepath,
    const std::array<double, N_REPLICAS>& betas,
    const std::array<double, N_REPLICAS>& step_sizes,
    double box_size,
    int n_measurements,
    int updates_per_measurement,
    std::uint64_t seed,
    bool quiet = false) {
    using Model = LJC_Metropolis<DIM, C_SIZE, MOVES_PER_UPDATE>;
    using Algo = PINS_DUAL<Model, N_REPLICAS, BLOCK_SIZE>;
    auto sp = make_state_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(box_size);
    auto gep = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas, step_sizes);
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
    const auto step_sizes = get_scalar_or_array<double, N_REPLICAS>(parameters, "step_size", "step_sizes");
    const double box_size = get_value<double>(parameters, "box_size");
    const int n_measurements = get_value<int>(parameters, "n_measurements");
    const int updates_per_measurement = get_value_or<int>(parameters, "updates_per_measurement", 1);

    using Model = LJC_Metropolis<DIM, C_SIZE, MOVES_PER_UPDATE>;
    auto sp = make_state_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(box_size);
    auto gep = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas, step_sizes);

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
    detail_exp::maybe_write_run_meta(args, j, "ljc", algo_name, "equilibrium", stats);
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
    const auto step_sizes1 = get_scalar_or_array<double, N_REPLICAS>(parameters, "step_size", "step_sizes");
    const auto step_sizes2 = parameters.contains("step_sizes_2")
        ? get_array<double, N_REPLICAS>(parameters, "step_sizes_2")
        : step_sizes1;
    const double box_size = get_value<double>(parameters, "box_size");
    const int n_cycles = get_value<int>(parameters, "n_cycles");
    const int n_meas_1 = get_value<int>(parameters, "n_measurements_1");
    const int n_meas_2 = get_value<int>(parameters, "n_measurements_2");
    const int upd_1 = get_value_or<int>(parameters, "updates_per_measurement_1", 1);
    const int upd_2 = get_value_or<int>(parameters, "updates_per_measurement_2", 1);
    const int upd_eq = get_value_or<int>(parameters, "updates_equilibration", 0);

    using Model = LJC_Metropolis<DIM, C_SIZE, MOVES_PER_UPDATE>;
    auto sp = make_state_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(box_size);
    auto gep1 = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas1, step_sizes1);
    auto gep2 = make_ge_params<DIM, C_SIZE, N_REPLICAS, MOVES_PER_UPDATE>(betas2, step_sizes2);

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
    detail_exp::maybe_write_run_meta(args, j, "ljc", algo_name, "relaxation", stats);
}

} // namespace ljc_experiments
