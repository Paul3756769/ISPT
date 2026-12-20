#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>

#include "io/file_writer.hpp"
#include "sim/concepts.hpp"

struct RunStats {
    double wall_seconds = 0.0;
    std::size_t total_updates = 0;
    std::size_t n_measurements = 0;
    double max_energy_drift = 0.0;
    std::uint64_t seed = 0;
    std::string filepath;
};

template <MarkovChain MC>
inline std::string sweep(
    typename MC::State& state,
    typename MC::Ensemble& ensemble,
    int sweep_length,
    const std::string& delimiter) {
    for (int i = 0; i < sweep_length; ++i) {
        MC::update(state, ensemble);
    }
    return MC::get_measurement(state, ensemble, delimiter);
}

template <MarkovChain MC>
inline RunStats simulation(
    typename MC::State::Parameters& state_parameters,
    typename MC::Ensemble::Parameters& ensemble_parameters,
    const std::string& filepath,
    const std::string& delimiter,
    const std::string& comment,
    int updates_per_measurement,
    int n_measurements,
    std::uint64_t seed,
    bool quiet = false) {
    (void)comment;
    const auto t_start = std::chrono::steady_clock::now();

    FileWriter<> file(filepath);
    if (!file.write_line(MC::get_header(delimiter))) {
        throw std::runtime_error("Failed writing header to " + filepath);
    }

    typename MC::State state = MC::State::init(state_parameters, seed);
    typename MC::Ensemble ensemble = MC::Ensemble::init(ensemble_parameters, seed + 1ULL);

    const int progress_step = (n_measurements >= 10) ? (n_measurements / 10) : 1;
    if (!quiet) {
        std::cout << "Running simulation: " << filepath << " [" << std::flush;
    }

    for (int i = 0; i < n_measurements; ++i) {
        const std::string row = sweep<MC>(state, ensemble, updates_per_measurement, delimiter);
        if (!file.write_line(row)) {
            throw std::runtime_error("Failed writing row to " + filepath);
        }
        if (!quiet && (i % progress_step == 0)) {
            std::cout << "=" << std::flush;
        }
    }
    file.flush();

    const auto t_end = std::chrono::steady_clock::now();
    RunStats stats;
    stats.wall_seconds = std::chrono::duration<double>(t_end - t_start).count();
    stats.total_updates =
        static_cast<std::size_t>(n_measurements) * static_cast<std::size_t>(updates_per_measurement);
    stats.n_measurements = static_cast<std::size_t>(n_measurements);
    stats.seed = seed;
    stats.filepath = filepath;
    if constexpr (requires(const typename MC::State& s) { s.get_max_energy_drift(); }) {
        stats.max_energy_drift = state.get_max_energy_drift();
    }

    if (!quiet) {
        std::cout << "] done in " << stats.wall_seconds << " s\n";
    }
    return stats;
}

template <MarkovChain MC>
inline RunStats simulation(
    typename MC::State::Parameters& state_parameters,
    typename MC::Ensemble::Parameters& ensemble_parameters,
    const std::string& filepath,
    int updates_per_measurement,
    int n_measurements,
    std::uint64_t seed,
    bool quiet = false) {
    return simulation<MC>(
        state_parameters,
        ensemble_parameters,
        filepath,
        ";",
        "#",
        updates_per_measurement,
        n_measurements,
        seed,
        quiet);
}

template <MarkovChain MC>
inline RunStats relaxation_simulation(
    const std::string& filepath,
    const std::string& delimiter,
    const std::string& comment,
    typename MC::State::Parameters& state_parameters,
    typename MC::Ensemble::Parameters& ensemble1_parameters,
    typename MC::Ensemble::Parameters& ensemble2_parameters,
    int updates_per_measurement_part1,
    int updates_per_measurement_part2,
    int n_measurements_part1,
    int n_measurements_part2,
    int n_cycles,
    std::uint64_t seed,
    int updates_equilibration = 0,
    bool quiet = false) {
    (void)comment;
    const auto t_start = std::chrono::steady_clock::now();

    FileWriter<> file(filepath);
    if (!file.write_line(MC::get_header(delimiter))) {
        throw std::runtime_error("Failed writing header to " + filepath);
    }

    typename MC::State state = MC::State::init(state_parameters, seed);
    typename MC::Ensemble ensemble1 = MC::Ensemble::init(ensemble1_parameters, seed + 1ULL);
    typename MC::Ensemble ensemble2 = MC::Ensemble::init(ensemble2_parameters, seed + 2ULL);

    for (int i = 0; i < updates_equilibration; ++i) {
        MC::update(state, ensemble1);
    }

    const int progress_step = (n_cycles >= 10) ? (n_cycles / 10) : 1;
    if (!quiet) {
        std::cout << "Running relaxation simulation: " << filepath << " [" << std::flush;
    }

    for (int c = 0; c < n_cycles; ++c) {
        for (int j = 0; j < n_measurements_part1; ++j) {
            if (!file.write_line(
                    sweep<MC>(state, ensemble1, updates_per_measurement_part1, delimiter))) {
                throw std::runtime_error("Failed writing row to " + filepath);
            }
        }
        for (int j = 0; j < n_measurements_part2; ++j) {
            if (!file.write_line(
                    sweep<MC>(state, ensemble2, updates_per_measurement_part2, delimiter))) {
                throw std::runtime_error("Failed writing row to " + filepath);
            }
        }
        if (!quiet && (c % progress_step == 0)) {
            std::cout << "=" << std::flush;
        }
    }
    file.flush();

    const auto t_end = std::chrono::steady_clock::now();
    RunStats stats;
    stats.wall_seconds = std::chrono::duration<double>(t_end - t_start).count();
    stats.total_updates =
        static_cast<std::size_t>(updates_equilibration) +
        static_cast<std::size_t>(n_cycles) *
            (static_cast<std::size_t>(n_measurements_part1) * updates_per_measurement_part1 +
             static_cast<std::size_t>(n_measurements_part2) * updates_per_measurement_part2);
    stats.n_measurements =
        static_cast<std::size_t>(n_cycles) *
        static_cast<std::size_t>(n_measurements_part1 + n_measurements_part2);
    stats.seed = seed;
    stats.filepath = filepath;
    if constexpr (requires(const typename MC::State& s) { s.get_max_energy_drift(); }) {
        stats.max_energy_drift = state.get_max_energy_drift();
    }

    if (!quiet) {
        std::cout << "] done in " << stats.wall_seconds << " s\n";
    }
    return stats;
}

template <MarkovChain MC>
inline RunStats relaxation_simulation(
    const std::string& filepath,
    typename MC::State::Parameters& state_parameters,
    typename MC::Ensemble::Parameters& ensemble1_parameters,
    typename MC::Ensemble::Parameters& ensemble2_parameters,
    int updates_per_measurement_part1,
    int updates_per_measurement_part2,
    int n_measurements_part1,
    int n_measurements_part2,
    int n_cycles,
    std::uint64_t seed,
    int updates_equilibration = 0,
    bool quiet = false) {
    return relaxation_simulation<MC>(
        filepath,
        ";",
        "#",
        state_parameters,
        ensemble1_parameters,
        ensemble2_parameters,
        updates_per_measurement_part1,
        updates_per_measurement_part2,
        n_measurements_part1,
        n_measurements_part2,
        n_cycles,
        seed,
        updates_equilibration,
        quiet);
}
