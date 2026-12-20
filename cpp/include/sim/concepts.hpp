#pragma once

#include <concepts>
#include <cstdint>
#include <string>

template <typename MC>
concept MarkovChain = requires(
    typename MC::State::Parameters& state_parameters,
    typename MC::Ensemble::Parameters& ensemble_parameters,
    typename MC::State& state,
    typename MC::Ensemble& ensemble,
    std::uint64_t seed) {
    { MC::State::init(state_parameters, seed) } -> std::same_as<typename MC::State>;
    { MC::Ensemble::init(ensemble_parameters, seed) } -> std::same_as<typename MC::Ensemble>;
    { MC::update(state, ensemble) };
    { MC::get_header(";") } -> std::same_as<std::string>;
    { MC::get_measurement(state, ensemble, ";") } -> std::same_as<std::string>;
};

template <typename MC>
concept LocalReplicaModel = MarkovChain<MC> &&
    requires(const typename MC::State& state, const typename MC::Ensemble& ensemble) {
        { state.get_energy() } -> std::convertible_to<double>;
        { ensemble.get_beta() } -> std::convertible_to<double>;
    };
