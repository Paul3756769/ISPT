#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

template <typename T>
T get_value(const json& j, const std::string& key) {
    if (!j.contains(key)) {
        throw std::runtime_error("JSON key '" + key + "' is missing.");
    }
    try {
        return j.at(key).get<T>();
    } catch (const json::type_error& e) {
        throw std::runtime_error("Type mismatch for JSON key '" + key + "': " + e.what());
    }
}

template <typename T>
T get_value_or(const json& j, const std::string& key, T default_value) {
    if (!j.contains(key)) {
        return default_value;
    }
    try {
        return j.at(key).get<T>();
    } catch (const json::type_error& e) {
        throw std::runtime_error("Type mismatch for JSON key '" + key + "': " + e.what());
    }
}

template <typename T, std::size_t N>
std::array<T, N> get_array(const json& j, const std::string& key) {
    if (!j.contains(key)) {
        throw std::runtime_error("JSON key '" + key + "' is missing.");
    }
    if (!j.at(key).is_array()) {
        throw std::runtime_error("JSON key '" + key + "' must be an array.");
    }
    if (j.at(key).size() != N) {
        throw std::runtime_error(
            "JSON key '" + key + "' must have size " + std::to_string(N) +
            ", got " + std::to_string(j.at(key).size()) + ".");
    }
    std::array<T, N> arr{};
    for (std::size_t i = 0; i < N; ++i) {
        try {
            arr[i] = j.at(key).at(i).get<T>();
        } catch (const json::type_error& e) {
            throw std::runtime_error(
                "Type mismatch for JSON key '" + key + "' at index " + std::to_string(i) +
                ": " + e.what());
        }
    }
    return arr;
}

template <typename T, std::size_t N>
std::array<T, N> get_scalar_or_array(
    const json& j,
    const std::string& scalar_key,
    const std::string& array_key) {
    if (j.contains(array_key)) {
        return get_array<T, N>(j, array_key);
    }
    if (j.contains(scalar_key)) {
        if (j.at(scalar_key).is_array()) {
            return get_array<T, N>(j, scalar_key);
        }
        T val = get_value<T>(j, scalar_key);
        std::array<T, N> arr{};
        arr.fill(val);
        return arr;
    }
    throw std::runtime_error(
        "JSON must contain either '" + array_key + "' or '" + scalar_key + "'.");
}

template <typename T>
void check_value(const json& parameters, const std::string& name, T value) {
    T actual = get_value<T>(parameters, name);
    if (value != actual) {
        throw std::runtime_error(
            "Incompatible compile-time parameter '" + name +
            "': binary compiled with different value than JSON.");
    }
}

template <typename T>
void check_parameter(const json& parameters, const std::string& name, T value) {
    check_value(parameters, name, value);
}

struct CommandArgs {
    std::string json_path;
    std::string data_dir = ".";
    std::string meta_path = "";
    int n_samples = 1;
    bool has_seed_override = false;
    std::uint64_t seed_override = 0;
};

json read_json(const std::string& json_path);
void write_json(const std::string& json_path, const json& j);
bool valid_dir(const std::string& path);
bool valid_file(const std::string& path);
std::string get_filename(const std::string& path);
std::string generate_unique_id();
CommandArgs parse_command_args(int argc, char** argv);
std::string generate_unique_filepath(
    const std::string& json_path,
    const std::string& data_dir,
    std::string extension = ".dat");

json get_json(const json& j, const std::string& key);
int get_int(const json& j, const std::string& key);
double get_double(const json& j, const std::string& key);
std::string get_string(const json& j, const std::string& key);
