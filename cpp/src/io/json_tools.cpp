#include "io/json_tools.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>

namespace fs = std::filesystem;

json read_json(const std::string& json_path) {
    if (!valid_file(json_path)) {
        throw std::runtime_error("JSON file does not exist: " + json_path);
    }
    std::ifstream file(json_path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open JSON file: " + json_path);
    }
    json j;
    file >> j;
    return j;
}

void write_json(const std::string& json_path, const json& j) {
    fs::path out(json_path);
    if (out.has_parent_path()) {
        fs::create_directories(out.parent_path());
    }
    std::ofstream file(out, std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to write JSON file: " + json_path);
    }
    file << j.dump(2) << '\n';
}

bool valid_dir(const std::string& path) {
    try {
        return fs::exists(path) && fs::is_directory(path);
    } catch (const fs::filesystem_error&) {
        return false;
    }
}

bool valid_file(const std::string& path) {
    try {
        return fs::exists(path) && fs::is_regular_file(path);
    } catch (const fs::filesystem_error&) {
        return false;
    }
}

std::string get_filename(const std::string& path) {
    return fs::path(path).stem().string();
}

std::string generate_unique_id() {
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dis(1000, 9999);
    int r = dis(gen);

    std::tm tm_buf{};
    localtime_r(&time, &tm_buf);

    std::ostringstream ss;
    ss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S_")
       << std::setfill('0') << std::setw(3) << ms.count() << '_' << r;
    return ss.str();
}

CommandArgs parse_command_args(int argc, char** argv) {
    CommandArgs args;
    if (argc < 2) {
        throw std::runtime_error(
            std::string("Usage: ") + argv[0] +
            " <json_file> [-data <dir>] [-n <samples>] [-seed <uint64>] [-meta <path>]");
    }

    args.json_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-data" && i + 1 < argc) {
            args.data_dir = argv[++i];
        } else if (arg == "-n" && i + 1 < argc) {
            args.n_samples = std::stoi(argv[++i]);
            if (args.n_samples <= 0) {
                throw std::runtime_error("Number of samples (-n) must be positive.");
            }
        } else if (arg == "-seed" && i + 1 < argc) {
            args.has_seed_override = true;
            args.seed_override = std::stoull(argv[++i]);
        } else if (arg == "-meta" && i + 1 < argc) {
            args.meta_path = argv[++i];
        } else {
            throw std::runtime_error("Unknown or incomplete argument: " + arg);
        }
    }

    if (!valid_file(args.json_path)) {
        throw std::runtime_error("JSON file does not exist: " + args.json_path);
    }
    fs::create_directories(args.data_dir);
    return args;
}

std::string generate_unique_filepath(
    const std::string& json_path,
    const std::string& data_dir,
    std::string extension) {
    std::string base_filename = get_filename(json_path);
    std::string unique_id = generate_unique_id();
    if (!extension.empty() && extension[0] != '.') {
        extension = "." + extension;
    }
    return (fs::path(data_dir) / (base_filename + "_" + unique_id + extension)).string();
}

json get_json(const json& j, const std::string& key) {
    return get_value<json>(j, key);
}

int get_int(const json& j, const std::string& key) {
    return get_value<int>(j, key);
}

double get_double(const json& j, const std::string& key) {
    return get_value<double>(j, key);
}

std::string get_string(const json& j, const std::string& key) {
    return get_value<std::string>(j, key);
}
