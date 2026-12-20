#include "io/data_reader.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

int find_index_of(const std::string& line, const std::string& name, char delimiter) {
    if (line.empty()) {
        throw std::runtime_error("Header line is empty");
    }
    std::istringstream ss(line);
    std::string token;
    int i = 0;
    while (std::getline(ss, token, delimiter)) {
        if (token == name) {
            return i;
        }
        ++i;
    }
    return -1;
}

double get_double_at_index(const std::string& line, int index, char delimiter) {
    if (index < 0) {
        throw std::out_of_range("Negative column index: " + std::to_string(index));
    }
    std::istringstream ss(line);
    std::string token;
    int i = 0;
    while (std::getline(ss, token, delimiter)) {
        if (i == index) {
            return std::stod(token);
        }
        ++i;
    }
    throw std::out_of_range("Column index out of range: " + std::to_string(index));
}

double calculateColumnAverage(
    const std::string& filename,
    char delimiter,
    char comment,
    const std::string& col_name,
    int burnin) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + filename);
    }

    std::string line;
    int column_index = -1;
    double sum = 0.0;
    int count = 0;
    bool header_found = false;

    while (std::getline(file, line)) {
        if (line.empty() || line[0] == comment) {
            continue;
        }
        if (!header_found) {
            column_index = find_index_of(line, col_name, delimiter);
            header_found = true;
            continue;
        }
        if (column_index == -1) {
            continue;
        }
        if (burnin > 0) {
            --burnin;
            continue;
        }
        sum += get_double_at_index(line, column_index, delimiter);
        ++count;
    }
    return count > 0 ? sum / static_cast<double>(count) : 0.0;
}
