#pragma once

#include <string>

int find_index_of(const std::string& line, const std::string& name, char delimiter);
double get_double_at_index(const std::string& line, int index, char delimiter);
double calculateColumnAverage(
    const std::string& filename,
    char delimiter,
    char comment,
    const std::string& col_name = "E",
    int burnin = 0);
