#pragma once

#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

template <std::size_t BUFFER_SIZE_BYTES = 4 * 1024 * 1024>
class FileWriter {
public:
    explicit FileWriter(const std::string& filepath) : buffer() {
        file_stream.open(filepath, std::ios::out | std::ios::trunc);
        if (!file_stream.is_open()) {
            throw std::runtime_error("Failed to open file: " + filepath);
        }
        buffer.reserve(BUFFER_SIZE_BYTES);
    }

    ~FileWriter() {
        if (file_stream.is_open()) {
            bool flushed = flush();
            file_stream.close();
            if (!flushed) {
                std::cerr << "Failed to flush data before closing file.\n";
            }
        }
    }

    FileWriter(const FileWriter&) = delete;
    FileWriter& operator=(const FileWriter&) = delete;

    bool write(const std::string& data) {
        if (!file_stream.is_open()) {
            std::cerr << "File is not open for writing.\n";
            return false;
        }
        if (buffer.size() + data.size() < BUFFER_SIZE_BYTES) {
            buffer += data;
            return true;
        }
        if (!flush()) {
            return false;
        }
        if (data.size() >= BUFFER_SIZE_BYTES) {
            file_stream << data;
            return file_stream.good();
        }
        buffer += data;
        return true;
    }

    bool write_line(const std::string& data) {
        if (!file_stream.is_open()) {
            std::cerr << "File is not open for writing.\n";
            return false;
        }
        const std::size_t needed = data.size() + 1;
        if (buffer.size() + needed < BUFFER_SIZE_BYTES) {
            buffer += data;
            buffer.push_back('\n');
            return true;
        }
        if (!flush()) {
            return false;
        }
        if (needed >= BUFFER_SIZE_BYTES) {
            file_stream << data << '\n';
            return file_stream.good();
        }
        buffer += data;
        buffer.push_back('\n');
        return true;
    }

    bool flush() {
        if (!file_stream.is_open()) {
            std::cerr << "File is not open for writing.\n";
            return false;
        }
        if (buffer.empty()) {
            return true;
        }
        file_stream << buffer;
        buffer.clear();
        return file_stream.good();
    }

    bool isOpen() const { return file_stream.is_open(); }

private:
    std::ofstream file_stream;
    std::string buffer;
};
