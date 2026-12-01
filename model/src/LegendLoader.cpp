#include "LegendLoader.hpp"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <sstream>

std::vector<LegendEntry> LegendLoader::loadLegend(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Error opening file: " + filename);
    }
    std::vector<LegendEntry> entries;
    std::string line;
    auto trim_inplace = [](std::string& s) {
        auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
        s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
        s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    };
    int line_number = 0;
    while (std::getline(file, line)) {
        ++line_number;
        std::string trimmed_line = line;
        trim_inplace(trimmed_line);

        if (trimmed_line.empty()) continue;

        auto comma_pos = trimmed_line.find(',');
        if (comma_pos == std::string::npos) {
            std::cerr << "Invalid line format at line " << line_number << ": " << line << "\n";
            continue;
        }
        std::string index_str = trimmed_line.substr(0, comma_pos);
        std::string name_str = trimmed_line.substr(comma_pos + 1);

        trim_inplace(index_str);
        trim_inplace(name_str);
        if (index_str.empty() || name_str.empty()) {
            std::cerr << "Invalid line format at line " << line_number << ": " << line << "\n";
            continue;
        }
        try {
            int index = std::stoi(index_str);
            entries.push_back({index, name_str});
        } catch (const std::invalid_argument&) {
            std::cerr << "Invalid index at line " << line_number << ": " << index_str << "\n";
        }
    }
    if (entries.empty()) {
        throw std::runtime_error("No valid entries found in " + filename);
    }
    return entries;
}
