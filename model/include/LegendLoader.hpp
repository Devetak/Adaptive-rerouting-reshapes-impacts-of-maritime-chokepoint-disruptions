#pragma once
#include <string>
#include <vector>

struct LegendEntry {
    int index;
    std::string name;
};

class LegendLoader {
   public:
    static std::vector<LegendEntry> loadLegend(const std::string& filename);
};
