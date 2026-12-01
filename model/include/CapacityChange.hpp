#pragma once
#include <string>
#include "Shock.hpp"

struct CapacityChange {
    std::string edge_name;
    int new_capacity;
    ShockPredictability predictability = ShockPredictability::None;
};
