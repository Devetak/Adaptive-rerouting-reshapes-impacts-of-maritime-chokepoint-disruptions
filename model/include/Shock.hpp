#pragma once
#include <stdexcept>
#include <string>

enum class ShockPredictability {
    None,
    PredictableBeginning,
    PredictableEnd,
    Both,
};

struct ShockWindow {
    double start;
    double end;
    ShockPredictability predictability;
};

inline const char* to_string(ShockPredictability predictability) {
    switch (predictability) {
        case ShockPredictability::None:
            return "none";
        case ShockPredictability::PredictableBeginning:
            return "predictable-beginning";
        case ShockPredictability::PredictableEnd:
            return "predictable-end";
        case ShockPredictability::Both:
            return "both";
        default:
            return "unknown";
    }
}

inline ShockPredictability parseShockPredictability(const std::string& value) {
    if (value == "none") {
        return ShockPredictability::None;
    }
    if (value == "predictable-beginning" || value == "predictable-start") {
        return ShockPredictability::PredictableBeginning;
    }
    if (value == "predictable-end") {
        return ShockPredictability::PredictableEnd;
    }
    if (value == "both") {
        return ShockPredictability::Both;
    }
    throw std::runtime_error("Unknown shock predictability: '" + value + "'");
}
