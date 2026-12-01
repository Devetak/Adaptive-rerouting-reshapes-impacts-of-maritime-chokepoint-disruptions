#pragma once

#include <stdexcept>
#include <string>

enum class PortArrivalCountMode {
    ServiceStart,
    ServiceEnd,
    All,
};

inline const char* to_string(PortArrivalCountMode mode) {
    switch (mode) {
        case PortArrivalCountMode::ServiceStart:
            return "service_start";
        case PortArrivalCountMode::ServiceEnd:
            return "service_end";
        case PortArrivalCountMode::All:
            return "all";
        default:
            return "unknown";
    }
}

inline PortArrivalCountMode parsePortArrivalCountMode(const std::string& raw) {
    if (raw == "service_start") {
        return PortArrivalCountMode::ServiceStart;
    }
    if (raw == "service_end") {
        return PortArrivalCountMode::ServiceEnd;
    }
    if (raw == "all") {
        return PortArrivalCountMode::All;
    }
    throw std::invalid_argument("Invalid port arrival count mode: '" + raw +
                                "'. Expected 'service_start', 'service_end', or 'all'.");
}
