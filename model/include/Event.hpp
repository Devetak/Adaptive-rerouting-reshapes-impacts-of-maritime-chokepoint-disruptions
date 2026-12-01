#pragma once
#include <memory>
#include <variant>
#include "CapacityChange.hpp"
#include "PortSamplingChange.hpp"
#include "Ship.hpp"
#include <string>

enum class EventType {
    SHIP_MOVING = 1,
    CHANGE_MAX_CAPACITY = 2,
    PORT_SAMPLING = 3,
    NONE = 4,
    SHIP_IDLE_COMPLETE = 5,
    PORT_CLOSURE = 6,
    SHIP_RESCHEDULE = 7,
    SHIP_PORT_SERVICE_START = 8
};

inline const char* to_string(EventType type) {
    switch (type) {
        case EventType::SHIP_MOVING:
            return "SHIP_MOVING";
        case EventType::CHANGE_MAX_CAPACITY:
            return "CHANGE_MAX_CAPACITY";
        case EventType::PORT_SAMPLING:
            return "PORT_SAMPLING";
        case EventType::SHIP_IDLE_COMPLETE:
            return "SHIP_IDLE_COMPLETE";
        case EventType::NONE:
            return "NONE";
        case EventType::PORT_CLOSURE:
            return "PORT_CLOSURE";
        case EventType::SHIP_RESCHEDULE:
            return "SHIP_RESCHEDULE";
        case EventType::SHIP_PORT_SERVICE_START:
            return "SHIP_PORT_SERVICE_START";
        default:
            return "UNKNOWN";
    }
}

struct PortDisruption {
    std::string port_name;
    double time_of_disruption;
    double length_of_disruption;
    double sampling_probability;
    int delta_port_service_change;
};

using EventPayload = std::variant<Ship*, std::shared_ptr<CapacityChange>, std::shared_ptr<PortSamplingChange>,
                                  std::shared_ptr<PortDisruption>>;

struct Event {
    double timestamp;
    EventPayload data;
    EventType type;

    Event(double ts, EventPayload d, EventType t) : timestamp(ts), data(std::move(d)), type(t) {}

    bool operator<(const Event& other) const {
        return timestamp > other.timestamp;
    }
};
