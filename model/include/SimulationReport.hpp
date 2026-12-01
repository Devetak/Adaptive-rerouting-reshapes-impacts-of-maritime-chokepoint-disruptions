#pragma once

#include <string>
#include <vector>

#include "HistoryEvent.hpp"
#include "ShipType.hpp"

struct ShipHistoryRecord {
    int ship_id = -1;
    ShipType ship_type = ShipType::Default;
    std::string final_location;
    std::string next_destination;
    std::vector<HistoryEvent> history;
};

struct ShipHistoryReport {
    double cutoff_time = 0.0;
    std::vector<ShipHistoryRecord> ships;
};

struct PortArrivalDayRecord {
    int day = 0;
    int general_cargo = 0;
    int container = 0;
    int roro = 0;
    int drybulk = 0;
    int tanker = 0;
    int default_count = 0;
    int total = 0;
};

struct PortArrivalRecord {
    int port_id = -1;
    std::string port_name;
    std::vector<PortArrivalDayRecord> days;
    std::string count_mode;
};

struct PortArrivalsReport {
    double cutoff_time = 0.0;
    std::vector<PortArrivalRecord> ports;
};

struct StuckShipRecord {
    int ship_id = -1;
    ShipType ship_type = ShipType::Default;
    double timestamp = 0.0;
    std::string current_node;
    std::string reason;
    int older_history_id = -1;
    int newer_history_id = -1;
};

std::string renderShipHistoryReport(const ShipHistoryReport& report);
std::string renderPortArrivalsReport(const PortArrivalsReport& report);
