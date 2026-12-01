#include "PortArrivalLedger.hpp"

#include <algorithm>
#include <string>

#include "GraphNetwork.hpp"

namespace {
size_t shipTypeToArrivalIndex(ShipType type) {
    switch (type) {
        case ShipType::GeneralCargo:
            return 0;
        case ShipType::Container:
            return 1;
        case ShipType::RoRo:
            return 2;
        case ShipType::DryBulk:
            return 3;
        case ShipType::Tanker:
            return 4;
        default:
            return 5;
    }
}
}

void PortArrivalLedger::clear() {
    arrivals_.clear();
}

void PortArrivalLedger::record(int port_network_id, ShipType type, double timestamp) {
    if (timestamp < 0.0) return;
    int day_index = static_cast<int>(timestamp);
    auto& by_day = arrivals_[port_network_id];
    if (static_cast<size_t>(day_index) >= by_day.size()) {
        by_day.resize(static_cast<size_t>(day_index) + 1, {0, 0, 0, 0, 0, 0, 0});
    }
    const size_t type_index = shipTypeToArrivalIndex(type);
    by_day[static_cast<size_t>(day_index)][type_index] += 1;
    by_day[static_cast<size_t>(day_index)][6] += 1;
}

PortArrivalsReport PortArrivalLedger::collectReport(const GraphNetwork& network, double cutoff_time) const {
    PortArrivalsReport report;
    report.cutoff_time = cutoff_time;

    std::vector<int> port_ids;
    port_ids.reserve(arrivals_.size());
    for (const auto& [port_id, _] : arrivals_) {
        port_ids.push_back(port_id);
    }

    std::sort(port_ids.begin(), port_ids.end(), [&network](int lhs, int rhs) {
        const std::string& lhs_name = network.idToName(lhs);
        const std::string& rhs_name = network.idToName(rhs);
        if (lhs_name == rhs_name) {
            return lhs < rhs;
        }
        return lhs_name < rhs_name;
    });

    report.ports.reserve(port_ids.size());
    for (int port_id : port_ids) {
        const auto it = arrivals_.find(port_id);
        if (it == arrivals_.end()) {
            continue;
        }

        PortArrivalRecord record;
        record.port_id = port_id;
        record.port_name = network.idToName(port_id);
        const auto& by_day = it->second;
        for (size_t day = 0; day < by_day.size(); ++day) {
            if (cutoff_time > 0.0 && static_cast<double>(day) < cutoff_time) {
                continue;
            }
            const auto& counts = by_day[day];
            if (counts[6] == 0) {
                continue;
            }

            PortArrivalDayRecord day_record;
            day_record.day = static_cast<int>(day);
            day_record.general_cargo = counts[0];
            day_record.container = counts[1];
            day_record.roro = counts[2];
            day_record.drybulk = counts[3];
            day_record.tanker = counts[4];
            day_record.default_count = counts[5];
            day_record.total = counts[6];
            record.days.push_back(day_record);
        }
        report.ports.push_back(std::move(record));
    }

    return report;
}
