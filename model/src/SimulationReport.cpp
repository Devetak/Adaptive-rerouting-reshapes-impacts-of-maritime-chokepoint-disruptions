#include "Simulation.hpp"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <ostream>
#include <sstream>
#include <vector>

namespace {
constexpr int kPreCutoffHistoryEvents = 4;

std::vector<HistoryEvent> collectHistoryEvents(const HistoryLog& history, double cutoff_time) {
    if (cutoff_time <= 0.0) {
        std::vector<HistoryEvent> ordered(history.getEvents().begin(), history.getEvents().end());
        std::reverse(ordered.begin(), ordered.end());
        return ordered;
    }

    std::vector<HistoryEvent> filtered;
    int pre_cutoff_events = 0;
    for (const auto& event : history.getEvents()) {
        if (event.timestamp >= cutoff_time) {
            filtered.push_back(event);
        } else {
            if (event.id >= 0) {
                ++pre_cutoff_events;
                if (pre_cutoff_events > kPreCutoffHistoryEvents) {
                    break;
                }
            }
            filtered.push_back(event);
        }
    }
    std::reverse(filtered.begin(), filtered.end());
    return filtered;
}
}

ShipHistoryReport Simulation::collectShipHistoryReport(double cutoff_time) const {
    ShipHistoryReport report;
    report.cutoff_time = cutoff_time;
    report.ships.reserve(ships_.size());
    for (const auto& ship : ships_) {
        if (!ship) {
            continue;
        }

        ShipHistoryRecord record;
        record.ship_id = ship->getID();
        record.ship_type = ship->getType();
        record.final_location = network_.idToName(ship->getCurrentNodeInternal());
        record.next_destination = network_.idToName(ship->getDestinationInternal());
        record.history = collectHistoryEvents(ship->getHistory(), cutoff_time);
        report.ships.push_back(std::move(record));
    }
    return report;
}

void Simulation::writeShipHistoryReport(std::ostream& os, double cutoff_time) const {
    os << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto& ship : ships_) {
        if (!ship) {
            continue;
        }

        os << "Ship " << ship->getID() << " - " << shipTypeToString(ship->getType()) << '\n';
        os << "TIMESTAMP EVENT_ID EVENT_NAME\n";
        for (const auto& event : collectHistoryEvents(ship->getHistory(), cutoff_time)) {
            os << event.timestamp << ' ' << event.id << ' ' << event.name << '\n';
        }
        os << '\n';
    }
}

PortArrivalsReport Simulation::collectPortArrivalsReport(double cutoff_time) const {
    auto report = port_arrivals_.collectReport(network_, cutoff_time);
    if (params_.port_arrival_count_mode == PortArrivalCountMode::ServiceStart) {
        auto starts = port_arrivals_;
        for (const auto& ship : ships_) {
            auto pending = ship->getPendingPortCallInternal();
            if (!pending.has_value() || pending->arrival_recorded ||
                pending->service_start_timestamp > current_time_) {
                continue;
            }
            starts.record(pending->port, ship->getType(), pending->service_start_timestamp);
        }
        auto starts_report = starts.collectReport(network_, cutoff_time);
        for (auto& port : starts_report.ports) port.count_mode = "service_start";
        return starts_report;
    }
    if (params_.port_arrival_count_mode != PortArrivalCountMode::All) return report;
    for (auto& port : report.ports) port.count_mode = "service_end";
    auto physical = physical_arrivals_;
    auto starts = service_starts_;
    for (const auto& ship : ships_) {
        auto pending = ship->getPendingPortCallInternal();
        if (!pending.has_value() || pending->timings_recorded) continue;
        if (pending->port_reach_timestamp <= current_time_) {
            physical.record(pending->port, ship->getType(), pending->port_reach_timestamp);
        }
        if (pending->service_start_timestamp <= current_time_) {
            starts.record(pending->port, ship->getType(), pending->service_start_timestamp);
        }
    }
    for (auto& port : physical.collectReport(network_, cutoff_time).ports) {
        port.count_mode = "physical_arrival";
        report.ports.push_back(std::move(port));
    }
    for (auto& port : starts.collectReport(network_, cutoff_time).ports) {
        port.count_mode = "service_start";
        report.ports.push_back(std::move(port));
    }
    return report;
}

std::string Simulation::renderShipHistory(double cutoff_time) const {
    return renderShipHistoryReport(collectShipHistoryReport(cutoff_time));
}

std::string Simulation::renderPortArrivals(double cutoff_time) const {
    return renderPortArrivalsReport(collectPortArrivalsReport(cutoff_time));
}

std::string renderShipHistoryReport(const ShipHistoryReport& report) {
    std::ostringstream os;
    os << "\n--- Final Ship Histories ---\n";
    for (const auto& ship : report.ships) {
        os << "Ship " << ship.ship_id << " (" << shipTypeToString(ship.ship_type)
           << ") final location: " << ship.final_location << ", next destination: " << ship.next_destination
           << ", history:\n";
        for (const auto& event : ship.history) {
            os << "Timestamp: " << event.timestamp << ", ID: " << event.id << ", Name: " << event.name << '\n';
        }
        os << "--------------------------\n";
    }
    return os.str();
}

std::string renderPortArrivalsReport(const PortArrivalsReport& report) {
    std::ostringstream os;
    os << "\n--- Port Arrivals ---\n";
    for (const auto& port : report.ports) {
        os << "Port: " << port.port_name << " (ID: " << port.port_id << ")";
        if (!port.count_mode.empty()) os << "  Count mode: " << port.count_mode;
        os << '\n';
        for (const auto& day : port.days) {
            os << "Day " << day.day << "  Total: " << day.total << "  GeneralCargo: " << day.general_cargo
               << "  Container: " << day.container << "  RoRo: " << day.roro << "  DryBulk: " << day.drybulk
               << "  Tanker: " << day.tanker << "  Default: " << day.default_count
               << '\n';
        }
    }
    return os.str();
}
