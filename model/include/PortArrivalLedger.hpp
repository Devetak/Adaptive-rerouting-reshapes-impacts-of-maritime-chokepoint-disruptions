#pragma once

#include <array>
#include <optional>
#include <unordered_map>
#include <vector>

#include "SimulationReport.hpp"
#include "ShipType.hpp"

class GraphNetwork;

class PortArrivalLedger {
   public:
    using CountsByDay = std::vector<std::array<int, 7>>;
    using Storage = std::unordered_map<int, CountsByDay>;

    void clear();
    void record(int port_network_id, ShipType type, double timestamp);

    const Storage& data() const { return arrivals_; }

    PortArrivalsReport collectReport(const GraphNetwork& network, double cutoff_time = 0.0) const;
   private:
    Storage arrivals_;
};
