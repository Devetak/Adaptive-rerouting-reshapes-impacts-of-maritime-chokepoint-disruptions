#pragma once
#include <functional>
#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "Event.hpp"
#include "EventQueue.hpp"
#include "GraphNetwork.hpp"
#include "LegendLoader.hpp"
#include "MarkovModel.hpp"
#include "PortArrivalCountMode.hpp"
#include "PortArrivalLedger.hpp"
#include "Ship.hpp"
#include "Shock.hpp"
#include "SimulationReport.hpp"
#include "WarmStart.hpp"

class WarmStartSerializer;

struct EdgeClosure {
    std::string edge_name;
    double time_of_disruption;
    double length_of_disruption;
    int new_capacity;
    ShockPredictability predictability = ShockPredictability::None;
};

struct ShipTypeConfig {
    std::string name;
    ShipType type;
    std::string markov_file_path;
    int count;
    double speed_knots = 0.0;
};

struct SimulationParams {
    std::string network_file;
    std::string legend_file;
    std::vector<ShipTypeConfig> ship_types_config;
    bool verbose = false;
    bool debug_logging = false;
    bool profile_markov_loading = false;
    bool markov_cache_logging = false;
    bool markov_binary_cache = true;
    std::string markov_cache_dir;
    std::vector<EdgeClosure> closures;
    std::vector<PortDisruption> disruptions;
    double service_time_shape_k = 1.0;
    double idle_time_shape_k = 1.0;
    bool use_port_queues = false;
    bool use_pass_queues = false;
    int suez_daily_capacity = 0;
    bool resample_unreachable_destination = false;
    bool port_mode = false;
    PortArrivalCountMode port_arrival_count_mode = PortArrivalCountMode::ServiceStart;
    bool show_progress = true;
    double final_ship_history_cutoff_time = 0.0;
};

class Simulation {
    friend class WarmStartSerializer;

   public:
    using ProgressCallback = std::function<void(int percent, double sim_time)>;
    using InitializationProgressCallback = std::function<void(int percent, const std::string& message)>;
    Simulation(const SimulationParams& params, std::mt19937& rng);
    int getNetworkIdFromLegendId(int legend_id) const;
    int getLegendIdFromNetworkId(int network_id) const;
    void initialize(const InitializationProgressCallback& progress_callback = nullptr);
    void initializeBase(const InitializationProgressCallback& progress_callback = nullptr);
    void initializeShipsRandom(const InitializationProgressCallback& progress_callback = nullptr);
    void initializeFromWarmStart(std::istream &input, const InitializationProgressCallback &progress_callback = nullptr,
                                 std::optional<unsigned int> reseed = std::nullopt);
    void writeWarmStart(std::ostream& output) const;
    int run(double endtime, const ProgressCallback& progress_callback = nullptr);

    void setQueueFlags(bool use_port_queues, bool use_pass_queues) {
        network_.setUsePortQueues(use_port_queues);
        network_.setUsePassQueues(use_pass_queues);
    }

    double getCurrentTime() const { return current_time_; }

    const GraphNetwork& getNetwork() const { return network_; }

    const std::vector<std::string>& getLegendNamesForTesting() const { return legend_names_by_index_; }

    const std::unordered_map<int, Ship*>& getShipIdMapForTesting() const { return ship_id_map_; }

    const PortArrivalLedger::Storage& getPortArrivalsForTesting() const { return port_arrivals_.data(); }

    ShipHistoryReport collectShipHistoryReport(double cutoff_time = 0.0) const;
    void writeShipHistoryReport(std::ostream& os, double cutoff_time = 0.0) const;
    PortArrivalsReport collectPortArrivalsReport(double cutoff_time = 0.0) const;
    std::string renderShipHistory(double cutoff_time = 0.0) const;
    std::string renderPortArrivals(double cutoff_time = 0.0) const;

    const std::vector<StuckShipRecord>& getStuckShips() const { return stuck_ships_; }

    std::optional<std::pair<int, int>> sampleDestinationForTesting(ShipType type, const HistoryLog& history,
                                                                   int forbidden_network_id);
    MarkovModel& getMarkovModelForTesting(ShipType type);

    void scheduleClosuresFromTime(double start_time);
    void scheduleDisruptionsFromTime(double start_time);


    void closeNode(int legend_id, double timestamp);
    void reopenNode(int legend_id, double timestamp);
    void setNodeResampleProbability(int legend_id, double probability, double timestamp);

    std::vector<Event> getQueuedEventsForTesting() const {
        return event_queue_ ? event_queue_->getAllEvents() : std::vector<Event>{};
    }

    void handleShipIdleCompleteForTesting(Ship* ship, double timestamp) { handleShipIdleComplete(ship, timestamp); }

    void handleSelectedDestinationForTesting(Ship* ship, double timestamp, GraphNetwork::vertex_descriptor current_node,
                                             GraphNetwork::vertex_descriptor destination) {
        auto mm_it = markov_models_.find(ship->getType());
        MarkovModel* model = (mm_it != markov_models_.end()) ? mm_it->second.get() : nullptr;
        handleSelectedDestination(ship, timestamp, current_node, destination, model, "during test");
    }

   private:
    SimulationParams params_;
    std::unique_ptr<EventQueue> event_queue_;
    std::map<ShipType, std::unique_ptr<MarkovModel>> markov_models_;
    std::mt19937 rng_;
    GraphNetwork network_;
    double current_time_;
    std::vector<LegendEntry> legend_;
    std::vector<std::unique_ptr<Ship>> ships_;
    std::unordered_map<std::string, int> name_to_legend_;
    std::vector<int> legend_to_network_id_map_;
    std::vector<int> network_to_legend_id_map_;
    std::vector<std::string> legend_names_by_index_;
    PortArrivalLedger port_arrivals_;
    PortArrivalLedger physical_arrivals_;
    PortArrivalLedger service_starts_;
    std::vector<StuckShipRecord> stuck_ships_;
    void buildLegendMappings();
    void dispatchEvent(const Event& e);
    void requestTrajectoryRecomputeForAllShips(double timestamp);
    void recalculateAvailableShipTrajectories(double timestamp);
    void rescheduleShipsOnBlockedEdge(const std::string& edge_name, double timestamp);
    void removeExistingShipEvents(Ship* ship);
    void clearShipQueueState(Ship* ship);
    void scheduleShipMovementRetry(Ship* ship, double timestamp);
    Ship* extractShipEventPayload(const Event& e, const char* event_name);
    void handleMovementOutcomeForEvent(Ship* ship, double timestamp, bool from_reschedule);
    void scheduleShipTowardDestination(Ship* ship, GraphNetwork::vertex_descriptor destination, double timestamp,
                                       const std::string& context);
    bool handleCurrentPortDestination(Ship* ship, double timestamp, GraphNetwork::vertex_descriptor current_node,
                                      MarkovModel* model, const std::string& context);
    void handleSelectedDestination(Ship* ship, double timestamp, GraphNetwork::vertex_descriptor current_node,
                                   GraphNetwork::vertex_descriptor destination, MarkovModel* model,
                                   const std::string& context);
    void resetShipDestinations(int network_port_id, double timestamp);
    void handleShipServiceStart(Ship* ship, double timestamp);
    void handleShipServiceComplete(Ship* ship, double timestamp);
    void build_ship_id_map();
    void handleShipIdleComplete(Ship* ship, double timestamp);
    std::unordered_map<int, Ship*> ship_id_map_;
    double sampleGamma(std::mt19937& rng, double mean, double shape) const;
    void scheduleIdleEvent(double timestamp, Ship* ship, GraphNetwork::vertex_descriptor node, ShipType type);
    const std::string& legend_index_to_name(int index) const;
    void recordStuckShip(Ship* ship, double timestamp, const std::string& reason);
    std::optional<std::pair<int, int>> sampleMappedDestination(ShipType type, MarkovModel* model,
                                                               const HistoryLog& history, int forbidden_network_id);
    bool tryResampleReachableDestination(Ship* ship, double timestamp);
    bool isReachableDestination(GraphNetwork::vertex_descriptor start, GraphNetwork::vertex_descriptor destination,
                                ShipType type, double timestamp) const;
    void recordShipPortArrival(Ship* ship, double timestamp);
};
