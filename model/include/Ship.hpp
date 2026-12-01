#pragma once
#include <memory>
#include <random>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include "GraphNetwork.hpp"
#include "HistoryEvent.hpp"
#include "LegendLoader.hpp"
#include "MarkovModel.hpp"
#include "ShipType.hpp"

enum class MovementResult { Moved, Arrived, Error };

struct MovementOutcome {
    MovementResult result = MovementResult::Error;
    double delay = -1.0;
    std::optional<double> port_reach_timestamp = std::nullopt;
    std::optional<double> port_service_start_timestamp = std::nullopt;
};

struct PendingPortCall {
    GraphNetwork::vertex_descriptor port;
    double port_reach_timestamp = 0.0;
    double service_start_timestamp = 0.0;
    bool arrival_recorded = false;
    bool timings_recorded = false;
};

class Ship {
   public:
    Ship(int id, ShipType type, GraphNetwork::vertex_descriptor start, GraphNetwork::vertex_descriptor end,
         GraphNetwork& network, MarkovModel* mm, std::mt19937& rng);

    ShipType getType() const { return type_; }

    std::optional<GraphNetwork::edge_descriptor> current_pass_edge_ = std::nullopt;
    std::optional<GraphNetwork::vertex_descriptor> current_port_queue_ = std::nullopt;
    void setDestinationAndRecalculate(GraphNetwork::vertex_descriptor new_destination_network_id, double timestamp);
    MovementOutcome handleMovement(double current_timestamp);

    int getID() const { return id_; }

    GraphNetwork::vertex_descriptor getDestination() const { return destination_; }

    const HistoryLog& getHistory() const { return history_; }

    void recalculatePath(double timestamp);

    GraphNetwork::vertex_descriptor getCurrentNode() const { return current_node_; }

    void recordEvent(double timestamp, int id, const std::string& name);

    bool isPathEmpty() const { return path_edges_.empty(); }

    std::optional<GraphNetwork::edge_descriptor> getCurrentPassEdge() const { return current_pass_edge_; }

    void resetCurrentEdgePass() { current_pass_edge_ = std::nullopt; }

    GraphNetwork::vertex_descriptor getCurrentNodeInternal() const { return current_node_; }

    void setCurrentNodeInternal(GraphNetwork::vertex_descriptor node) { current_node_ = node; }

    GraphNetwork::vertex_descriptor getDestinationInternal() const { return destination_; }

    void setDestinationInternal(GraphNetwork::vertex_descriptor node) { destination_ = node; }

    const std::vector<GraphNetwork::edge_descriptor>& getPathEdgesInternal() const { return path_edges_; }

    void setPathEdgesInternal(const std::vector<GraphNetwork::edge_descriptor>& path) { path_edges_ = path; }

    size_t getPathIndexInternal() const { return path_index_; }

    void setPathIndexInternal(size_t index) { path_index_ = index; }

    double getLastRecalculationInternal() const { return last_recalculation_; }

    void setLastRecalculationInternal(double time) { last_recalculation_ = time; }

    HistoryLog& getHistoryInternal() { return history_; }

    void setCurrentPassEdgeInternal(std::optional<GraphNetwork::edge_descriptor> edge) { current_pass_edge_ = edge; }

    std::optional<GraphNetwork::vertex_descriptor> getCurrentPortQueueInternal() const { return current_port_queue_; }

    void setCurrentPortQueueInternal(std::optional<GraphNetwork::vertex_descriptor> node) {
        current_port_queue_ = node;
    }

    std::optional<GraphNetwork::edge_descriptor> getCurrentPassEdgeInternal() const { return current_pass_edge_; }

    void requestTrajectoryRecompute() { pending_trajectory_recompute_ = true; }

    bool hasPendingTrajectoryRecomputeForTesting() const { return pending_trajectory_recompute_; }

    bool consumeTrajectoryRecomputeRequest() {
        bool value = pending_trajectory_recompute_;
        pending_trajectory_recompute_ = false;
        return value;
    }

    std::optional<PendingPortCall> getPendingPortCallInternal() const { return pending_port_call_; }

    void setPendingPortCallInternal(std::optional<PendingPortCall> pending) { pending_port_call_ = pending; }

    void clearPendingPortCallInternal() { pending_port_call_ = std::nullopt; }

    friend std::ostream& operator<<(std::ostream& os, const Ship& ship);

    static double calculatePortStepDelay(double travel_time, double queue_wait, double service_mean,
                                         double service_shape, std::mt19937& rng);

    int id_;
    ShipType type_;
    GraphNetwork& network_;
    MarkovModel* mm_;
    std::mt19937& rng_;
    GraphNetwork::vertex_descriptor current_node_;
    GraphNetwork::vertex_descriptor destination_;
    std::vector<GraphNetwork::edge_descriptor> path_edges_;
    size_t path_index_ = 0;
    double last_recalculation_ = 0.0;
    bool pending_trajectory_recompute_ = false;
    std::optional<PendingPortCall> pending_port_call_ = std::nullopt;
    HistoryLog history_;
};
