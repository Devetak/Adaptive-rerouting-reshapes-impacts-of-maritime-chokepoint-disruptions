#include "Ship.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <iomanip>
#include "ShipType.hpp"

Ship::Ship(int id, ShipType type, GraphNetwork::vertex_descriptor start, GraphNetwork::vertex_descriptor end,
           GraphNetwork& network, MarkovModel* mm, std::mt19937& rng)
    : id_(id), type_(type), network_(network), mm_(mm), rng_(rng), current_node_(start), destination_(end) {
    if (start != end) {
        recalculatePath(0.0);
    } else {
    }
}

void Ship::recordEvent(double timestamp, int id, const std::string& name) {
    history_.add(timestamp, id, name);
}

void Ship::setDestinationAndRecalculate(GraphNetwork::vertex_descriptor new_destination_network_id, double timestamp) {
    destination_ = new_destination_network_id;
    if (current_pass_edge_.has_value()) {
        network_.dequeuePass(current_pass_edge_.value(), id_);
        current_pass_edge_ = std::nullopt;
    } else if (current_port_queue_.has_value()) {
        network_.dequeuePort(current_port_queue_.value(), type_, id_);
        current_port_queue_ = std::nullopt;
    }
    pending_port_call_ = std::nullopt;
    recalculatePath(timestamp);
}

MovementOutcome Ship::handleMovement(double timestamp) {
    if (consumeTrajectoryRecomputeRequest()) {
        recalculatePath(timestamp);
    }

    if (current_pass_edge_.has_value()) {
        network_.dequeuePass(current_pass_edge_.value(), id_);
        if (path_index_ > 0 && path_index_ <= path_edges_.size()) {
            const auto& completed_edge = network_.graph_[path_edges_[path_index_ - 1]];
            if (completed_edge.type == EdgeType::Pass) {
                recordEvent(timestamp, -2, completed_edge.name + "_depart");
            }
        }
        current_pass_edge_ = std::nullopt;
    } else if (current_port_queue_.has_value()) {
        network_.dequeuePort(current_port_queue_.value(), type_, id_);
        current_port_queue_ = std::nullopt;
    }

    if (path_index_ >= path_edges_.size()) {
        if (current_node_ == destination_) {
            return {MovementResult::Arrived, 0.0};
        } else {
            std::cerr << "Ship " << id_ << ": Path ended at node " << current_node_ << " ("
                      << network_.idToName(current_node_) << ") but destination is " << destination_ << " ("
                      << network_.idToName(destination_) << "). Recalculating." << std::endl;

            if (current_pass_edge_.has_value()) {
                network_.dequeuePass(current_pass_edge_.value(), id_);
                current_pass_edge_ = std::nullopt;
            } else if (current_port_queue_.has_value()) {
                network_.dequeuePort(current_port_queue_.value(), type_, id_);
                current_port_queue_ = std::nullopt;
            }
            pending_port_call_ = std::nullopt;

            recalculatePath(timestamp);
            if (path_edges_.empty()) {
                std::cerr << "Ship " << id_ << ": Recalculation failed. Ship is now inactive at "
                          << network_.idToName(current_node_) << "." << std::endl;
                return {MovementResult::Error, std::numeric_limits<double>::infinity()};
            }
        }
    }

    auto edge_desc = path_edges_[path_index_];
    GraphNetwork::vertex_descriptor edge_source = boost::source(edge_desc, network_.graph_);
    GraphNetwork::vertex_descriptor edge_target = boost::target(edge_desc, network_.graph_);
    GraphNetwork::vertex_descriptor target_node = (edge_source == current_node_) ? edge_target : edge_source;


    if ((path_index_ > 0) && ((timestamp)-last_recalculation_ > 20.0) && (path_edges_.size() >= 3) &&
        (path_index_ < path_edges_.size() - 2)) {

        if (current_pass_edge_.has_value()) {
            network_.dequeuePass(current_pass_edge_.value(), id_);
            current_pass_edge_ = std::nullopt;
        } else if (current_port_queue_.has_value()) {
            network_.dequeuePort(current_port_queue_.value(), type_, id_);
            current_port_queue_ = std::nullopt;
        }
        pending_port_call_ = std::nullopt;

        const auto old_path_edges = path_edges_;
        const size_t old_path_index = path_index_;
        const double old_last_recalc = last_recalculation_;

        recalculatePath(timestamp);
        if (path_edges_.empty() || path_index_ >= path_edges_.size()) {
            path_edges_ = old_path_edges;
            path_index_ = old_path_index;
            last_recalculation_ = old_last_recalc;
        }
        edge_desc = path_edges_[path_index_];
        edge_source = boost::source(edge_desc, network_.graph_);
        edge_target = boost::target(edge_desc, network_.graph_);
        target_node = (edge_source == current_node_) ? edge_target : edge_source;
    }
    if (network_.graph_[edge_desc].type == EdgeType::Pass &&
        network_.isShockChokepointEdge(network_.graph_[edge_desc].name) &&
        network_.graph_[edge_desc].max_passing_at_once >= 0) {
        recalculatePath(timestamp);
        if (path_edges_.empty() || path_index_ >= path_edges_.size()) {
            return {MovementResult::Error, std::numeric_limits<double>::infinity()};
        }
        edge_desc = path_edges_[path_index_];
        edge_source = boost::source(edge_desc, network_.graph_);
        edge_target = boost::target(edge_desc, network_.graph_);
        target_node = (edge_source == current_node_) ? edge_target : edge_source;
    }
    const auto& edge_const = network_.graph_[edge_desc];

    double step_delay = 0.0;
    const auto& target_node_data = network_.graph_[target_node];
    const double travel_time = network_.getTravelTime(edge_desc, type_);
    double arrival_at_target = timestamp + travel_time;

    if (edge_const.type == EdgeType::Pass) {
        double pass_queue_wait = network_.getPassQueuingTime(edge_const, timestamp, timestamp);

        if (!std::isfinite(pass_queue_wait)) {
            std::cerr << "Warning: Ship " << id_ << " attempted closed pass '" << edge_const.name << "' at time "
                      << timestamp << ". This should not happen; recovering by recalculating path." << std::endl;
            recalculatePath(timestamp);
            if (path_edges_.empty() || path_index_ >= path_edges_.size()) {
                return {MovementResult::Error, std::numeric_limits<double>::infinity()};
            }
            auto retry_edge = path_edges_[path_index_];
            const auto& retry_edge_data = network_.graph_[retry_edge];
            if (retry_edge_data.type == EdgeType::Pass) {
                if (retry_edge_data.max_passing_at_once == 0) {
                    return {MovementResult::Error, std::numeric_limits<double>::infinity()};
                }
            }
            return handleMovement(timestamp);
        }

        if (edge_const.daily_entry_limit > 0) {
            if (pass_queue_wait > 0.0) return {MovementResult::Moved, pass_queue_wait};
            double daily_wait = network_.admitDailyPass(edge_desc, timestamp);
            if (daily_wait > 0.0) return {MovementResult::Moved, daily_wait};
        }
        network_.enqueuePass(edge_desc, timestamp, id_, type_);
        current_pass_edge_ = edge_desc;
        step_delay = pass_queue_wait + travel_time;
        recordEvent(timestamp, -1, edge_const.name + "_arrive_" + std::to_string(pass_queue_wait));
    }
    else if (target_node_data.type == NodeType::Port) {
        if (target_node_data.ignored) {
            std::cerr << "[FATAL] Ship " << id_ << " attempted to arrive at ignored port '" << target_node_data.name
                      << "' (id " << target_node
                      << "). This port has no legend mapping and should not be used by any ship!" << std::endl;
            throw std::runtime_error("Ship " + std::to_string(id_) + " arrived at ignored port '" +
                                     target_node_data.name + "' (id " + std::to_string(target_node) +
                                     ") with no legend mapping.");
        }
        if (!network_.isPortServiceValidForShipType(target_node, type_)) {
            const std::string reason = network_.getInvalidPortServiceReason(target_node, type_);
            std::cerr << "[FATAL] Ship " << id_ << " (" << shipTypeToString(type_)
                      << ") attempted to arrive at forbidden port '" << target_node_data.name << "' with invalid "
                      << reason << " data." << std::endl;
            throw std::runtime_error("Ship " + std::to_string(id_) + " (" + shipTypeToString(type_) +
                                     ") attempted to arrive at forbidden port '" + target_node_data.name +
                                     "' with invalid " + reason + " data.");
        }
        double port_queue_wait = network_.getPortQueueWaitTime(target_node, type_, arrival_at_target);
        const double service_mean = target_node_data.port_service_times.at(type_);
        double service_shape = network_.getDefaultServiceShape();
        double port_service_delay =
            Ship::calculatePortStepDelay(travel_time, port_queue_wait, service_mean, service_shape, rng_);
        std::ostringstream wait_str;
        wait_str << std::fixed << std::setprecision(3) << port_service_delay;
        const auto& port_queue = network_.graph_[target_node].port_queues.at(type_);
        size_t queue_size_before = active_size(port_queue.queue, port_queue.q_tombstones);
        network_.enqueuePort(target_node, type_, arrival_at_target, timestamp + port_service_delay, id_);
        current_port_queue_ = target_node;
        pending_port_call_ =
            PendingPortCall{target_node, arrival_at_target, arrival_at_target + port_queue_wait, false};
        recordEvent(arrival_at_target, -1,
                    target_node_data.name + "_arrive_" + std::to_string(queue_size_before) + "_wait_" + wait_str.str());
        current_node_ = target_node;
        path_index_++;
        return {MovementResult::Moved, port_service_delay, arrival_at_target, arrival_at_target + port_queue_wait};

    }
    else {
        step_delay = travel_time;
    }
    current_node_ = target_node;
    path_index_++;

    return {MovementResult::Moved, step_delay};
}

void Ship::recalculatePath(double timestamp) {
    path_edges_ = network_.astar(current_node_, destination_, timestamp, type_);
    path_index_ = 0;
    last_recalculation_ = timestamp;

    if (path_edges_.empty()) {
        std::cout << "Warning: Ship " << id_ << " could not find path from " << network_.idToName(current_node_)
                  << " to " << network_.idToName(destination_) << " at time " << timestamp << ". Ship will be inactive."
                  << std::endl;
    }
}

std::ostream& operator<<(std::ostream& os, const Ship& ship) {
    const auto& graph = ship.network_.getGraph();
    os << "Ship ID: " << ship.id_ << "\n";
    os << "Current Node: " << ship.current_node_ << " (" << graph[ship.current_node_].name << ")\n";
    os << "Destination: " << ship.destination_ << " (" << graph[ship.destination_].name << ")\n";
    os << "Path Index: " << ship.path_index_ << "/" << ship.path_edges_.size() << "\n";
    os << "Path Edges:\n";

    return os;
}

double Ship::calculatePortStepDelay(double travel_time, double queue_wait, double service_mean, double service_shape,
                                    std::mt19937& rng) {
    double service_time = 0.0;
    if (service_mean > 0.0) {
        if (service_shape <= 0.0) {
            service_shape = 1.0;
        }
        double theta = service_mean / service_shape;
        std::gamma_distribution<double> gamma_dist(service_shape, theta);
        service_time = gamma_dist(rng);
    }
    return travel_time + queue_wait + service_time;
}
