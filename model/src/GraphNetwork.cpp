#include "GraphNetwork.hpp"
#include <boost/range/iterator_range_core.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <vector>
#include "ShipType.hpp"

namespace {
constexpr double kDegreesToRadians = std::numbers::pi / 180.0;

bool has_effective_value(const std::map<ShipType, double>& values, ShipType type, double& value) {
    auto it = values.find(type);
    if (it == values.end()) return false;
    value = it->second;
    return std::isfinite(value) && value > 0.0;
}

PortQueueData& port_queue(NodeData& node, ShipType type) {
    auto it = node.port_queues.find(type);
    if (it == node.port_queues.end() || it->second.capacity <= 0)
        throw std::runtime_error("Missing or invalid " + shipTypeToString(type) + " queue at port '" + node.name + "'");
    return it->second;
}

const PortQueueData& port_queue(const NodeData& node, ShipType type) {
    auto it = node.port_queues.find(type);
    if (it == node.port_queues.end() || it->second.capacity <= 0)
        throw std::runtime_error("Missing or invalid " + shipTypeToString(type) + " queue at port '" + node.name + "'");
    return it->second;
}

GraphNetwork::vertex_descriptor find_start_node_with_open_edge(const GraphNetwork::Graph& graph,
                                                               const std::function<bool(const EdgeData&)>& traversable);
std::vector<GraphNetwork::vertex_descriptor> collect_component_from_start(
    const GraphNetwork::Graph& graph, GraphNetwork::vertex_descriptor start, std::vector<bool>& visited,
    const std::function<bool(const EdgeData&)>& traversable);
std::vector<GraphNetwork::vertex_descriptor> find_largest_component(
    const GraphNetwork::Graph& graph, const std::function<bool(const EdgeData&)>& traversable);
}

void GraphNetwork::clearShockWindows() {
    invalidateRouteCache();
    closure_windows_by_edge_.clear();
    opt_in_chokepoint_edges_.clear();
}

void GraphNetwork::addShockWindowForEdge(const std::string& edge_name, ShockWindow window) {
    invalidateRouteCache();
    auto& windows = closure_windows_by_edge_[edge_name];
    windows.push_back(window);
    std::sort(windows.begin(), windows.end(),
              [](const ShockWindow& a, const ShockWindow& b) { return a.start < b.start; });
    if (window.predictability != ShockPredictability::None) {
        opt_in_chokepoint_edges_.insert(edge_name);
    }
}

bool GraphNetwork::isShockChokepointEdge(const std::string& edge_name) const {
    return opt_in_chokepoint_edges_.count(edge_name) > 0;
}

void GraphNetwork::addNode(const std::string& name, NodeType type, std::map<ShipType, double> port_service_times,
                           int max_capacity, double mean_idle_time, double latitude_degrees,
                           double longitude_degrees) {
    invalidateRouteCache();
    if (type == NodeType::Port && max_capacity < 1) throw std::invalid_argument("Port capacity must be positive");
    NodeData data;
    data.name = name;
    data.type = type;
    data.port_service_times = std::move(port_service_times);
    data.lat_rad = latitude_degrees * kDegreesToRadians;
    data.lon_rad = longitude_degrees * kDegreesToRadians;
    if (type == NodeType::Port) {
        for (ShipType ship_type : {ShipType::GeneralCargo, ShipType::Container, ShipType::RoRo, ShipType::DryBulk,
                                   ShipType::Tanker}) {
            data.port_queues[ship_type].capacity = max_capacity;
            data.port_idle_times[ship_type] = mean_idle_time;
        }
    }
    auto v = boost::add_vertex(graph_);
    graph_[v] = std::move(data);
    node_lookup_[name] = v;
}

void GraphNetwork::markPortIgnored(vertex_descriptor node) {
    if (node >= boost::num_vertices(graph_)) return;
    auto& port = graph_[node];
    if (port.type != NodeType::Port) return;
    invalidateRouteCache();
    port.ignored = true;
    port.port_service_times.clear();
}

void GraphNetwork::adjustPortServiceTimes(vertex_descriptor node, double delta) {
    if (node >= boost::num_vertices(graph_)) return;
    auto& port = graph_[node];
    for (auto& entry : port.port_service_times) {
        auto& service_time = entry.second;
        service_time += delta;
        if (service_time < 0.0) service_time = 0.0;
    }
}

void GraphNetwork::addEdge(const std::string& from, const std::string& to, double distance_km, EdgeType type,
                           int max_pass, const std::string& edge_name) {
    invalidateRouteCache();
    double sanitized_distance_km = distance_km;
    if (!std::isfinite(sanitized_distance_km) || sanitized_distance_km < 0.0) {
        sanitized_distance_km = 0.0;
        std::cerr << "[CHECK] Clamped invalid distance on edge '" << edge_name << "' (" << from << "->" << to
                  << ") to 0 km" << std::endl;
    }
    constexpr int UNLIMITED_PASS_THRESHOLD = 1000;
    int clamped_max_pass = max_pass;
    if (type == EdgeType::Pass && max_pass >= UNLIMITED_PASS_THRESHOLD) {
        clamped_max_pass = -1;
    }
    auto u = node_lookup_.at(from);
    auto v = node_lookup_.at(to);
    if (u == v) {
        std::cerr << "[CHECK] Self-loop edge detected on node '" << from << "' (edge '" << edge_name << "')."
                  << std::endl;
    }
    EdgeData edge_data{sanitized_distance_km, type, edge_name, clamped_max_pass, {}, {}, {}, 0, 0, {}};
    boost::add_edge(u, v, edge_data, graph_);
}

bool GraphNetwork::loadFromFile(const std::string& filename) {
    invalidateRouteCache();
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening " << filename << "\n";
        return false;
    }
    std::string line;
    bool reading_edges = false;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') {
            if (line.find("# Edges") != std::string::npos) {
                reading_edges = true;
            }
            continue;
        }
        std::istringstream ss(line);
        if (!reading_edges) {
            std::string name, type_str;
            double longitude_degrees, latitude_degrees;
            if (!(ss >> name >> type_str >> longitude_degrees >> latitude_degrees))
                throw std::runtime_error("Invalid node line: " + line);
            NodeData node;
            node.name = name;
            if (type_str == "PORT") node.type = NodeType::Port;
            else if (type_str == "GENERIC") node.type = NodeType::Generic;
            else throw std::runtime_error("Unknown node type on line: " + line);
            node.lon_rad = longitude_degrees * kDegreesToRadians;
            node.lat_rad = latitude_degrees * kDegreesToRadians;
            if (node.type == NodeType::Port) {
                for (ShipType expected : {ShipType::GeneralCargo, ShipType::Container, ShipType::RoRo,
                                          ShipType::DryBulk, ShipType::Tanker}) {
                    std::string label, capacity_text, service_text, idle_text;
                    if (!(ss >> label >> capacity_text >> service_text >> idle_text) ||
                        label != shipTypeToString(expected))
                        throw std::runtime_error("Invalid typed group for port '" + name + "': " + line);
                    size_t parsed = 0;
                    const int capacity = std::stoi(capacity_text, &parsed);
                    if (parsed != capacity_text.size() || capacity <= 0)
                        throw std::runtime_error("Invalid port capacity: " + capacity_text);
                    node.port_queues[expected].capacity = capacity;
                    const auto parse_mean = [&](const std::string& value_text, std::map<ShipType, double>& values,
                                                const char* mean_name) {
                        if (value_text == "-") return;
                        parsed = 0;
                        const double value = std::stod(value_text, &parsed);
                        if (parsed != value_text.size() || !std::isfinite(value) || value <= 0.0)
                            throw std::runtime_error("Invalid " + std::string(mean_name) + " mean for port '" + name + "': " + value_text);
                        values[expected] = value;
                    };
                    parse_mean(service_text, node.port_service_times, "service");
                    parse_mean(idle_text, node.port_idle_times, "idle");
                }
            }
            std::string extra;
            if (ss >> extra) throw std::runtime_error("Unexpected fields on node line: " + line);
            auto v = boost::add_vertex(graph_);
            graph_[v] = std::move(node);
            node_lookup_[name] = v;
        } else {
            std::string from, to, edge_name = "opensea";
            double distance_km;
            int max_pass = 0;
            ss >> from >> to >> distance_km;
            if (ss >> max_pass >> edge_name) {
                EdgeType type = (edge_name == "opensea") ? EdgeType::Normal : EdgeType::Pass;
                int pass_limit = (type == EdgeType::Pass) ? max_pass : 0;
                addEdge(from, to, distance_km, type, pass_limit, edge_name);
            } else {
                addEdge(from, to, distance_km, EdgeType::Normal, 0, edge_name);
            }
        }
    }
    {
        const auto& g = getGraph();
        size_t num_nodes = boost::num_vertices(g);
        size_t num_edges = boost::num_edges(g);

        std::cerr << "[CHECK] Network loaded: nodes=" << num_nodes << ", edges=" << num_edges << std::endl;

        size_t num_ports = 0, num_generics = 0, num_isolated = 0;
        std::vector<std::string> isolated_names;
        isolated_names.reserve(32);
        for (auto v : boost::make_iterator_range(boost::vertices(g))) {
            const auto& n = g[v];
            if (n.type == NodeType::Port) ++num_ports;
            else if (n.type == NodeType::Generic)
                ++num_generics;
            bool has_open_incident = false;
            for (auto [ei, ei_end] = boost::out_edges(v, g); ei != ei_end; ++ei) {
                const auto& e = g[*ei];
                if (e.type == EdgeType::Pass && e.max_passing_at_once == 0) continue;
                has_open_incident = true;
                break;
            }
            if (!has_open_incident) {
                ++num_isolated;
                if (isolated_names.size() < 10) isolated_names.push_back(n.name);
            }
        }
        std::cerr << "[CHECK] Node types: ports=" << num_ports << ", generic=" << num_generics
                  << ", isolated=" << num_isolated << std::endl;
        if (!isolated_names.empty()) {
            std::cerr << "[CHECK] Example isolated nodes: ";
            for (size_t i = 0; i < isolated_names.size(); ++i) {
                if (i) std::cerr << ", ";
                std::cerr << isolated_names[i];
            }
            std::cerr << std::endl;
        }

        size_t num_zero_pass = 0;
        std::vector<std::string> zero_pass_names;
        zero_pass_names.reserve(16);
        for (const auto& ed : boost::make_iterator_range(boost::edges(g))) {
            const auto& e = g[ed];
            if (e.type == EdgeType::Pass && e.max_passing_at_once == 0) {
                ++num_zero_pass;
                if (zero_pass_names.size() < 10) zero_pass_names.push_back(e.name);
            }
        }
        if (num_zero_pass > 0) {
            std::cerr << "[CHECK] Pass edges with zero capacity (closed at load): " << num_zero_pass << std::endl;
            if (!zero_pass_names.empty()) {
                std::cerr << "[CHECK] Example zero-capacity passes: ";
                for (size_t i = 0; i < zero_pass_names.size(); ++i) {
                    if (i) std::cerr << ", ";
                    std::cerr << zero_pass_names[i];
                }
                std::cerr << std::endl;
            }
        }

        bool connected = isFullyConnected();
        if (!connected) {
            auto lcc = getLargestConnectedComponent();
            std::cerr << "[CHECK] Network is NOT fully connected. Largest connected component size=" << lcc.size()
                      << "/" << num_nodes << std::endl;
        } else {
            std::cerr << "[CHECK] Network is fully connected." << std::endl;
        }

        {
            std::unordered_map<std::string, int> suffix_counts;
            for (auto v : boost::make_iterator_range(boost::vertices(g))) {
                const auto& n = g[v];
                auto pos = n.name.rfind('_');
                std::string suffix = (pos != std::string::npos) ? n.name.substr(pos + 1) : n.name;
                suffix_counts[suffix]++;
            }
            size_t dup_suffixes = 0;
            for (const auto& kv : suffix_counts)
                if (kv.second > 1) ++dup_suffixes;
            if (dup_suffixes > 0) {
                std::cerr << "[CHECK] Duplicate node suffixes detected: " << dup_suffixes
                          << ". Fallback name lookup by suffix may be ambiguous." << std::endl;
            }
        }
    }

    return true;
}

void GraphNetwork::setShipTypeSpeed(ShipType type, double speed_knots) {
    const auto index = static_cast<std::size_t>(type);
    if (index >= static_cast<std::size_t>(ShipType::Default) || !std::isfinite(speed_knots) || speed_knots <= 0.0)
        throw std::invalid_argument("Ship-type speed must be finite and positive for a concrete ship type");
    travel_time_days_per_km_[index] = 1.0 / (speed_knots * kKmPerKnotDay);
}

double GraphNetwork::getTravelTime(edge_descriptor edge, ShipType type) const noexcept {
    const auto index = static_cast<std::size_t>(type);
    const double days_per_km = index < travel_time_days_per_km_.size() ? travel_time_days_per_km_[index]
                                                                      : travel_time_days_per_km_.back();
    return std::max(graph_[edge].distance_km * days_per_km, kMinimumTravelTimeDays);
}

bool GraphNetwork::isFullyConnected() const {
    size_t num_nodes = boost::num_vertices(graph_);
    if (num_nodes == 0) return true;
    if (boost::num_edges(graph_) == 0) return num_nodes == 1;

    auto traversable = [](const EdgeData& edge_data) -> bool {
        return edge_data.type == EdgeType::Normal || edge_data.max_passing_at_once != 0;
    };

    vertex_descriptor start_node = find_start_node_with_open_edge(graph_, traversable);

    if (start_node == Graph::null_vertex()) {
        return num_nodes == 1;
    }

    std::vector<bool> visited(num_nodes, false);
    const std::vector<vertex_descriptor> component =
        collect_component_from_start(graph_, start_node, visited, traversable);
    return component.size() == num_nodes;
}

int GraphNetwork::getCurrentCapacity(const std::string& edge_name) const {
    for (const auto& edge : boost::make_iterator_range(boost::edges(graph_))) {
        const auto& edge_data = graph_[edge];
        if (edge_data.name == edge_name) {
            return edge_data.max_passing_at_once;
        }
    }
    std::cerr << "Edge not found: " << edge_name << "\n";
    return 0;
}

void GraphNetwork::changeEdgeCapacity(const std::string& edge_name, int new_capacity) {
    for (const auto& edge : boost::make_iterator_range(boost::edges(graph_))) {
        auto& edge_data = graph_[edge];
        if (edge_data.name == edge_name) {
            invalidateRouteCache();
            edge_data.max_passing_at_once = new_capacity;
            return;
        }
    }
    std::cerr << "Warning: Edge '" << edge_name << "' not found.\n";
}

namespace {

constexpr double kImpassableWait = std::numeric_limits<double>::infinity();

inline bool is_closure_known_at_query(const ShockWindow& window, double query_time) {
    switch (window.predictability) {
        case ShockPredictability::Both:
        case ShockPredictability::PredictableBeginning:
            return true;
        case ShockPredictability::PredictableEnd:
            return query_time >= window.start;
        case ShockPredictability::None:
        default:
            return false;
    }
}

inline bool is_end_known_at_query(const ShockWindow& window, double query_time) {
    switch (window.predictability) {
        case ShockPredictability::Both:
            return true;
        case ShockPredictability::PredictableEnd:
            return query_time >= window.start;
        case ShockPredictability::PredictableBeginning:
        case ShockPredictability::None:
        default:
            return false;
    }
}

inline const ShockWindow* find_window_for_arrival(
    const std::unordered_map<std::string, std::vector<ShockWindow>>& windows_by_edge, const std::string& edge_name,
    double query_time, double arrival_time) {
    auto it = windows_by_edge.find(edge_name);
    if (it == windows_by_edge.end()) {
        return nullptr;
    }
    const auto& windows = it->second;
    if (windows.empty()) {
        return nullptr;
    }
    auto upper = std::upper_bound(windows.begin(), windows.end(), arrival_time,
                                  [](double value, const ShockWindow& window) { return value < window.start; });
    // A warning-only closure has no known end until the passage reopens.
    for (auto window = windows.begin(); window != upper; ++window) {
        if (window->predictability == ShockPredictability::PredictableBeginning && query_time < window->end) {
            return &*window;
        }
    }
    if (upper != windows.begin()) {
        const ShockWindow& candidate = *(upper - 1);
        if (candidate.predictability != ShockPredictability::PredictableBeginning && arrival_time <= candidate.end) {
            return &candidate;
        }
    }
    return nullptr;
}

template <typename QueueT>
inline void trim_front_tombstones(QueueT& queue, size_t& tombstones, std::unordered_map<int, int>& removed_counts) {
    while (tombstones > 0 && !queue.empty()) {
        const auto& front = queue.front();
        auto it = removed_counts.find(front.ship_id);
        if (it != removed_counts.end() && it->second > 0) {
            queue.pop();
            --tombstones;
            if (--(it->second) == 0) {
                removed_counts.erase(it);
            }
        } else {
            break;
        }
    }
}

using QueueElementQueue = std::queue<QueueElement>;

inline const auto& queue_container(const QueueElementQueue& queue) {
    struct Accessor : QueueElementQueue {
        using QueueElementQueue::c;
    };

    return queue.*&Accessor::c;
}

inline double find_nth_active_exit(const QueueElementQueue& queue, size_t idx,
                                   const std::unordered_map<int, int>& removed_counts) {
    std::vector<double> active_exits;
    active_exits.reserve(queue.size());
    std::unordered_map<int, int> skipped_removed_counts;

    for (const auto& entry : queue_container(queue)) {
        auto it = removed_counts.find(entry.ship_id);
        if (it != removed_counts.end() && it->second > 0) {
            int& skipped = skipped_removed_counts[entry.ship_id];
            if (skipped < it->second) {
                ++skipped;
                continue;
            }
        }
        active_exits.push_back(entry.time_of_exit);
    }

    if (idx >= active_exits.size()) {
        return -1.0;
    }
    auto target = active_exits.begin() + static_cast<std::ptrdiff_t>(idx);
    std::nth_element(active_exits.begin(), target, active_exits.end());
    return *target;
}

GraphNetwork::vertex_descriptor find_start_node_with_open_edge(
    const GraphNetwork::Graph& graph, const std::function<bool(const EdgeData&)>& traversable) {
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        for (auto [ei, ei_end] = boost::out_edges(v, graph); ei != ei_end; ++ei) {
            if (traversable(graph[*ei])) {
                return v;
            }
        }
    }
    return GraphNetwork::Graph::null_vertex();
}

std::vector<GraphNetwork::vertex_descriptor> collect_component_from_start(
    const GraphNetwork::Graph& graph, GraphNetwork::vertex_descriptor start, std::vector<bool>& visited,
    const std::function<bool(const EdgeData&)>& traversable) {
    std::vector<GraphNetwork::vertex_descriptor> component;
    std::vector<GraphNetwork::vertex_descriptor> stack;
    stack.push_back(start);
    visited[start] = true;

    while (!stack.empty()) {
        GraphNetwork::vertex_descriptor u = stack.back();
        stack.pop_back();
        component.push_back(u);

        for (auto [ei, ei_end] = boost::out_edges(u, graph); ei != ei_end; ++ei) {
            if (!traversable(graph[*ei])) continue;

            GraphNetwork::vertex_descriptor v = boost::target(*ei, graph);
            if (!visited[v]) {
                visited[v] = true;
                stack.push_back(v);
            }
        }
    }

    return component;
}

std::vector<GraphNetwork::vertex_descriptor> find_largest_component(
    const GraphNetwork::Graph& graph, const std::function<bool(const EdgeData&)>& traversable) {
    const size_t num_nodes = boost::num_vertices(graph);
    if (num_nodes == 0) return {};

    std::vector<bool> visited(num_nodes, false);
    std::vector<GraphNetwork::vertex_descriptor> largest_component;

    for (GraphNetwork::vertex_descriptor start = 0; start < num_nodes; ++start) {
        if (visited[start]) continue;

        std::vector<GraphNetwork::vertex_descriptor> component =
            collect_component_from_start(graph, start, visited, traversable);
        if (component.size() > largest_component.size()) {
            largest_component = std::move(component);
        }
    }

    return largest_component;
}

}

double GraphNetwork::getPassQueuingTime(const EdgeData& edge, double query_time, double arrival_time) const noexcept {
    if (arrival_time < 0.0) {
        arrival_time = query_time;
    }
    const bool is_opt_in_chokepoint = isShockChokepointEdge(edge.name);
    const ShockWindow* window = find_window_for_arrival(closure_windows_by_edge_, edge.name, query_time, arrival_time);

    if (window && is_closure_known_at_query(*window, query_time)) {
        if (is_end_known_at_query(*window, query_time)) {
            double wait = window->end - arrival_time;
            return (wait > 0.0) ? wait : 0.0;
        }
        return kImpassableWait;
    }

    if (edge.max_passing_at_once == 0) {
        const ShockWindow* active_at_query =
            find_window_for_arrival(closure_windows_by_edge_, edge.name, query_time, query_time);
        if (active_at_query && is_closure_known_at_query(*active_at_query, query_time) &&
            is_end_known_at_query(*active_at_query, query_time)) {
            double wait = active_at_query->end - arrival_time;
            return (wait > 0.0) ? wait : 0.0;
        }
        return kImpassableWait;
    }

    if (!use_pass_queues_) {
        return 0.0;
    }

    if (is_opt_in_chokepoint) {
        return 0.0;
    }

    if (edge.max_passing_at_once < 0) return 0.0;

    int slots = edge.max_passing_at_once;
    trim_front_tombstones(edge.queue, edge.q_tombstones, edge.q_removed_counts);
    size_t qsize_active = active_size(edge.queue, edge.q_tombstones);

    if (edge.type == EdgeType::Normal || qsize_active < static_cast<size_t>(slots)) return 0.0;

    size_t idx = qsize_active - static_cast<size_t>(slots);

    double deciding_exit = find_nth_active_exit(edge.queue, idx, edge.q_removed_counts);

    double start_time = std::max(deciding_exit, arrival_time);
    return start_time - arrival_time;
}

double GraphNetwork::getPortQueueWaitTime(vertex_descriptor node, ShipType type, double arrival_timestamp) const {
    if (!use_port_queues_) {
        return 0.0;
    }

    const NodeData& port_data = graph_[node];

    if (port_data.type != NodeType::Port) {
        return 0.0;
    }

    if (port_data.ignored) throw std::runtime_error("getPortQueueWaitTime called for ignored port '" + port_data.name + "'");
    const auto& typed_queue = port_queue(port_data, type);
    trim_front_tombstones(typed_queue.queue, typed_queue.q_tombstones, typed_queue.q_removed_counts);
    const auto& queue = typed_queue.queue;
    size_t qsize_active = active_size(queue, typed_queue.q_tombstones);
    const int N = typed_queue.capacity;

    if (qsize_active < static_cast<size_t>(N)) {
        return 0.0;
    }

    size_t idx = qsize_active - static_cast<size_t>(N);

    double slot_becomes_free_time = find_nth_active_exit(queue, idx, typed_queue.q_removed_counts);

    if (slot_becomes_free_time <= arrival_timestamp) {
        return 0.0;
    }

    return slot_becomes_free_time - arrival_timestamp;
}

std::queue<QueueElement>& GraphNetwork::getEdgeQueueMutable(edge_descriptor edge) {
    return graph_[edge].queue;
}

GraphNetwork::edge_descriptor GraphNetwork::findEdgeByNodeNames(const std::string& name1,
                                                                const std::string& name2) const {
    try {
        vertex_descriptor u = nameToID(name1);
        vertex_descriptor v = nameToID(name2);
        auto edge_pair = boost::edge(u, v, graph_);
        if (edge_pair.second) {
            return edge_pair.first;
        } else {
            for (const auto& edge : boost::make_iterator_range(boost::edges(graph_))) {
                vertex_descriptor s = boost::source(edge, graph_);
                vertex_descriptor t = boost::target(edge, graph_);
                if ((s == u && t == v) || (s == v && t == u)) {
                    return edge;
                }
            }
            throw std::runtime_error("Edge not found between " + name1 + " and " + name2);
        }
    } catch (const std::runtime_error& e) {
        throw std::runtime_error("Cannot find edge between '" + name1 + "' and '" + name2 + "': " + e.what());
    }
}

int GraphNetwork::findNodeByIndexSuffix(const std::string& name) const {
    auto input_pos = name.rfind('_');
    std::string input_suffix = (input_pos != std::string::npos) ? name.substr(input_pos + 1) : name;
    for (const auto& [node_name, id] : node_lookup_) {
        auto node_pos = node_name.rfind('_');
        std::string node_suffix = (node_pos != std::string::npos) ? node_name.substr(node_pos + 1) : node_name;
        if (node_suffix == input_suffix) {
            return id;
        }
    }
    return -1;
}

void GraphNetwork::setPassDailyCapacity(const std::string& edge_name, int limit) {
    if (limit < 0) throw std::invalid_argument("Daily pass capacity must be nonnegative");
    auto& edge = graph_[findEdgeByName(edge_name)];
    if (edge.type != EdgeType::Pass) throw std::invalid_argument("Daily capacity requires a passage edge");
    edge.daily_entry_limit = limit;
    edge.daily_entries.clear();
}

double GraphNetwork::admitDailyPass(edge_descriptor edge, double timestamp) {
    auto& data = graph_[edge];
    if (data.daily_entry_limit == 0) return 0.0;
    const int day = static_cast<int>(std::floor(timestamp));
    int& entries = data.daily_entries[day];
    if (entries >= data.daily_entry_limit) return static_cast<double>(day + 1) - timestamp;
    ++entries;
    return 0.0;
}

void GraphNetwork::enqueuePass(Graph::edge_descriptor edge, double time_of_arrival, int ship_id, ShipType type) {
    EdgeData& edge_data = graph_[edge];
    trim_front_tombstones(edge_data.queue, edge_data.q_tombstones, edge_data.q_removed_counts);
    if (edge_data.max_passing_at_once < 0) {
        edge_data.queue.push({time_of_arrival, time_of_arrival + getTravelTime(edge, type), ship_id});
        return;
    }
    int dup = static_cast<int>(edge_data.q_counts[ship_id]);
    if (dup > 0) {
        std::cerr << "WARNING: enqueuePass: Ship ID " << ship_id << " is already in the queue for edge '"
                  << edge_data.name << "' (" << dup << " times).\n";
    }
    if (active_size(edge_data.queue, edge_data.q_tombstones) > 1000) {
        std::cerr << "WARNING: Pass queue for edge '" << edge_data.name << "' exceeds 1000 ("
                  << active_size(edge_data.queue, edge_data.q_tombstones) << ").\n";
    }
    double delay = getPassQueuingTime(edge_data, time_of_arrival, time_of_arrival);
    double time_of_exit = time_of_arrival + delay + getTravelTime(edge, type);
    edge_data.queue.push({time_of_arrival, time_of_exit, ship_id});
    edge_data.q_counts[ship_id]++;
}

void GraphNetwork::enqueuePort(vertex_descriptor node, ShipType type, double time_of_arrival, double time_of_exit, int ship_id) {
    if (graph_[node].type == NodeType::Port) {
        auto& pdata = graph_[node];
        if (pdata.ignored) throw std::runtime_error("enqueuePort called for ignored port '" + pdata.name + "'");
        auto& typed = port_queue(pdata, type);
        auto& q = typed.queue;
        trim_front_tombstones(q, typed.q_tombstones, typed.q_removed_counts);
        int dup = static_cast<int>(typed.q_counts[ship_id]);
        if (dup > 0) {
            std::cerr << "WARNING: enqueuePort: Ship ID " << ship_id << " is already in the port queue for node '"
                      << pdata.name << "' (" << dup << " times).\n";
        }
        if (active_size(q, typed.q_tombstones) > 1000) {
            std::cerr << "WARNING: Port queue for node '" << pdata.name << "' exceeds 1000 ("
                      << active_size(q, typed.q_tombstones) << ").\n";
        }
        q.push({time_of_arrival, time_of_exit, ship_id});
        typed.q_counts[ship_id]++;
    }
}

void GraphNetwork::dequeuePass(Graph::edge_descriptor edge, int ship_id) {
    auto& qdata = graph_[edge];
    if (qdata.max_passing_at_once < 0) {
        return;
    }
    auto it = qdata.q_counts.find(ship_id);
    bool removed = false;
    if (it != qdata.q_counts.end() && it->second > 0) {
        removed = true;
        qdata.q_tombstones += static_cast<size_t>(it->second);
        qdata.q_removed_counts[ship_id] += it->second;
        qdata.q_counts.erase(it);
        trim_front_tombstones(qdata.queue, qdata.q_tombstones, qdata.q_removed_counts);
    }
    (void)removed;
}

GraphNetwork::edge_descriptor GraphNetwork::findEdgeByName(const std::string& edge_name) const {
    if (edge_name == "opensea") {
        throw std::runtime_error(
            "Finding edge by name 'opensea' is ambiguous and not supported. Use node names/descriptors.");
    }
    for (const auto& edge : boost::make_iterator_range(boost::edges(graph_))) {
        const auto& edge_data = graph_[edge];

        if (edge_data.name == edge_name) {
            return edge;
        }
    }

    throw std::runtime_error("GraphNetwork::findEdgeByName Error: Edge with name '" + edge_name + "' not found.");
}

void GraphNetwork::dequeuePort(vertex_descriptor node, ShipType type, int ship_id) {
    auto& pdata = graph_[node];
    if (pdata.type != NodeType::Port) return;
    auto& typed = port_queue(pdata, type);
    auto it = typed.q_counts.find(ship_id);
    bool removed = false;
    if (it != typed.q_counts.end() && it->second > 0) {
        removed = true;
        typed.q_tombstones += static_cast<size_t>(it->second);
        typed.q_removed_counts[ship_id] += it->second;
        typed.q_counts.erase(it);
        trim_front_tombstones(typed.queue, typed.q_tombstones, typed.q_removed_counts);
    }
    if (!removed && active_size(typed.queue, typed.q_tombstones) > 0) {
        std::cerr << "WARNING: dequeuePort for node '" << pdata.name << "' failed to find ship ID " << ship_id
                  << " in a queue of size " << active_size(typed.queue, typed.q_tombstones) << std::endl;
    }
}

double GraphNetwork::getIdleTimeForShipType(vertex_descriptor node_id, ShipType type) const {
    const auto& idle_map = graph_[node_id].port_idle_times;
    auto it = idle_map.find(type);
    if (it == idle_map.end() || !std::isfinite(it->second) || it->second <= 0.0)
        throw std::runtime_error("Missing or invalid idle time for " + shipTypeToString(type) + " at port '" + graph_[node_id].name + "'");
    return it->second;
}

bool GraphNetwork::isPortServiceValidForShipType(vertex_descriptor node_id, ShipType type) const {
    const auto& node = graph_[node_id];
    if (node.type != NodeType::Port) {
        return true;
    }

    double service_time = 0.0;
    return has_effective_value(node.port_service_times, type, service_time);
}

bool GraphNetwork::isPortIdleValidForShipType(vertex_descriptor node_id, ShipType type) const {
    const auto& node = graph_[node_id];
    if (node.type != NodeType::Port) {
        return true;
    }

    double idle_time = 0.0;
    return has_effective_value(node.port_idle_times, type, idle_time);
}

std::string GraphNetwork::getInvalidPortServiceReason(vertex_descriptor node_id, ShipType type) const {
    const auto& node = graph_[node_id];
    double service_time = 0.0;
    if (!has_effective_value(node.port_service_times, type, service_time)) return "service_time";
    return "";
}

std::string GraphNetwork::getInvalidPortIdleReason(vertex_descriptor node_id, ShipType type) const {
    const auto& node = graph_[node_id];
    double idle_time = 0.0;
    if (!has_effective_value(node.port_idle_times, type, idle_time)) return "idle_time";
    return "";
}

std::vector<GraphNetwork::vertex_descriptor> GraphNetwork::getLargestConnectedComponent() const {
    auto traversable = [](const EdgeData& edge_data) -> bool {
        return edge_data.type == EdgeType::Normal || edge_data.max_passing_at_once != 0;
    };
    return find_largest_component(graph_, traversable);
}
