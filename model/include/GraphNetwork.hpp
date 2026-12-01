#pragma once
#include <array>
#include <boost/graph/adjacency_list.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ShipType.hpp"
#include "Shock.hpp"

template <typename Q>
static size_t active_size(const Q &q, size_t tombstones) {
    size_t size = q.size();
    return (size > tombstones) ? (size - tombstones) : 0;
}

enum class EdgeType { Normal, Pass };
enum class NodeType { Test, Port, Generic };

struct QueueElement {
    double time_of_arrival;
    double time_of_exit;
    int ship_id;
};

struct PortQueueData {
    int capacity = 0;
    mutable std::queue<QueueElement> queue;
    mutable std::unordered_map<int, int> q_counts;
    mutable std::unordered_map<int, int> q_removed_counts;
    mutable size_t q_tombstones = 0;
};

struct EdgeData {
    double distance_km;
    EdgeType type;
    std::string name;
    int max_passing_at_once = 0;
    mutable std::queue<QueueElement> queue;
    mutable std::unordered_map<int, int> q_counts;
    mutable std::unordered_map<int, int> q_removed_counts;
    mutable size_t q_tombstones = 0;
    int daily_entry_limit = 0;
    std::map<int, int> daily_entries;
};

struct NodeData {
    std::string name;
    NodeType type;
    std::map<ShipType, double> port_service_times;
    std::map<ShipType, double> port_idle_times;
    std::map<ShipType, PortQueueData> port_queues;
    bool ignored = false;
    double lat_rad = 0.0;
    double lon_rad = 0.0;
};

class GraphNetwork {
    friend class WarmStartSerializer;
    friend class Ship;

   public:
    using Graph = boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS, NodeData, EdgeData>;
    using vertex_descriptor = boost::graph_traits<Graph>::vertex_descriptor;
    using edge_descriptor = boost::graph_traits<Graph>::edge_descriptor;
    GraphNetwork() = default;
    bool loadFromFile(const std::string& filename);
    bool isFullyConnected() const;
    std::vector<vertex_descriptor> getLargestConnectedComponent() const;
    int getCurrentCapacity(const std::string& edge_name) const;

    double getPassQueuingTime(const EdgeData& edge, double query_time, double arrival_time = -1.0) const noexcept;
    void enqueuePass(edge_descriptor edge, double time_of_arrival, int ship_id,
                     ShipType type = ShipType::Default);
    void dequeuePass(edge_descriptor edge, int ship_id);
    void setPassDailyCapacity(const std::string &edge_name, int limit);
    double admitDailyPass(edge_descriptor edge, double timestamp);

    double getPortQueueWaitTime(vertex_descriptor node, ShipType type, double arrival_timestamp) const;
    void enqueuePort(vertex_descriptor node, ShipType type, double time_of_arrival, double time_of_exit, int ship_id);
    void dequeuePort(vertex_descriptor node, ShipType type, int ship_id);

    std::vector<edge_descriptor> astar(const vertex_descriptor start, const vertex_descriptor end,
                                       double current_timestamp = 0.0,
                                       ShipType type = ShipType::Default) const;

    void setShipTypeSpeed(ShipType type, double speed_knots);
    double getTravelTime(edge_descriptor edge, ShipType type = ShipType::Default) const noexcept;

    const Graph& getGraph() const { return graph_; }

    Graph& getGraphMutable() {
        route_cache_.mutable_graph_exposed = true;
        invalidateRouteCache();
        return graph_;
    }

    double getIdleTimeForShipType(vertex_descriptor node_id, ShipType type) const;
    bool isPortServiceValidForShipType(vertex_descriptor node_id, ShipType type) const;
    bool isPortIdleValidForShipType(vertex_descriptor node_id, ShipType type) const;
    std::string getInvalidPortServiceReason(vertex_descriptor node_id, ShipType type) const;
    std::string getInvalidPortIdleReason(vertex_descriptor node_id, ShipType type) const;

    double getDefaultServiceShape() const { return default_service_shape_k_; }

    void setDefaultServiceShape(double shape) { default_service_shape_k_ = shape; }

    void changeEdgeCapacity(const std::string& edge_name, int new_capacity);
    int findNodeByIndexSuffix(const std::string& name) const;

    int nameToID(const std::string& name) const {
        auto it = node_lookup_.find(name);
        if (it != node_lookup_.end()) return it->second;
        int fallback_id = findNodeByIndexSuffix(name);
        if (fallback_id != -1) return fallback_id;
        throw std::runtime_error("Unknown node name: " + name);
    }

    const std::string& idToName(int id) const { return graph_[id].name; }

    edge_descriptor findEdgeByNodeNames(const std::string &name1,
                                        const std::string &name2) const;
    edge_descriptor findEdgeByName(const std::string& edge_name) const;
    std::queue<QueueElement>& getEdgeQueueMutable(edge_descriptor edge);
    void addNode(const std::string& name, NodeType type, std::map<ShipType, double> port_service_times,
                 int max_capacity, double mean_idle_time, double latitude_degrees, double longitude_degrees);
    void markPortIgnored(vertex_descriptor node);
    void adjustPortServiceTimes(vertex_descriptor node, double delta);
    void addEdge(const std::string& from, const std::string& to, double distance_km, EdgeType type, int max_pass,
                 const std::string& edge_name);

    bool getUsePortQueues() const { return use_port_queues_; }

    bool getUsePassQueues() const { return use_pass_queues_; }

    void setUsePortQueues(bool use_port_queues) { use_port_queues_ = use_port_queues; }

    void setUsePassQueues(bool use_pass_queues) {
        if (use_pass_queues_ != use_pass_queues) invalidateRouteCache();
        use_pass_queues_ = use_pass_queues;
    }

    void clearShockWindows();
    void addShockWindowForEdge(const std::string& edge_name, ShockWindow window);
    bool isShockChokepointEdge(const std::string& edge_name) const;

   private:
    struct RouteKey {
        vertex_descriptor start;
        vertex_descriptor end;
        bool operator==(const RouteKey& other) const { return start == other.start && end == other.end; }
    };

    struct RouteKeyHash {
        size_t operator()(const RouteKey& key) const {
            const size_t first = std::hash<vertex_descriptor>{}(key.start);
            const size_t second = std::hash<vertex_descriptor>{}(key.end);
            return first ^ (second + 0x9e3779b9 + (first << 6) + (first >> 2));
        }
    };

    struct RouteCache {
        RouteCache() = default;
        RouteCache(const RouteCache&) {}
        RouteCache& operator=(const RouteCache&) {
            clear();
            return *this;
        }

        void clear() {
            std::lock_guard<std::mutex> lock(mutex);
            paths.clear();
            edge_count = 0;
            destination_trees.clear();
            tree_bytes = 0;
            next_use = 0;
        }

        struct DestinationTree {
            std::vector<std::uint32_t> next_edge_offsets;
            size_t last_use = 0;
        };

        mutable std::mutex mutex;
        bool mutable_graph_exposed = false;
        std::unordered_map<RouteKey, std::vector<edge_descriptor>, RouteKeyHash> paths;
        size_t edge_count = 0;
        std::unordered_map<vertex_descriptor, DestinationTree> destination_trees;
        size_t tree_bytes = 0;
        size_t next_use = 0;
    };

    void invalidateRouteCache() const { route_cache_.clear(); }
    Graph graph_;
    std::unordered_map<std::string, vertex_descriptor> node_lookup_;
    double default_service_shape_k_ = 1.0;
    static constexpr double kKmPerKnotDay = 1.852 * 24.0;
    static constexpr double kMinimumTravelTimeDays = 1e-6;
    std::array<double, 6> travel_time_days_per_km_{{1.0 / kKmPerKnotDay, 1.0 / kKmPerKnotDay,
                                                    1.0 / kKmPerKnotDay, 1.0 / kKmPerKnotDay,
                                                    1.0 / kKmPerKnotDay, 1.0 / kKmPerKnotDay}};

    bool use_port_queues_ = false;
    bool use_pass_queues_ = false;

    std::unordered_map<std::string, std::vector<ShockWindow>> closure_windows_by_edge_;
    std::unordered_set<std::string> opt_in_chokepoint_edges_;
    mutable RouteCache route_cache_;
};
