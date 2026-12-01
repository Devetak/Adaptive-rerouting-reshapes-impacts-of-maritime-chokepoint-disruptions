#include "GraphNetwork.hpp"
#include <algorithm>
#include <boost/graph/graph_traits.hpp>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

namespace {
constexpr double kEarthRadiusKm = 6371.0;
}

std::vector<GraphNetwork::edge_descriptor> GraphNetwork::astar(const vertex_descriptor start,
                                                               const vertex_descriptor end,
                                                               double current_timestamp, ShipType type) const {
    const size_t num_verts = boost::num_vertices(graph_);
    if (start == Graph::null_vertex() || end == Graph::null_vertex() || static_cast<size_t>(start) >= num_verts ||
        static_cast<size_t>(end) >= num_verts) {
        return {};
    }
    if (start == end) return {};

    bool cacheable = !use_pass_queues_ && !route_cache_.mutable_graph_exposed;
    if (cacheable) {
        for (const auto& entry : closure_windows_by_edge_) {
            const auto& windows = entry.second;
            for (const auto& window : windows) {
                const bool known_now = window.predictability != ShockPredictability::None &&
                    (window.predictability != ShockPredictability::PredictableEnd || current_timestamp >= window.start);
                if (known_now && current_timestamp <= window.end) {
                    cacheable = false;
                    break;
                }
            }
            if (!cacheable) break;
        }
    }
    const RouteKey route_key{start, end};
    if (cacheable) {
        std::lock_guard<std::mutex> lock(route_cache_.mutex);
        auto cached = route_cache_.paths.find(route_key);
        if (cached != route_cache_.paths.end()) return cached->second;
    }

    const auto& graph = graph_;
    const auto is_ignored_port = [&graph](vertex_descriptor vertex) {
        const auto& node = graph[vertex];
        return node.type == NodeType::Port && node.ignored;
    };
    constexpr std::uint32_t kNoEdgeOffset = std::numeric_limits<std::uint32_t>::max();
    constexpr size_t kMaxTreeBytes = 256ULL * 1024ULL * 1024ULL;
    const bool tree_eligible = cacheable && num_verts <= kMaxTreeBytes / sizeof(std::uint32_t) &&
                               graph[end].type == NodeType::Port && !is_ignored_port(start) && !is_ignored_port(end);
    auto reconstruct_from_tree = [&](const std::vector<std::uint32_t>& offsets) {
        std::vector<edge_descriptor> path;
        vertex_descriptor current = start;
        for (size_t hops = 0; current != end && hops < num_verts; ++hops) {
            const std::uint32_t wanted = offsets[current];
            if (wanted == kNoEdgeOffset) return std::vector<edge_descriptor>{};
            auto [edge_it, edge_end] = boost::out_edges(current, graph);
            std::uint32_t offset = 0;
            for (; edge_it != edge_end && offset < wanted; ++edge_it, ++offset) {
            }
            if (edge_it == edge_end) return std::vector<edge_descriptor>{};
            const edge_descriptor edge = *edge_it;
            vertex_descriptor next = boost::target(edge, graph);
            if (next == current) next = boost::source(edge, graph);
            if (next == current) return std::vector<edge_descriptor>{};
            path.push_back(edge);
            current = next;
        }
        if (current != end) return std::vector<edge_descriptor>{};
        return path;
    };

    if (tree_eligible) {
        {
            std::lock_guard<std::mutex> lock(route_cache_.mutex);
            auto tree = route_cache_.destination_trees.find(end);
            if (tree != route_cache_.destination_trees.end()) {
                tree->second.last_use = ++route_cache_.next_use;
                return reconstruct_from_tree(tree->second.next_edge_offsets);
            }
        }

        using Vertex = GraphNetwork::vertex_descriptor;
        using QueueItem = std::pair<double, Vertex>;
        std::vector<double> distances(num_verts, std::numeric_limits<double>::infinity());
        std::vector<std::uint32_t> next_edge_offsets(num_verts, kNoEdgeOffset);
        std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> frontier;
        distances[end] = 0.0;
        frontier.emplace(0.0, end);
        while (!frontier.empty()) {
            const auto [distance, vertex] = frontier.top();
            frontier.pop();
            if (distance != distances[vertex]) continue;
            for (auto [edge_it, edge_end] = boost::out_edges(vertex, graph); edge_it != edge_end; ++edge_it) {
                const edge_descriptor edge = *edge_it;
                Vertex neighbor = boost::target(edge, graph);
                if (neighbor == vertex) neighbor = boost::source(edge, graph);
                if (neighbor == vertex || is_ignored_port(neighbor)) continue;
                const auto& data = graph[edge];
                if (data.type == EdgeType::Pass && data.max_passing_at_once == 0) continue;
                const double candidate = distance + data.distance_km;
                if (candidate < distances[neighbor]) {
                    std::uint32_t reverse_offset = 0;
                    auto [reverse_it, reverse_end] = boost::out_edges(neighbor, graph);
                    for (; reverse_it != reverse_end && *reverse_it != edge; ++reverse_it) ++reverse_offset;
                    if (reverse_it == reverse_end) continue;
                    distances[neighbor] = candidate;
                    next_edge_offsets[neighbor] = reverse_offset;
                    frontier.emplace(candidate, neighbor);
                }
            }
        }

        RouteCache::DestinationTree new_tree;
        new_tree.next_edge_offsets = std::move(next_edge_offsets);

        {
            std::lock_guard<std::mutex> lock(route_cache_.mutex);
            const size_t bytes = new_tree.next_edge_offsets.size() * sizeof(std::uint32_t);
            auto [tree, inserted] = route_cache_.destination_trees.try_emplace(end, std::move(new_tree));
            if (inserted) {
                while (route_cache_.tree_bytes + bytes > kMaxTreeBytes &&
                       route_cache_.destination_trees.size() > 1) {
                    auto oldest = route_cache_.destination_trees.end();
                    for (auto it = route_cache_.destination_trees.begin(); it != route_cache_.destination_trees.end();
                         ++it) {
                        if (it == tree) continue;
                        if (oldest == route_cache_.destination_trees.end() ||
                            it->second.last_use < oldest->second.last_use) {
                            oldest = it;
                        }
                    }
                    if (oldest == route_cache_.destination_trees.end()) break;
                    route_cache_.tree_bytes -= oldest->second.next_edge_offsets.size() * sizeof(std::uint32_t);
                    route_cache_.destination_trees.erase(oldest);
                }
                route_cache_.tree_bytes += bytes;
            }
            tree->second.last_use = ++route_cache_.next_use;
            return reconstruct_from_tree(tree->second.next_edge_offsets);
        }
    }
    auto cache_path = [&](const std::vector<edge_descriptor>& result) {
        constexpr size_t kMaxCachedRoutes = 16384;
        constexpr size_t kMaxCachedEdges = 1000000;
        if (!cacheable || result.size() > kMaxCachedEdges) return;
        std::lock_guard<std::mutex> lock(route_cache_.mutex);
        if (route_cache_.paths.find(route_key) != route_cache_.paths.end()) return;
        if (route_cache_.paths.size() >= kMaxCachedRoutes ||
            route_cache_.edge_count + result.size() > kMaxCachedEdges) {
            route_cache_.paths.clear();
            route_cache_.edge_count = 0;
        }
        route_cache_.paths.emplace(route_key, result);
        route_cache_.edge_count += result.size();
    };

    using Vertex = GraphNetwork::vertex_descriptor;
    using Edge = GraphNetwork::edge_descriptor;
    using Pair = std::pair<double, Vertex>;
    struct AStarScratch {
        std::vector<double> g_score;
        std::vector<double> f_score;
        std::vector<Edge> predecessor_edge;
        std::vector<std::uint32_t> visit_epoch;
        std::vector<Pair> open_heap;
        std::uint32_t epoch = 1;
    };

    static thread_local AStarScratch scratch;
    if (scratch.g_score.size() < num_verts) {
        scratch.g_score.resize(num_verts);
        scratch.f_score.resize(num_verts);
        scratch.predecessor_edge.resize(num_verts);
        scratch.visit_epoch.resize(num_verts, 0);
    }
    if (scratch.epoch == std::numeric_limits<std::uint32_t>::max()) {
        std::fill(scratch.visit_epoch.begin(), scratch.visit_epoch.end(), 0);
        scratch.epoch = 1;
    }

    const std::uint32_t current_epoch = scratch.epoch++;
    auto ensure_visited = [&](Vertex vertex) {
        if (scratch.visit_epoch[vertex] == current_epoch) return;
        scratch.visit_epoch[vertex] = current_epoch;
        scratch.g_score[vertex] = std::numeric_limits<double>::infinity();
    };

    ensure_visited(start);
    ensure_visited(end);
    std::vector<Edge> path;
    if (start == end) return path;

    const auto& destination = graph[end];
    const double destination_cos = std::cos(destination.lat_rad);
    const size_t type_index = static_cast<size_t>(type);
    const double days_per_km = type_index < travel_time_days_per_km_.size() ? travel_time_days_per_km_[type_index]
                                                                            : travel_time_days_per_km_.back();
    const auto estimate = [&graph, &destination, destination_cos, days_per_km](Vertex vertex) {
        const auto& a = graph[vertex];
        const double dlat = destination.lat_rad - a.lat_rad;
        const double dlon = destination.lon_rad - a.lon_rad;
        const double sin_dlat = std::sin(dlat / 2.0);
        const double sin_dlon = std::sin(dlon / 2.0);
        const double h = sin_dlat * sin_dlat + std::cos(a.lat_rad) * destination_cos * sin_dlon * sin_dlon;
        return kEarthRadiusKm * 2.0 * std::atan2(std::sqrt(h), std::sqrt(1.0 - h)) * days_per_km;
    };

    auto& open_heap = scratch.open_heap;
    open_heap.clear();
    if (open_heap.capacity() < num_verts) open_heap.reserve(num_verts);

    scratch.g_score[start] = 0.0;
    scratch.f_score[start] = estimate(start);
    open_heap.emplace_back(scratch.f_score[start], start);

    while (!open_heap.empty()) {
        std::pop_heap(open_heap.begin(), open_heap.end(), std::greater<Pair>());
        auto [f, u] = open_heap.back();
        open_heap.pop_back();
        if (f > scratch.f_score[u]) continue;
        if (u == end) break;
        for (auto [ei, ei_end] = boost::out_edges(u, graph); ei != ei_end; ++ei) {
            Edge e = *ei;
            Vertex v = boost::target(e, graph);
            if (v == u) v = boost::source(e, graph);
            ensure_visited(v);
            const auto& target_node = graph[v];
            if (target_node.type == NodeType::Port && target_node.ignored) continue;
            double weight = getTravelTime(e, type);
            if (graph[e].type == EdgeType::Pass) {
                const double arrival_time = current_timestamp + scratch.g_score[u];
                const double pass_queue_delay = getPassQueuingTime(graph[e], current_timestamp, arrival_time);

                if (!std::isfinite(pass_queue_delay)) continue;
                weight += pass_queue_delay;
            }
            if (weight == std::numeric_limits<double>::infinity()) continue;
            const double tentative_g = scratch.g_score[u] + weight;
            if (tentative_g < scratch.g_score[v]) {
                scratch.predecessor_edge[v] = e;
                scratch.g_score[v] = tentative_g;
                scratch.f_score[v] = tentative_g + estimate(v);
                open_heap.emplace_back(scratch.f_score[v], v);
                std::push_heap(open_heap.begin(), open_heap.end(), std::greater<Pair>());
            }
        }
    }

    if (scratch.g_score[end] == std::numeric_limits<double>::infinity()) {
        cache_path(path);
        return path;
    }
    Vertex current = end;
    while (current != start) {
        const Edge edge = scratch.predecessor_edge[current];
        path.push_back(edge);
        const Vertex source = boost::source(edge, graph);
        current = source == current ? boost::target(edge, graph) : source;
    }
    std::reverse(path.begin(), path.end());

    cache_path(path);

    return path;
}
