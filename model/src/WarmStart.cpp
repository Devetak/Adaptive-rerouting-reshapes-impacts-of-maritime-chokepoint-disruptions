#include "WarmStart.hpp"

#include <algorithm>
#include <boost/range/iterator_range_core.hpp>
#include <cmath>
#include <iomanip>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>

#include "Simulation.hpp"

namespace {
using V = GraphNetwork::vertex_descriptor;
using E = GraphNetwork::edge_descriptor;
struct QueueState {
    std::vector<QueueElement> items;
    std::unordered_map<int, int> counts, removed;
    std::size_t tombstones = 0;
};
struct ShipState {
    int id, type, pass, port;
    V current, destination, pending_port = 0;
    std::size_t path_index = 0;
    double last_recalculation = 0, reach = 0, service_start = 0;
    bool recompute = false, has_pending = false, arrival_recorded = false, timings_recorded = false;
    int older, newer;
    std::string older_name, newer_name;
    std::vector<std::size_t> path;
};

std::vector<V> vertices(const GraphNetwork::Graph &graph) {
    std::vector<V> out;
    out.reserve(boost::num_vertices(graph));
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) out.push_back(v);
    return out;
}
std::vector<E> edges(const GraphNetwork::Graph &graph) {
    std::vector<E> out;
    out.reserve(boost::num_edges(graph));
    for (auto e : boost::make_iterator_range(boost::edges(graph))) out.push_back(e);
    return out;
}
const auto &queueItems(const std::queue<QueueElement> &queue) {
    struct Accessor : std::queue<QueueElement> {
        using std::queue<QueueElement>::c;
    };
    return queue.*&Accessor::c;
}
void writeMap(std::ostream &out, const std::unordered_map<int, int> &values) {
    std::map<int, int> sorted(values.begin(), values.end());
    out << sorted.size();
    for (const auto &[id, n] : sorted) out << ' ' << id << ' ' << n;
    out << '\n';
}
std::unordered_map<int, int> readMap(std::istream &in, const std::unordered_map<int, bool> &ids) {
    std::size_t n = 0;
    if (!(in >> n) || n > 2'000'000) throw std::runtime_error("Invalid warm-start queue map.");
    std::unordered_map<int, int> out;
    for (std::size_t i = 0; i < n; ++i) {
        int id = -1, count = 0;
        if (!(in >> id >> count) || count <= 0 || !ids.contains(id) || !out.emplace(id, count).second)
            throw std::runtime_error("Invalid warm-start queue map entry.");
    }
    return out;
}
void writeQueue(std::ostream &out, const QueueState &q, double now) {
    out << q.items.size() << ' ' << q.tombstones << '\n';
    for (const auto &x : q.items)
        out << std::setprecision(17) << x.time_of_arrival - now << ' ' << x.time_of_exit - now << ' ' << x.ship_id
            << '\n';
    writeMap(out, q.counts);
    writeMap(out, q.removed);
}
QueueState readQueue(std::istream &in, const std::unordered_map<int, bool> &ids) {
    QueueState q;
    std::size_t n = 0;
    if (!(in >> n >> q.tombstones) || n > 100'000'000 || q.tombstones > n)
        throw std::runtime_error("Invalid warm-start queue header.");
    q.items.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        QueueElement x{};
        if (!(in >> x.time_of_arrival >> x.time_of_exit >> x.ship_id) || !std::isfinite(x.time_of_arrival) ||
            !std::isfinite(x.time_of_exit) || !ids.contains(x.ship_id))
            throw std::runtime_error("Invalid warm-start queue item.");
        q.items.push_back(x);
    }
    q.counts = readMap(in, ids);
    q.removed = readMap(in, ids);
    std::size_t removed = 0;
    for (const auto &[_, n] : q.removed) removed += n;
    if (removed != q.tombstones) throw std::runtime_error("Warm-start tombstone count mismatch.");
    return q;
}
void validateQueueCounts(const QueueState &q, bool untracked) {
    std::unordered_map<int, int> active;
    for (const auto &item : q.items) ++active[item.ship_id];
    for (const auto &[id, removed] : q.removed) {
        auto found = active.find(id);
        if (found == active.end() || found->second < removed)
            throw std::runtime_error("Warm-start queue tombstones exceed queued entries.");
        found->second -= removed;
        if (found->second == 0) active.erase(found);
    }
    if (untracked) {
        if (!q.counts.empty() || !q.removed.empty() || q.tombstones != 0)
            throw std::runtime_error("Unlimited pass queue has tracked queue counters.");
    } else if (active != q.counts) {
        throw std::runtime_error("Warm-start queue counts do not match active queue entries.");
    }
}
void applyQueue(std::queue<QueueElement> &to, const QueueState &from) {
    to = {};
    for (const auto &x : from.items) to.push(x);
}
}

void WarmStartSerializer::write(const Simulation &s, std::ostream &out) {
    if (!s.params_.closures.empty() || !s.params_.disruptions.empty())
        throw std::runtime_error(
            "Warm-start checkpoints require a run with no "
            "configured edge or port disruptions.");
    if (!std::isfinite(s.current_time_)) throw std::runtime_error("Invalid warm-start checkpoint time.");
    const auto &g = s.network_.getGraph();
    const auto vs = vertices(g);
    const auto es = edges(g);
    const double now = s.current_time_;
    std::map<E, std::size_t> edge_ids;
    for (std::size_t i = 0; i < es.size(); ++i) edge_ids.emplace(es[i], i);
    std::unordered_map<int, bool> ids;
    for (const auto &ship : s.ships_) ids.emplace(ship->id_, true);
    out << "TIDES_WARM_START_V3 0 " << std::setprecision(17) << now << ' '
        << vs.size() << ' ' << es.size() << ' ' << s.legend_names_by_index_.size() << ' ' << s.ships_.size() << '\n'
        << "SPEEDS " << s.params_.ship_types_config.size();
    std::map<int, double> speeds;
    for (const auto& config : s.params_.ship_types_config) speeds.emplace(static_cast<int>(config.type), config.speed_knots);
    for (const auto& [type, speed] : speeds) out << ' ' << type << ' ' << speed;
    out << '\n' << s.rng_ << '\n';
    for (const auto &p : s.ships_) {
        const auto [older, newer] = p->history_.recentValidStates();
        if (older < 0 || newer < 0) throw std::runtime_error("Ship lacks two Markov states for warm-start checkpoint.");
        out << p->id_ << ' ' << static_cast<int>(p->type_) << ' ' << p->current_node_ << ' ' << p->destination_ << ' '
            << p->path_index_ << ' ' << p->last_recalculation_ - now << ' ' << p->pending_trajectory_recompute_ << ' ';
        out << (p->current_pass_edge_ ? static_cast<int>(edge_ids.at(*p->current_pass_edge_)) : -1) << ' '
            << (p->current_port_queue_ ? static_cast<int>(*p->current_port_queue_) : -1) << ' '
            << p->path_edges_.size();
        for (auto edge : p->path_edges_) out << ' ' << edge_ids.at(edge);
        out << ' ' << p->pending_port_call_.has_value();
        if (p->pending_port_call_) {
            const auto &c = *p->pending_port_call_;
            out << ' ' << c.port << ' ' << c.port_reach_timestamp - now << ' ' << c.service_start_timestamp - now << ' '
                << c.arrival_recorded << ' ' << c.timings_recorded;
        }
        out << ' ' << older << ' ' << newer << ' ' << std::quoted(s.legend_index_to_name(older)) << ' '
            << std::quoted(s.legend_index_to_name(newer)) << '\n';
    }
    for (auto v : vs) {
        const auto &node = g[v];
        out << node.port_queues.size() << '\n';
        for (const auto &[type, q] : node.port_queues) {
            QueueState x;
            for (const auto &item : queueItems(q.queue)) x.items.push_back(item);
            x.counts = q.q_counts;
            x.removed = q.q_removed_counts;
            x.tombstones = q.q_tombstones;
            out << static_cast<int>(type) << ' ' << q.capacity << '\n';
            writeQueue(out, x, now);
        }
    }
    for (auto e : es) {
        const auto &d = g[e];
        QueueState q;
        for (const auto &x : queueItems(d.queue)) q.items.push_back(x);
        q.counts = d.q_counts;
        q.removed = d.q_removed_counts;
        q.tombstones = d.q_tombstones;
        writeQueue(out, q, now);
        auto day = d.daily_entries.find(static_cast<int>(std::floor(now)));
        out << (day == d.daily_entries.end() ? 0 : day->second) << '\n';
    }
    const auto events = s.event_queue_->getHeapForWarmStart();
    if (!std::is_heap(events.begin(), events.end(), EventCompare{}))
        throw std::runtime_error("Warm-start event queue is not a valid heap.");
    out << events.size() << '\n';
    for (const auto &event : events) {
        const auto *p = std::get_if<Ship *>(&event.data);
        if (!p || !*p || !ids.contains((*p)->id_) ||
            (event.type != EventType::SHIP_MOVING && event.type != EventType::SHIP_IDLE_COMPLETE &&
             event.type != EventType::SHIP_RESCHEDULE && event.type != EventType::SHIP_PORT_SERVICE_START))
            throw std::runtime_error("Warm-start contains an unsupported event.");
        if (!std::isfinite(event.timestamp) || event.timestamp < now)
            throw std::runtime_error("Warm-start contains an event before the checkpoint time.");
        out << std::setprecision(17) << event.timestamp - now << ' ' << static_cast<int>(event.type) << ' ' << (*p)->id_
            << '\n';
    }
    if (!out) throw std::runtime_error("Failed to write warm-start checkpoint.");
}

void WarmStartSerializer::read(Simulation &s, std::istream &in, std::optional<unsigned int> reseed) {
    std::string magic, reserved;
    double old_time = 0;
    std::size_t nv = 0, ne = 0, nl = 0, ns = 0;
    if (!(in >> magic >> reserved >> old_time >> nv >> ne >> nl >> ns) || magic != "TIDES_WARM_START_V3" ||
        !std::isfinite(old_time) || ns > 2'000'000)
        throw std::runtime_error("Invalid TIDES warm-start V3 header; regenerate checkpoints for this version.");
    const auto &gc = s.network_.getGraph();
    const auto vs = vertices(gc);
    const auto es = edges(gc);
    if (nv != vs.size() || ne != es.size() ||
        nl != s.legend_names_by_index_.size())
        throw std::runtime_error(
            "Saved-state dimensions do not match the network or legend.");
    std::string speed_marker;
    std::size_t speed_count = 0;
    if (!(in >> speed_marker >> speed_count) || speed_marker != "SPEEDS" ||
        speed_count != s.params_.ship_types_config.size())
        throw std::runtime_error("Warm-start ship-speed map does not match the configured fleet.");
    std::map<int, double> saved_speeds, configured_speeds;
    for (const auto& config : s.params_.ship_types_config)
        configured_speeds.emplace(static_cast<int>(config.type), config.speed_knots);
    for (std::size_t i = 0; i < speed_count; ++i) {
        int type = -1;
        double speed = 0.0;
        if (!(in >> type >> speed) || !std::isfinite(speed) || speed <= 0.0 ||
            !saved_speeds.emplace(type, speed).second)
            throw std::runtime_error("Invalid warm-start ship-speed map.");
    }
    if (saved_speeds != configured_speeds)
        throw std::runtime_error("Warm-start ship speeds differ from the configured fleet.");
    if (!(in >> s.rng_)) throw std::runtime_error("Invalid warm-start RNG state.");
    if (reseed) s.rng_.seed(*reseed);
    std::unordered_map<int, bool> ids;
    ids.reserve(ns);
    std::vector<ShipState> ships;
    ships.reserve(ns);
    std::map<int, std::size_t> ships_by_type;
    for (std::size_t i = 0; i < ns; ++i) {
        ShipState x{};
        std::size_t npath = 0;
        int type = -1;
        if (!(in >> x.id >> type >> x.current >> x.destination >> x.path_index >> x.last_recalculation >> x.recompute >>
              x.pass >> x.port >> npath) ||
            x.id < 0 || !ids.emplace(x.id, true).second || type < 0 || type >= static_cast<int>(ShipType::Default) ||
            x.current >= nv || x.destination >= nv || !std::isfinite(x.last_recalculation) ||
            x.last_recalculation > 0 || npath > ne)
            throw std::runtime_error("Invalid warm-start ship row.");
        x.type = type;
        if (!s.markov_models_.contains(static_cast<ShipType>(type)))
            throw std::runtime_error("Warm-start ship type has no Markov model.");
        ++ships_by_type[type];
        if ((x.pass >= 0 && static_cast<std::size_t>(x.pass) >= ne) ||
            (x.port >= 0 && static_cast<std::size_t>(x.port) >= nv))
            throw std::runtime_error("Invalid warm-start ship queue state.");
        for (std::size_t j = 0; j < npath; ++j) {
            std::size_t edge = 0;
            if (!(in >> edge) || edge >= ne) throw std::runtime_error("Invalid warm-start path.");
            x.path.push_back(edge);
        }
        if (x.path_index > x.path.size() || !(in >> x.has_pending))
            throw std::runtime_error("Invalid warm-start path/pending state.");
        if (x.has_pending &&
            (!(in >> x.pending_port >> x.reach >> x.service_start >> x.arrival_recorded >> x.timings_recorded) ||
             x.pending_port >= nv || !std::isfinite(x.reach) || !std::isfinite(x.service_start)))
            throw std::runtime_error("Invalid warm-start pending port call.");
        if (!(in >> x.older >> x.newer >> std::quoted(x.older_name) >> std::quoted(x.newer_name)) || x.older < 0 ||
            x.newer < 0 || x.older >= static_cast<int>(nl) || x.newer >= static_cast<int>(nl) ||
            s.legend_index_to_name(x.older) != x.older_name || s.legend_index_to_name(x.newer) != x.newer_name)
            throw std::runtime_error("Invalid warm-start Markov states.");
        ships.push_back(std::move(x));
    }
    std::size_t expected_ships = 0;
    for (const auto &config : s.params_.ship_types_config) {
        if (config.count < 0 || ships_by_type[static_cast<int>(config.type)] != static_cast<std::size_t>(config.count))
            throw std::runtime_error(
                "Warm-start fleet composition does not match "
                "the supplied ship configuration.");
        expected_ships += static_cast<std::size_t>(config.count);
    }
    if (expected_ships != ns)
        throw std::runtime_error(
            "Warm-start fleet size does not match the "
            "supplied ship configuration.");
    std::vector<std::vector<std::pair<ShipType, QueueState>>> ports(nv);
    for (std::size_t i = 0; i < nv; ++i) {
        std::size_t n = 0;
        if (!(in >> n) || n > 16) throw std::runtime_error("Invalid warm-start port queues.");
        std::set<int> seen;
        for (std::size_t j = 0; j < n; ++j) {
            int type = -1, capacity = -1;
            if (!(in >> type >> capacity) || type < 0 || type > static_cast<int>(ShipType::Default) || capacity < 0 ||
                !seen.insert(type).second)
                throw std::runtime_error("Invalid warm-start port queue header.");
            auto q = readQueue(in, ids);
            validateQueueCounts(q, false);
            auto p = gc[vs[i]].port_queues.find(static_cast<ShipType>(type));
            if (p == gc[vs[i]].port_queues.end() || p->second.capacity != capacity)
                throw std::runtime_error("Warm-start port queue topology mismatch.");
            ports[i].emplace_back(static_cast<ShipType>(type), std::move(q));
        }
    }
    std::vector<QueueState> pass_queues;
    std::vector<int> today;
    pass_queues.reserve(ne);
    today.reserve(ne);
    for (std::size_t i = 0; i < ne; ++i) {
        auto q = readQueue(in, ids);
        const auto &edge = gc[es[i]];
        validateQueueCounts(q, edge.max_passing_at_once < 0);
        int count = 0;
        if (!(in >> count) || count < 0 || (edge.daily_entry_limit > 0 && count > edge.daily_entry_limit) ||
            (edge.daily_entry_limit == 0 && count != 0))
            throw std::runtime_error("Invalid daily passage count.");
        pass_queues.push_back(std::move(q));
        today.push_back(count);
    }
    std::size_t n_events = 0;
    if (!(in >> n_events) || n_events > 50'000'000) throw std::runtime_error("Invalid warm-start event count.");
    std::vector<std::tuple<double, EventType, int>> events;
    events.reserve(n_events);
    for (std::size_t i = 0; i < n_events; ++i) {
        double t = 0;
        int type = 0, id = -1;
        if (!(in >> t >> type >> id) || !std::isfinite(t) || t < 0 || !ids.contains(id) ||
            (type != 1 && type != 5 && type != 7 && type != 8))
            throw std::runtime_error("Invalid warm-start event row.");
        events.emplace_back(t, static_cast<EventType>(type), id);
    }
    std::string trailing;
    if (in >> trailing) throw std::runtime_error("Unexpected data after warm-start checkpoint.");

    auto &g = s.network_.graph_;
    s.ships_.clear();
    s.ships_.reserve(ns);
    for (const auto &x : ships) {
        auto model = s.markov_models_.at(static_cast<ShipType>(x.type)).get();
        auto ship = std::make_unique<Ship>(x.id, static_cast<ShipType>(x.type), x.current, x.current, s.network_, model,
                                           s.rng_);
        ship->current_node_ = x.current;
        ship->destination_ = x.destination;
        ship->path_edges_.clear();
        for (auto e : x.path) ship->path_edges_.push_back(es[e]);
        ship->path_index_ = x.path_index;
        ship->last_recalculation_ = x.last_recalculation;
        ship->pending_trajectory_recompute_ = x.recompute;
        if (x.pass >= 0) ship->current_pass_edge_ = es[x.pass];
        if (x.port >= 0) ship->current_port_queue_ = static_cast<V>(x.port);
        if (x.has_pending)
            ship->pending_port_call_ =
                PendingPortCall{x.pending_port, x.reach, x.service_start, x.arrival_recorded, x.timings_recorded};
        ship->history_.setPortMode(s.params_.port_mode);
        ship->history_.resetToMarkovStates(-1, x.older, x.older_name, 0, x.newer, x.newer_name);
        s.ships_.push_back(std::move(ship));
    }
    s.build_ship_id_map();
    for (std::size_t i = 0; i < nv; ++i)
        for (auto &[type, q] : ports[i]) {
            auto &target = g[vs[i]].port_queues.at(type);
            applyQueue(target.queue, q);
            target.q_counts = std::move(q.counts);
            target.q_removed_counts = std::move(q.removed);
            target.q_tombstones = q.tombstones;
        }
    for (std::size_t i = 0; i < ne; ++i) {
        auto &target = g[es[i]];
        applyQueue(target.queue, pass_queues[i]);
        target.q_counts = std::move(pass_queues[i].counts);
        target.q_removed_counts = std::move(pass_queues[i].removed);
        target.q_tombstones = pass_queues[i].tombstones;
        target.daily_entries.clear();
        if (today[i]) target.daily_entries[0] = today[i];
    }
    std::vector<Event> heap;
    heap.reserve(events.size());
    for (const auto &[t, type, id] : events) {
        auto it = s.ship_id_map_.find(id);
        if (it == s.ship_id_map_.end()) throw std::runtime_error("Warm-start event refers to a missing ship.");
        heap.emplace_back(t, it->second, type);
    }
    if (!std::is_heap(heap.begin(), heap.end(), EventCompare{}))
        throw std::runtime_error("Warm-start event rows are not a valid heap.");
    s.event_queue_->restoreHeapForWarmStart(std::move(heap));
    s.current_time_ = 0;
    s.port_arrivals_.clear();
    s.physical_arrivals_.clear();
    s.service_starts_.clear();
    s.stuck_ships_.clear();
}
