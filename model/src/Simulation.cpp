#include "Simulation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "Event.hpp"
#include "WarmStart.hpp"

namespace {
void emitInitializationProgress(const Simulation::InitializationProgressCallback& callback, int percent,
                                const std::string& message) {
    if (!callback) return;
    callback(std::max(0, std::min(100, percent)), message);
}

class ScopedTimer {
   public:
    ScopedTimer(const std::string& label, bool enabled)
        : label_(label), enabled_(enabled), start_(std::chrono::steady_clock::now()) {}

    ~ScopedTimer() {
        if (!enabled_) return;
        auto elapsed = std::chrono::steady_clock::now() - start_;
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
        std::cerr << "[TIMER] " << label_ << ": " << ms << " ms" << std::endl;
    }

   private:
    std::string label_;
    bool enabled_;
    std::chrono::steady_clock::time_point start_;
};

}

const std::string& Simulation::legend_index_to_name(int index) const {
    static const std::string unknown = "Unknown";
    if (index >= 0 && static_cast<size_t>(index) < legend_names_by_index_.size()) {
        const auto& name = legend_names_by_index_[index];
        if (!name.empty()) {
            return name;
        }
    }
    return unknown;
}

std::optional<std::pair<int, int>> Simulation::sampleMappedDestination(ShipType type, MarkovModel* model,
                                                                       const HistoryLog& history,
                                                                       int forbidden_network_id) {
    if (!model) {
        return std::nullopt;
    }

    std::vector<MarkovModel::Transition> candidates;
    double total_weight = 0.0;
    for (const auto& [dest_legend_index, weight] : model->transitionOptionsForHistory(history)) {
        if (weight <= 0.0 || model->isNodeAlwaysResampled(dest_legend_index) || dest_legend_index < 0 ||
            static_cast<size_t>(dest_legend_index) >= legend_to_network_id_map_.size()) {
            continue;
        }
        const int mapped_network = legend_to_network_id_map_[dest_legend_index];
        if (mapped_network < 0 || mapped_network == forbidden_network_id ||
            !network_.isPortServiceValidForShipType(mapped_network, type)) {
            continue;
        }
        candidates.emplace_back(dest_legend_index, weight);
        total_weight += weight;
    }

    if (candidates.empty()) {
        return std::nullopt;
    }

    std::uniform_real_distribution<double> dist(0.0, total_weight);
    const double draw = dist(rng_);
    double cumulative = 0.0;
    int selected = candidates.back().first;
    for (const auto& [legend_id, weight] : candidates) {
        cumulative += weight;
        if (draw < cumulative) {
            selected = legend_id;
            break;
        }
    }
    return std::make_pair(selected, legend_to_network_id_map_[selected]);
}

std::optional<std::pair<int, int>> Simulation::sampleDestinationForTesting(ShipType type, const HistoryLog& history,
                                                                           int forbidden_network_id) {
    auto it = markov_models_.find(type);
    MarkovModel* model = (it != markov_models_.end()) ? it->second.get() : nullptr;
    return sampleMappedDestination(type, model, history, forbidden_network_id);
}

MarkovModel& Simulation::getMarkovModelForTesting(ShipType type) {
    auto it = markov_models_.find(type);
    if (it == markov_models_.end() || !it->second) {
        throw std::out_of_range("Markov model not available for requested type");
    }
    return *(it->second);
}

void Simulation::recordStuckShip(Ship* ship, double timestamp, const std::string& reason) {
    if (!ship) return;

    StuckShipRecord record;
    record.ship_id = ship->getID();
    record.ship_type = ship->getType();
    record.timestamp = timestamp;
    record.current_node = network_.idToName(ship->getCurrentNode());
    record.reason = reason;

    const auto [older, newest] = ship->getHistory().recentValidStates();
    record.older_history_id = older;
    record.newer_history_id = newest;

    stuck_ships_.push_back(record);
}

Simulation::Simulation(const SimulationParams& params, std::mt19937& rng)
    : params_(params),
      event_queue_(std::make_unique<EventQueue>()),
      markov_models_(),
      rng_(rng),
      network_(),
      current_time_(0.0) {
    std::set<ShipType> configured_types;
    for (const auto& config : params_.ship_types_config) {
        if (config.type == ShipType::Default || config.name != shipTypeToString(config.type) || config.count < 0 ||
            !std::isfinite(config.speed_knots) || config.speed_knots <= 0.0 ||
            !configured_types.insert(config.type).second) {
            throw std::invalid_argument("Ship type configs require unique valid types, nonnegative counts, and "
                                        "finite positive speed_knots");
        }
        network_.setShipTypeSpeed(config.type, config.speed_knots);
    }
    size_t initial_network_size_guess = 1000;
    network_to_legend_id_map_.assign(initial_network_size_guess, -1);
}

int Simulation::getNetworkIdFromLegendId(int legend_id) const {
    if (legend_id < 0 || static_cast<size_t>(legend_id) >= legend_to_network_id_map_.size()) {
        if (legend_to_network_id_map_.empty()) {
            throw std::runtime_error("Legend-to-network map is not built yet.");
        }
        throw std::out_of_range("Legend ID " + std::to_string(legend_id) +
                                " out of range for legend_to_network_id map (size: " +
                                std::to_string(legend_to_network_id_map_.size()) + ").");
    }
    int network_id = legend_to_network_id_map_[legend_id];
    if (network_id == -1) {
        bool legend_id_exists = false;
        for (const auto& entry : legend_) {
            if (entry.index == legend_id) {
                legend_id_exists = true;
                break;
            }
        }
        if (legend_id_exists) {
            throw std::runtime_error("No network ID mapped for existing legend ID: " + std::to_string(legend_id) +
                                     ". Node name might be missing in the network file.");
        } else {
            throw std::runtime_error("Legend ID " + std::to_string(legend_id) +
                                     " does not exist in the provided legend file.");
        }
    }
    return network_id;
}

int Simulation::getLegendIdFromNetworkId(int network_id) const {
    if (network_id < 0 || static_cast<size_t>(network_id) >= network_to_legend_id_map_.size()) {
        if (network_to_legend_id_map_.empty()) {
            throw std::runtime_error("Network-to-legend map is not built yet.");
        }
        throw std::out_of_range("Network ID " + std::to_string(network_id) +
                                " out of range for network_to_legend_id map (size: " +
                                std::to_string(network_to_legend_id_map_.size()) + ").");
    }
    return network_to_legend_id_map_[network_id];
}

static std::string extract_suffix(const std::string& name) {
    auto pos = name.rfind('_');
    return (pos != std::string::npos) ? name.substr(pos + 1) : name;
}

void Simulation::buildLegendMappings() {
    if (legend_.empty()) {
        std::cerr << "Warning: Legend is empty, cannot build mappings." << std::endl;
        return;
    }

    size_t num_network_nodes = boost::num_vertices(network_.getGraph());
    if (num_network_nodes == 0) {
        std::cerr << "Warning: Network has 0 vertices. Cannot build mappings effectively." << std::endl;
        network_to_legend_id_map_.clear();
        legend_to_network_id_map_.clear();
        name_to_legend_.clear();
        return;
    }
    network_to_legend_id_map_.assign(num_network_nodes,
                                     -1);

    int max_legend_index = -1;
    for (const auto& entry : legend_) {
        if (entry.index < 0) {
            std::cerr << "Warning: Found negative legend index: " << entry.index << " for name '" << entry.name
                      << "'. Skipping this entry." << std::endl;
            continue;
        }
        if (entry.index > max_legend_index) {
            max_legend_index = entry.index;
        }
    }

    if (max_legend_index < 0) {
        std::cerr << "Warning: No valid positive legend indices found. "
                     "Legend-to-network map will be empty."
                  << std::endl;
        legend_to_network_id_map_.clear();
    } else {
        legend_to_network_id_map_.assign(max_legend_index + 1, -1);
    }

    name_to_legend_.clear();
    legend_names_by_index_.assign(legend_to_network_id_map_.size(), "");

    std::unordered_map<std::string, int> network_suffix_to_id;
    for (size_t nid = 0; nid < num_network_nodes; ++nid) {
        const std::string& node_name = network_.idToName(nid);
        std::string node_suffix = extract_suffix(node_name);
        network_suffix_to_id[node_suffix] = nid;
    }

    for (const auto& entry : legend_) {
        if (entry.index < 0) {
            continue;
        }
        if (static_cast<size_t>(entry.index) < legend_names_by_index_.size()) {
            legend_names_by_index_[entry.index] = entry.name;
        }

        std::string legend_suffix = extract_suffix(entry.name);
        auto it = network_suffix_to_id.find(legend_suffix);
        if (it == network_suffix_to_id.end()) {
            std::cerr << "Warning: Could not find network node for legend entry '" << entry.name << "' (index "
                      << entry.index << "): Unknown node suffix: " << legend_suffix
                      << ". Skipping mapping for this entry." << std::endl;
            continue;
        }
        int network_id = it->second;
        try {
            const auto& g = network_.getGraph();
            if (g[network_id].type != NodeType::Port) {
                std::cerr << "Warning: Legend entry '" << entry.name << "' (index " << entry.index
                          << ") maps to a non-port network node ('" << g[network_id].name
                          << "'). Skipping this mapping." << std::endl;
                continue;
            }
        } catch (...) {
            std::cerr << "Warning: Unable to validate node type for legend entry '" << entry.name << "' (index "
                      << entry.index << "). Skipping mapping." << std::endl;
            continue;
        }
        if (static_cast<size_t>(entry.index) >= legend_to_network_id_map_.size()) {
            std::cerr << "Warning: Legend Index " << entry.index << " for legend entry '" << entry.name
                      << "' is out of bounds for map (size: " << legend_to_network_id_map_.size() << "). Skipping."
                      << std::endl;
            continue;
        }
        if (legend_to_network_id_map_[entry.index] != -1) {
            std::cerr << "Warning: Duplicate legend index found: " << entry.index << ". Overwriting mapping for name '"
                      << entry.name << "' (previous was for network ID " << legend_to_network_id_map_[entry.index]
                      << ")." << std::endl;
        }
        legend_to_network_id_map_[entry.index] = network_id;
        if (static_cast<size_t>(network_id) >= network_to_legend_id_map_.size()) {
            std::cerr << "Error: Network ID " << network_id << " derived from name '" << entry.name
                      << "' is out of bounds for network_to_legend_id_map_ (size: " << network_to_legend_id_map_.size()
                      << "). This indicates an inconsistency. Skipping Net->Legend mapping." << std::endl;
            continue;
        }
        if (network_to_legend_id_map_[network_id] != -1) {
            std::string previous_name = "unknown (index " + std::to_string(network_to_legend_id_map_[network_id]) + ")";
            try {
                previous_name = network_.idToName(network_id);
            } catch (const std::exception& name_lookup_err) {
                std::cerr << " (Could not retrieve name for network ID " << network_id
                          << " during warning generation: " << name_lookup_err.what() << ")" << std::endl;
            }
            std::cerr << "Warning: Network node ID " << network_id << " ('" << previous_name
                      << "') maps to multiple legend indices. Overwriting previous index "
                      << network_to_legend_id_map_[network_id] << " with index " << entry.index << " (from name '"
                      << entry.name << "')." << std::endl;
        }
        network_to_legend_id_map_[network_id] = entry.index;
        if (name_to_legend_.count(legend_suffix)) {
            std::cerr << "Warning: Duplicate legend suffix '" << legend_suffix
                      << "' found in legend file. Overwriting mapping for legend index "
                      << name_to_legend_[legend_suffix] << " with " << entry.index << "." << std::endl;
        }
        name_to_legend_[legend_suffix] = entry.index;
    }
    std::cout << "Built legend mappings. Legend->Net size: " << legend_to_network_id_map_.size()
              << ", Net->Legend size: " << network_to_legend_id_map_.size()
              << ", Name->Legend size: " << name_to_legend_.size() << std::endl;

    for (size_t nid = 0; nid < network_to_legend_id_map_.size(); ++nid) {
        if (network_to_legend_id_map_[nid] == -1) {
            const auto& node = network_.getGraph()[nid];
            if (node.type == NodeType::Port) {
                network_.markPortIgnored(nid);
                std::cerr << "[IGNORED PORT] Network node '" << node.name << "' (id " << nid
                          << ") has no legend mapping and will be ignored as a port." << std::endl;
            }
        }
    }
}

void Simulation::initializeBase(const InitializationProgressCallback& progress_callback) {
    ScopedTimer timer_main("Simulation::initializeBase", params_.debug_logging);
    emitInitializationProgress(progress_callback, 0, "Resetting simulation state.");
    event_queue_ = std::make_unique<EventQueue>();
    ships_.clear();
    ship_id_map_.clear();
    port_arrivals_.clear();
    physical_arrivals_.clear();
    service_starts_.clear();
    stuck_ships_.clear();
    current_time_ = 0.0;

    if (!network_.loadFromFile(params_.network_file)) {
        throw std::runtime_error("Failed to load network from: " + params_.network_file);
    }
    if (params_.suez_daily_capacity > 0) network_.setPassDailyCapacity("suez_1", params_.suez_daily_capacity);
    if (boost::num_vertices(network_.getGraph()) == 0) {
        throw std::runtime_error("Network loaded successfully but contains 0 nodes. Cannot proceed.");
    }
    if (!network_.isFullyConnected()) {
        throw std::runtime_error(
            "Network is not fully connected! This is a fatal error. "
            "Ships cannot be guaranteed to reach their destinations in a "
            "disconnected network. "
            "Please fix the network data file to ensure all nodes are reachable "
            "from each other.");
    }
    std::cout << "[INFO] Network is fully connected." << std::endl;
    emitInitializationProgress(progress_callback, 35, "Loaded network.");

    network_.clearShockWindows();
    for (const auto& closure : params_.closures) {
        if (closure.predictability == ShockPredictability::None) {
            continue;
        }
        try {
            auto edge_desc = network_.findEdgeByName(closure.edge_name);
            const auto& edge_data = network_.getGraph()[edge_desc];
            if (edge_data.type != EdgeType::Pass) {
                std::cerr << "Warning: Shock predictability configured for non-pass edge '" << closure.edge_name
                          << "'. Skipping." << std::endl;
                continue;
            }
            ShockWindow window{closure.time_of_disruption, closure.time_of_disruption + closure.length_of_disruption,
                               closure.predictability};
            network_.addShockWindowForEdge(closure.edge_name, window);
        } catch (const std::exception& e) {
            std::cerr << "Warning: Cannot register shock window for edge '" << closure.edge_name << "': " << e.what()
                      << std::endl;
        }
    }

    try {
        ScopedTimer timer("  load legend", params_.debug_logging);
        legend_ = LegendLoader::loadLegend(params_.legend_file);
        if (legend_.empty()) {
            std::cerr << "Warning: Legend file loaded but is empty: " << params_.legend_file << std::endl;
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to load legend from: " + params_.legend_file + " - " + e.what());
    }
    emitInitializationProgress(progress_callback, 45, "Loaded legend.");

    {
        ScopedTimer timer("  build legend mappings", params_.debug_logging);
        buildLegendMappings();
    }
    emitInitializationProgress(progress_callback, 60, "Built legend mappings.");

    {
        size_t mapped_ports = 0, total_ports = 0;
        const auto& g = network_.getGraph();
        for (auto v : boost::make_iterator_range(boost::vertices(g))) {
            if (g[v].type == NodeType::Port) {
                ++total_ports;
                if (v < network_to_legend_id_map_.size() && network_to_legend_id_map_[v] != -1) ++mapped_ports;
            }
        }
        std::cout << "[INFO] Legend mapping coverage: " << mapped_ports << "/" << total_ports << " ports mapped ("
                  << std::fixed << std::setprecision(2) << (total_ports ? (100.0 * mapped_ports / total_ports) : 100.0)
                  << "%)." << std::endl;
    }

    markov_models_.clear();
    for (const auto& st_config : params_.ship_types_config) {
        auto mm = std::make_unique<MarkovModel>(rng_);
        mm->setLoadProfilingEnabled(params_.profile_markov_loading);
        mm->setCacheLoggingEnabled(params_.markov_cache_logging);
        mm->setBinaryCacheEnabled(params_.markov_binary_cache);
        mm->setCacheDirectory(params_.markov_cache_dir);
        if (!mm->loadFromFile(st_config.markov_file_path)) {
            throw std::runtime_error("Failed to load Markov model from: " + st_config.markov_file_path);
        }
        markov_models_[st_config.type] = std::move(mm);
    }
    emitInitializationProgress(progress_callback, 80, "Loaded Markov models.");

    if (!legend_to_network_id_map_.empty() && legend_to_network_id_map_.size() > MarkovModel::MAX_STATES) {
        std::cerr << "Warning: Maximum legend index (" << legend_to_network_id_map_.size() - 1
                  << ") exceeds Markov model's max states (" << MarkovModel::MAX_STATES
                  << "). Behavior might be undefined for higher indices." << std::endl;
    }

    network_.setDefaultServiceShape(params_.service_time_shape_k);
    emitInitializationProgress(progress_callback, 85, "Prepared initialization caches.");
}

void Simulation::initializeShipsRandom(const InitializationProgressCallback& progress_callback) {
    ScopedTimer timer_main("Simulation::initializeShipsRandom", params_.debug_logging);
    ships_.clear();
    emitInitializationProgress(progress_callback, 86, "Preparing ship initialization.");
    emitInitializationProgress(progress_callback, 88, "Prepared Markov-consistent starts.");

    int ship_id_counter = 0;
    int total_ships = 0;
    for (const auto& st_config : params_.ship_types_config) {
        total_ships += st_config.count;
    }
    const double warmup_period = 30.0;
    std::uniform_real_distribution<double> start_time_dist(1.0, warmup_period);

    {
        ScopedTimer timer("  create ships", params_.debug_logging);
        const int update_batch = std::max(100, total_ships / 100);
        int next_update_at = update_batch;
        for (const auto& st_config : params_.ship_types_config) {
            ShipType ship_type = st_config.type;
            auto mm_it = markov_models_.find(st_config.type);
            if (mm_it == markov_models_.end() || !mm_it->second) {
                throw std::runtime_error("Markov model missing for ship type during initialization.");
            }
            MarkovModel& current_mm = *mm_it->second;
            if (st_config.count <= 0) {
                continue;
            }

            struct InitialCandidate {
                int older_legend_id;
                int newer_legend_id;
                int start_network_id;
                int destination_network_id;
                double weight;
            };

            std::vector<InitialCandidate> initial_candidates;
            std::vector<double> initial_weights;
            for (const auto& [key, stationary_weight] : current_mm.getInitialHistoryDistribution()) {
                auto transition_it = current_mm.getTable().find(key);
                if (transition_it == current_mm.getTable().end()) {
                    continue;
                }
                const int newer_legend_id = key.second;
                if (newer_legend_id < 0 || static_cast<size_t>(newer_legend_id) >= legend_to_network_id_map_.size()) {
                    continue;
                }
                const int start_port = legend_to_network_id_map_[newer_legend_id];
                if (start_port < 0 || !network_.isPortServiceValidForShipType(start_port, ship_type)) {
                    continue;
                }
                for (const auto& [dest_legend_id, weight] : transition_it->second) {
                    if (dest_legend_id < 0 || static_cast<size_t>(dest_legend_id) >= legend_to_network_id_map_.size()) {
                        continue;
                    }
                    const int dest_port = legend_to_network_id_map_[dest_legend_id];
                    if (dest_port < 0 || dest_port == start_port ||
                        !network_.isPortServiceValidForShipType(dest_port, ship_type)) {
                        continue;
                    }
                    initial_candidates.push_back(
                        {key.first, key.second, start_port, dest_port, stationary_weight * weight});
                    initial_weights.push_back(stationary_weight * weight);
                }
            }
            if (initial_candidates.empty()) {
                throw std::runtime_error("No valid Markov-mapped initialization candidates for ship type " +
                                         shipTypeToString(ship_type));
            }
            std::discrete_distribution<size_t> initial_candidate_dist(initial_weights.begin(), initial_weights.end());
            for (int i = 0; i < st_config.count; ++i) {
                double ship_start_time = start_time_dist(rng_);
                HistoryLog initial_history;
                int start_network_id = -1;
                int dest_network_id = -1;
                for (int attempt = 0; attempt < 64 && dest_network_id == -1; ++attempt) {
                    const auto& candidate = initial_candidates[initial_candidate_dist(rng_)];
                    int last_port = candidate.start_network_id;
                    HistoryLog candidate_history;
                    candidate_history.add(0.0, candidate.older_legend_id,
                                          legend_index_to_name(candidate.older_legend_id));
                    candidate_history.add(1.0, candidate.newer_legend_id,
                                          legend_index_to_name(candidate.newer_legend_id));
                    auto path = network_.astar(last_port, candidate.destination_network_id, 0.0, ship_type);
                    if (path.empty()) continue;
                    start_network_id = last_port;
                    double total = 0.0;
                    for (auto edge : path) total += network_.getTravelTime(edge, ship_type);
                    std::uniform_real_distribution<double> pos_dist(0.0, total);
                    double pos = pos_dist(rng_), seen = 0.0;
                    for (auto edge : path) {
                        auto source = boost::source(edge, network_.getGraph());
                        auto target = boost::target(edge, network_.getGraph());
                        auto next = (source == static_cast<GraphNetwork::vertex_descriptor>(start_network_id)) ? target
                                                                                                               : source;
                        const double travel_time = network_.getTravelTime(edge, ship_type);
                        if (pos <= seen + travel_time) break;
                        seen += travel_time;
                        start_network_id = static_cast<int>(next);
                    }
                    dest_network_id = candidate.destination_network_id;
                    initial_history = candidate_history;
                }
                if (dest_network_id == -1) {
                    std::cerr << "[FATAL] Failed to find a valid network-mapped "
                                 "destination for ship "
                              << i << std::endl;
                    throw std::runtime_error("Failed to find a valid network-mapped destination for ship " +
                                             std::to_string(i));
                }
                auto ship = std::make_unique<Ship>(ship_id_counter, ship_type, start_network_id, dest_network_id,
                                                   network_, &current_mm, rng_);
                ship_id_counter++;
                ship->getHistoryInternal() = initial_history;
                if (params_.port_mode) {
                    ship->getHistoryInternal().setPortMode(true);
                }

                if (params_.verbose) {
                    std::cout << "Ship " << ship->getID() << " initialized at '" << network_.idToName(start_network_id)
                              << "' toward '" << network_.idToName(dest_network_id) << "'" << std::endl;
                }

                if (static_cast<GraphNetwork::vertex_descriptor>(start_network_id) ==
                    static_cast<GraphNetwork::vertex_descriptor>(dest_network_id)) {
                    scheduleIdleEvent(0.0, ship.get(), start_network_id, ship_type);
                    ships_.push_back(std::move(ship));
                    continue;
                }
                MovementOutcome outcome = ship->handleMovement(ship_start_time);
                if (outcome.result == MovementResult::Error) {
                    std::cerr << "[FATAL] Initial movement calculation failed for ship " << i << std::endl;
                    throw std::runtime_error("Initial movement calculation failed for ship " + std::to_string(i));
                }
                event_queue_->push(Event(ship_start_time + outcome.delay, ship.get(), EventType::SHIP_MOVING));
                ships_.push_back(std::move(ship));

                if (total_ships > 0 && (ship_id_counter >= next_update_at || ship_id_counter == total_ships)) {
                    int percent = 88 + static_cast<int>((12.0 * ship_id_counter) / total_ships);
                    emitInitializationProgress(
                        progress_callback, percent,
                        "Created " + std::to_string(ship_id_counter) + "/" + std::to_string(total_ships) + " ships.");
                    while (ship_id_counter >= next_update_at) {
                        next_update_at += update_batch;
                    }
                }
            }
        }
    }

    build_ship_id_map();
    emitInitializationProgress(progress_callback, 100,
                               "Initialization complete. " + std::to_string(ships_.size()) + " ships created.");
    std::cout << "Initialization complete. " << ships_.size() << " ships created." << std::endl;
}

void Simulation::initialize(const InitializationProgressCallback& progress_callback) {
    initializeBase(progress_callback);
    initializeShipsRandom(progress_callback);
}

void Simulation::initializeFromWarmStart(std::istream &input, const InitializationProgressCallback &progress_callback,
                                         std::optional<unsigned int> reseed) {
    initializeBase(progress_callback);
    WarmStartSerializer::read(*this, input, reseed);
    emitInitializationProgress(progress_callback, 100, "Full simulation checkpoint restored at scenario day 0.");
    }

void Simulation::writeWarmStart(std::ostream &output) const { WarmStartSerializer::write(*this, output); }

void Simulation::scheduleClosuresFromTime(double start_time) {
    for (const auto& closure : params_.closures) {
        try {
            auto edge_desc = network_.findEdgeByName(closure.edge_name);
            int old_capacity = network_.getGraph()[edge_desc].max_passing_at_once;
            double end_time = closure.time_of_disruption + closure.length_of_disruption;

            auto cap_change_closure = std::make_shared<CapacityChange>(
                CapacityChange{closure.edge_name, closure.new_capacity, closure.predictability});
            auto cap_change_reopen = std::make_shared<CapacityChange>(
                CapacityChange{closure.edge_name, old_capacity, closure.predictability});

            if (closure.time_of_disruption > start_time) {
                event_queue_->push(
                    Event(closure.time_of_disruption, cap_change_closure, EventType::CHANGE_MAX_CAPACITY));
            }
            if (end_time > start_time) {
                event_queue_->push(Event(end_time, cap_change_reopen, EventType::CHANGE_MAX_CAPACITY));
            }
        } catch (const std::runtime_error& e) {
            std::cerr << "Warning: Cannot schedule closure for non-existent edge '" << closure.edge_name << "'. "
                      << e.what() << std::endl;
        }
    }
}

void Simulation::scheduleDisruptionsFromTime(double start_time) {
    for (const auto& disruption : params_.disruptions) {
        int network_port_id = -1;
        int legend_id = -1;
        try {
            network_port_id = network_.nameToID(disruption.port_name);
            legend_id = getLegendIdFromNetworkId(network_port_id);
            if (legend_id == -1) {
                std::cerr << "Warning: Cannot schedule disruption for port '" << disruption.port_name
                          << "' because it has no corresponding legend entry needed "
                             "for Markov updates."
                          << std::endl;
                continue;
            }
            if (static_cast<size_t>(legend_id) >= MarkovModel::MAX_STATES) {
                std::cerr << "Warning: Cannot schedule disruption for port '" << disruption.port_name
                          << "' (Legend ID: " << legend_id << ") because its index exceeds Markov model capacity ("
                          << MarkovModel::MAX_STATES << ")." << std::endl;
                continue;
            }

            const double closing_probability =
                disruption.sampling_probability < 0.0 ? -1.0 : disruption.sampling_probability;
            const double restoring_probability = 0.0;

            double end_time = disruption.time_of_disruption + disruption.length_of_disruption;
            auto closing = std::make_shared<PortSamplingChange>(
                PortSamplingChange{disruption.port_name, closing_probability, disruption.delta_port_service_change});
            if (disruption.time_of_disruption > start_time) {
                event_queue_->push(Event(disruption.time_of_disruption, closing, EventType::PORT_SAMPLING));
            }

            auto restoring = std::make_shared<PortSamplingChange>(PortSamplingChange{
                disruption.port_name, restoring_probability, -1 * disruption.delta_port_service_change});
            if (end_time > start_time) {
                event_queue_->push(Event(end_time, restoring, EventType::PORT_SAMPLING));
            }

        } catch (const std::runtime_error& e) {
            std::cerr << "Warning: Cannot schedule disruption for port '" << disruption.port_name
                      << "'. Reason: " << e.what() << std::endl;
        } catch (const std::out_of_range& e) {
            std::cerr << "Warning: Cannot schedule disruption for port '" << disruption.port_name
                      << "'. Reason: " << e.what() << std::endl;
        }
    }
}

double Simulation::sampleGamma(std::mt19937& rng, double mean, double shape) const {
    if (mean <= 0.0) {
        return 0.0;
    }
    if (shape <= 0.0) {
        shape = 1.0;
    }
    double theta = mean / shape;
    std::gamma_distribution<double> dist(shape, theta);
    return dist(rng);
}

void Simulation::scheduleIdleEvent(double timestamp, Ship* ship, GraphNetwork::vertex_descriptor node, ShipType type) {
    const std::string& node_name = network_.idToName(node);
    if (!network_.isPortIdleValidForShipType(node, type)) {
        const std::string reason = network_.getInvalidPortIdleReason(node, type);
        throw std::runtime_error("Ship " + std::to_string(ship->getID()) + " (" + shipTypeToString(type) +
                                 ") attempted to idle at forbidden port '" + node_name + "' with invalid " + reason +
                                 " data.");
    }
    double idle_mean = network_.getIdleTimeForShipType(node, type);
    double idle_shape = params_.idle_time_shape_k;
    double idle_duration = sampleGamma(rng_, idle_mean, idle_shape);
    ship->recordEvent(timestamp, -1, node_name + "_idle_start");
    event_queue_->push(Event(timestamp + idle_duration, ship, EventType::SHIP_IDLE_COMPLETE));
}

void Simulation::requestTrajectoryRecomputeForAllShips(double timestamp) {
    for (auto& ship_ptr : ships_) {
        Ship* ship = ship_ptr.get();
        if (!ship) continue;
        ship->requestTrajectoryRecompute();
        if (!ship->isPathEmpty()) continue;
        if (ship->getCurrentPassEdge().has_value() || ship->getCurrentPortQueueInternal().has_value()) continue;
        if (ship->getCurrentNode() == ship->getDestination()) continue;
        removeExistingShipEvents(ship);
        scheduleShipMovementRetry(ship, timestamp);
    }
}

void Simulation::recalculateAvailableShipTrajectories(double timestamp) {
    for (auto& ship_ptr : ships_) {
        Ship* ship = ship_ptr.get();
        if (!ship) continue;
        if (ship->getCurrentPassEdge().has_value() || ship->getCurrentPortQueueInternal().has_value()) continue;
        ship->recalculatePath(timestamp);
    }
}

void Simulation::rescheduleShipsOnBlockedEdge(const std::string& edge_name, double timestamp) {
    GraphNetwork::edge_descriptor edge;
    try {
        edge = network_.findEdgeByName(edge_name);
    } catch (const std::runtime_error& e) {
        std::cerr << "Warning: Cannot reschedule ships on blocked edge '" << edge_name << "': " << e.what()
                  << std::endl;
        return;
    }

    for (auto& ship_ptr : ships_) {
        Ship* ship = ship_ptr.get();
        if (!ship || ship->getCurrentPassEdge() != edge) continue;
        const auto edge_desc = ship->getCurrentPassEdge().value();
        const auto edge_source = boost::source(edge_desc, network_.getGraph());
        const auto edge_target = boost::target(edge_desc, network_.getGraph());
        const auto current_node = ship->getCurrentNode();
        const auto origin_node = (current_node == edge_source) ? edge_target : edge_source;

        network_.dequeuePass(edge, ship->getID());
        ship->resetCurrentEdgePass();
        ship->setCurrentNodeInternal(origin_node);
        if (ship->getPathIndexInternal() > 0) {
            ship->setPathIndexInternal(ship->getPathIndexInternal() - 1);
        }
        scheduleShipMovementRetry(ship, timestamp);
    }
}

void Simulation::removeExistingShipEvents(Ship* ship) {
    event_queue_->removeIf([ship](const Event& event) {
        if (event.type == EventType::SHIP_MOVING || event.type == EventType::SHIP_RESCHEDULE ||
            event.type == EventType::SHIP_IDLE_COMPLETE || event.type == EventType::SHIP_PORT_SERVICE_START) {
            if (std::holds_alternative<Ship*>(event.data)) {
                Ship* event_ship = std::get<Ship*>(event.data);
                return event_ship == ship;
            }
        }
        return false;
    });
}

void Simulation::clearShipQueueState(Ship* ship) {
    if (!ship) return;
    if (ship->getCurrentPassEdge().has_value()) {
        network_.dequeuePass(ship->getCurrentPassEdge().value(), ship->getID());
        ship->resetCurrentEdgePass();
    }
    if (ship->getCurrentPortQueueInternal().has_value()) {
        network_.dequeuePort(ship->getCurrentPortQueueInternal().value(), ship->getType(), ship->getID());
        ship->setCurrentPortQueueInternal(std::nullopt);
    }
    ship->clearPendingPortCallInternal();
}

void Simulation::scheduleShipMovementRetry(Ship* ship, double timestamp) {
    constexpr double kRetryDelay = 1e-6;
    if (!ship) return;
    removeExistingShipEvents(ship);
    event_queue_->push(Event(timestamp + kRetryDelay, ship, EventType::SHIP_MOVING));
}

void Simulation::scheduleShipTowardDestination(Ship* ship, GraphNetwork::vertex_descriptor destination,
                                               double timestamp, const std::string& context) {
    if (!ship) return;
    ship->setDestinationAndRecalculate(destination, timestamp);
    MovementOutcome outcome = ship->handleMovement(timestamp);
    if (outcome.result == MovementResult::Error) {
        removeExistingShipEvents(ship);
        std::cerr << "Route unavailable for ship " << ship->getID() << " " << context
                  << " and setting new destination at time " << timestamp << ". Waiting for a network change."
                  << std::endl;
        return;
    }
    event_queue_->push(Event(timestamp + outcome.delay, ship, EventType::SHIP_MOVING));
}

bool Simulation::handleCurrentPortDestination(Ship* ship, double timestamp,
                                              GraphNetwork::vertex_descriptor current_node, MarkovModel* model,
                                              const std::string& context) {
    if (!ship) return false;
    if (network_.isPortIdleValidForShipType(current_node, ship->getType())) {
        scheduleIdleEvent(timestamp, ship, current_node, ship->getType());
        return true;
    }

    auto destination =
        sampleMappedDestination(ship->getType(), model, ship->getHistory(), static_cast<int>(current_node));
    if (!destination.has_value()) {
        const std::string reason = "cannot idle at current port '" + network_.idToName(current_node) +
                                   "' and failed to find a different valid destination " + context;
        recordStuckShip(ship, timestamp, reason);
        std::cerr << "Error: Ship " << ship->getID() << " " << reason << ". Ship cannot proceed." << std::endl;
        return false;
    }

    scheduleShipTowardDestination(ship, static_cast<GraphNetwork::vertex_descriptor>(destination->second), timestamp,
                                  context);
    return true;
}

void Simulation::handleSelectedDestination(Ship* ship, double timestamp, GraphNetwork::vertex_descriptor current_node,
                                           GraphNetwork::vertex_descriptor destination, MarkovModel* model,
                                           const std::string& context) {
    if (destination == current_node) {
        handleCurrentPortDestination(ship, timestamp, current_node, model, context);
        return;
    }
    scheduleShipTowardDestination(ship, destination, timestamp, context);
}

Ship* Simulation::extractShipEventPayload(const Event& e, const char* event_name) {
    if (!std::holds_alternative<Ship*>(e.data)) {
        std::cerr << "Error: " << event_name << " event payload is not Ship* at time " << e.timestamp << std::endl;
        return nullptr;
    }
    Ship* ship = std::get<Ship*>(e.data);
    if (!ship) {
        std::cerr << "Error: " << event_name << " event has null ship pointer at time " << e.timestamp << std::endl;
        return nullptr;
    }
    return ship;
}

bool Simulation::isReachableDestination(GraphNetwork::vertex_descriptor start,
                                        GraphNetwork::vertex_descriptor destination, ShipType type,
                                        double timestamp) const {
    if (start == destination) {
        return true;
    }
    const auto path = network_.astar(start, destination, timestamp, type);
    return !path.empty();
}

bool Simulation::tryResampleReachableDestination(Ship* ship, double timestamp) {
    if (!ship || !params_.resample_unreachable_destination) {
        return false;
    }
    auto mm_it = markov_models_.find(ship->getType());
    if (mm_it == markov_models_.end() || !mm_it->second) {
        throw std::runtime_error(
            "Markov model missing for ship type during "
            "unreachable-destination handling.");
    }

    constexpr int kMaxDestinationAttempts = 100;
    const auto current_node = ship->getCurrentNode();
    for (int attempt = 0; attempt < kMaxDestinationAttempts; ++attempt) {
        const int legend_index = mm_it->second->sampleNext(ship->getHistory());
        if (legend_index < 0 || static_cast<size_t>(legend_index) >= legend_to_network_id_map_.size()) {
            continue;
        }
        const int candidate_network_id = legend_to_network_id_map_[static_cast<size_t>(legend_index)];
        if (candidate_network_id < 0) {
            continue;
        }
        if (candidate_network_id == static_cast<int>(current_node)) {
            continue;
        }
        if (!isReachableDestination(current_node, static_cast<GraphNetwork::vertex_descriptor>(candidate_network_id),
                                    ship->getType(), timestamp)) {
            continue;
        }

        ship->setDestinationAndRecalculate(static_cast<GraphNetwork::vertex_descriptor>(candidate_network_id),
                                           timestamp);
        return true;
    }
    return false;
}

void Simulation::handleMovementOutcomeForEvent(Ship* ship, double timestamp, bool from_reschedule) {
    if (!ship) return;
    MovementOutcome outcome = ship->handleMovement(timestamp);
    if (outcome.result == MovementResult::Arrived) {
        handleShipServiceComplete(ship, timestamp);
    } else if (outcome.result == MovementResult::Moved) {
        event_queue_->push(Event(timestamp + outcome.delay, ship, EventType::SHIP_MOVING));
    } else if (outcome.result == MovementResult::Error) {
        removeExistingShipEvents(ship);
        if (tryResampleReachableDestination(ship, timestamp)) {
            outcome = ship->handleMovement(timestamp);
            if (outcome.result == MovementResult::Arrived) {
                handleShipServiceComplete(ship, timestamp);
            } else if (outcome.result == MovementResult::Moved) {
                event_queue_->push(Event(timestamp + outcome.delay, ship, EventType::SHIP_MOVING));
            } else {
                std::cerr << "Warning: Ship " << ship->getID()
                          << " found a replacement destination but still could not "
                             "move at time "
                          << timestamp << ". Waiting for a network change." << std::endl;
            }
            return;
        }
        if (from_reschedule) {
            std::cerr << "Warning: Reschedule still failed for ship " << ship->getID() << " at time " << timestamp
                      << ". Rescheduling again." << std::endl;
        }
        std::cerr << "Warning: Ship " << ship->getID() << " has no reachable path at time " << timestamp
                  << ". Waiting for a network change." << std::endl;
    }
}

void Simulation::resetShipDestinations(int network_port_id, double timestamp) {
    for (auto& ship_ptr : ships_) {
        Ship* ship = ship_ptr.get();
        if (!ship || static_cast<int>(ship->getDestination()) != network_port_id) continue;

        auto mm_it = markov_models_.find(ship->getType());
        if (mm_it == markov_models_.end() || !mm_it->second) {
            std::cerr << "Warning: Cannot reset destination for ship " << ship->getID()
                      << " because its Markov model is missing." << std::endl;
            continue;
        }

        auto destination =
            sampleMappedDestination(ship->getType(), mm_it->second.get(), ship->getHistory(), network_port_id);
        if (!destination.has_value()) {
            std::cerr << "Warning: Cannot reset destination for ship " << ship->getID()
                      << " because no alternate destination is available." << std::endl;
            continue;
        }

        clearShipQueueState(ship);
        removeExistingShipEvents(ship);
        handleSelectedDestination(ship, timestamp, ship->getCurrentNode(),
                                  static_cast<GraphNetwork::vertex_descriptor>(destination->second),
                                  mm_it->second.get(), "after port sampling change");
    }
}

void Simulation::recordShipPortArrival(Ship* ship, double timestamp) {
    if (!ship) {
        return;
    }
    int current_node_network_id = ship->getCurrentNode();
    int old_legend_index = getLegendIdFromNetworkId(current_node_network_id);
    const std::string& port_name = network_.idToName(current_node_network_id);

    if (params_.port_mode) {
        port_arrivals_.record(current_node_network_id, ship->getType(), timestamp);
    }

    if (old_legend_index == -1) {
        std::cerr << "Warning: Ship " << ship->getID() << " arrived at network node " << current_node_network_id
                  << " ('" << port_name
                  << "') which has no legend mapping. History log might be "
                     "incomplete, and Markov sampling might fail."
                  << std::endl;
    }
}

void Simulation::handleShipServiceStart(Ship* ship, double timestamp) {
    if (!ship) {
        return;
    }
    auto pending = ship->getPendingPortCallInternal();
    if (!pending.has_value() || pending->arrival_recorded) {
        return;
    }
    if (params_.port_arrival_count_mode != PortArrivalCountMode::All) {
    recordShipPortArrival(ship, timestamp);
    }
    pending->arrival_recorded = true;
    ship->setPendingPortCallInternal(pending);
}

void Simulation::handleShipServiceComplete(Ship* ship, double timestamp) {
    if (!ship) {
        return;
    }
    auto pending = ship->getPendingPortCallInternal();
    if (params_.port_arrival_count_mode == PortArrivalCountMode::ServiceStart && pending.has_value() &&
        !pending->arrival_recorded) {
        handleShipServiceStart(ship, pending->service_start_timestamp);
        pending = ship->getPendingPortCallInternal();
    }
    if (params_.port_arrival_count_mode == PortArrivalCountMode::ServiceEnd ||
        params_.port_arrival_count_mode == PortArrivalCountMode::All) {
        recordShipPortArrival(ship, timestamp);
    }
    if (params_.port_mode && params_.port_arrival_count_mode == PortArrivalCountMode::All) {
        if (pending.has_value()) {
            physical_arrivals_.record(pending->port, ship->getType(), pending->port_reach_timestamp);
            service_starts_.record(pending->port, ship->getType(), pending->service_start_timestamp);
            pending->timings_recorded = true;
            ship->setPendingPortCallInternal(pending);
        } else {
            physical_arrivals_.record(ship->getCurrentNode(), ship->getType(), timestamp);
        }
    }

    int current_node_network_id = ship->getCurrentNode();
    int old_legend_index = getLegendIdFromNetworkId(current_node_network_id);
    const std::string& port_name = network_.idToName(current_node_network_id);
    if (old_legend_index != -1) {
        ship->recordEvent(timestamp, old_legend_index, port_name + "_depart");
        if (params_.port_mode) {
            ship->getHistoryInternal().maybeTrim(4);
        }
    }

    auto mm_it = markov_models_.find(ship->getType());
    if (mm_it == markov_models_.end() || !mm_it->second) {
        throw std::runtime_error("Markov model missing for ship type during service completion.");
    }
    auto destination = sampleMappedDestination(ship->getType(), mm_it->second.get(), ship->getHistory(), -1);
    if (!destination.has_value()) {
        recordStuckShip(ship, timestamp,
                        "failed to find a valid network-mapped destination after "
                        "completing service at '" +
                            port_name + "'");
        std::cerr << "Error: Ship " << ship->getID()
                  << " failed to find a valid network-mapped destination after "
                     "completing service at '"
                  << port_name << "' (Network ID: " << current_node_network_id << ", Legend Index: " << old_legend_index
                  << "). Ship cannot proceed." << std::endl;
        ship->clearPendingPortCallInternal();
        return;
    }

    int new_dest_network_id = destination->second;

    handleSelectedDestination(ship, timestamp, static_cast<GraphNetwork::vertex_descriptor>(current_node_network_id),
                              static_cast<GraphNetwork::vertex_descriptor>(new_dest_network_id), mm_it->second.get(),
                              "after arrival at '" + port_name + "'");
}

void Simulation::handleShipIdleComplete(Ship* ship, double timestamp) {
    int current_node_network_id = ship->getCurrentNode();
    const std::string& node_name = network_.idToName(current_node_network_id);

    int legend_id = getLegendIdFromNetworkId(current_node_network_id);
    if (legend_id != -1) {
        ship->recordEvent(timestamp, legend_id, node_name + "_idle_end");
        if (params_.port_mode) {
            ship->getHistoryInternal().maybeTrim(4);
        }
    } else {
        std::cerr << "Warning: Ship " << ship->getID() << " idle complete at node '" << node_name
                  << "' with no legend mapping; idle event not recorded." << std::endl;
    }
    auto mm_it = markov_models_.find(ship->getType());
    if (mm_it == markov_models_.end() || !mm_it->second) {
        throw std::runtime_error("Markov model missing for ship type during idle completion.");
    }
    auto destination = sampleMappedDestination(ship->getType(), mm_it->second.get(), ship->getHistory(), -1);
    if (!destination.has_value()) {
        recordStuckShip(ship, timestamp,
                        "failed to find a valid network-mapped destination after "
                        "idle complete at '" +
                            node_name + "'");
        std::cerr << "Error: Ship " << ship->getID()
                  << " failed to find a valid network-mapped destination after "
                     "idle complete at '"
                  << node_name << "' (Network ID: " << current_node_network_id << "). Ship cannot proceed."
                  << std::endl;
        return;
    }

    int new_dest_network_id = destination->second;
    handleSelectedDestination(ship, timestamp, static_cast<GraphNetwork::vertex_descriptor>(current_node_network_id),
                              static_cast<GraphNetwork::vertex_descriptor>(new_dest_network_id), mm_it->second.get(),
                              "after idle complete at '" + node_name + "'");
}

void Simulation::dispatchEvent(const Event& e) {
    if (e.type == EventType::SHIP_MOVING) {
        Ship *ship = extractShipEventPayload(e, "SHIP_MOVING");
        if (!ship) return;
        handleMovementOutcomeForEvent(ship, e.timestamp, false);
    } else if (e.type == EventType::SHIP_PORT_SERVICE_START) {
        Ship *ship = extractShipEventPayload(e, "SHIP_PORT_SERVICE_START");
        if (!ship) return;
        handleShipServiceStart(ship, e.timestamp);
    } else if (e.type == EventType::SHIP_IDLE_COMPLETE) {
        Ship *ship = extractShipEventPayload(e, "SHIP_IDLE_COMPLETE");
        if (!ship) return;
        handleShipIdleComplete(ship, e.timestamp);
    }

    else if (e.type == EventType::SHIP_RESCHEDULE) {
        Ship *ship = extractShipEventPayload(e, "SHIP_RESCHEDULE");
        if (!ship) return;
        handleMovementOutcomeForEvent(ship, e.timestamp, true);
    }

    else if (e.type == EventType::CHANGE_MAX_CAPACITY) {
        if (!std::holds_alternative<std::shared_ptr<CapacityChange>>(e.data)) {
            std::cerr << "Error: CHANGE_MAX_CAPACITY event payload is not "
                         "shared_ptr<CapacityChange> at time "
                      << e.timestamp << std::endl;
            return;
        }
        auto change = std::get<std::shared_ptr<CapacityChange>>(e.data);
        if (!change) {
            std::cerr << "Error: CHANGE_MAX_CAPACITY event has null payload pointer "
                         "at time "
                      << e.timestamp << std::endl;
            return;
        }
        std::cout << "--- Event: Capacity Change for '" << change->edge_name << "' to capacity " << change->new_capacity
                  << " at time " << e.timestamp << " ---" << std::endl;
        network_.changeEdgeCapacity(change->edge_name, change->new_capacity);
        requestTrajectoryRecomputeForAllShips(e.timestamp);
        if (change->new_capacity == 0) {
            rescheduleShipsOnBlockedEdge(change->edge_name, e.timestamp);
        }

    } else if (e.type == EventType::PORT_CLOSURE) {
        throw std::runtime_error("Error: PORT_CLOSURE event not implemented");
    } else if (e.type == EventType::PORT_SAMPLING) {
        auto sampling_change = std::get<std::shared_ptr<PortSamplingChange>>(e.data);
        int network_port_id = -1;
        int legend_id = -1;
        network_port_id = network_.nameToID(sampling_change->port_name);
        legend_id = getLegendIdFromNetworkId(network_port_id);
        if (legend_id == -1 || network_port_id == -1) {
            throw std::runtime_error("Error processing PORT_SAMPLING event: Port '" + sampling_change->port_name +
                                     "' has no legend mapping.");
        }

        if (sampling_change->delta_port_service_change != 0) {
            network_.adjustPortServiceTimes(network_port_id, sampling_change->delta_port_service_change);
            std::cout << "Applied port service time delta " << sampling_change->delta_port_service_change
                      << " to port '" << sampling_change->port_name << "' at time " << e.timestamp << std::endl;
        }

        if (sampling_change->new_probability < 0.0) {
            std::cout << "Closing node with legend ID " << legend_id << " at time " << e.timestamp << std::endl;
            closeNode(legend_id, e.timestamp);
            resetShipDestinations(network_port_id, e.timestamp);
            recalculateAvailableShipTrajectories(e.timestamp);
        } else if (sampling_change->new_probability > 1.0) {
            std::cout << "Restoring node with legend ID " << legend_id << " to original state at time " << e.timestamp
                      << std::endl;
            reopenNode(legend_id, e.timestamp);
        } else {
            std::cout << "Setting resample probability for legend " << legend_id << " to "
                      << sampling_change->new_probability << " at time " << e.timestamp << std::endl;
            setNodeResampleProbability(legend_id, sampling_change->new_probability, e.timestamp);
            if (sampling_change->new_probability > 0.5) {
                resetShipDestinations(network_port_id, e.timestamp);
                recalculateAvailableShipTrajectories(e.timestamp);
            }
        }

        requestTrajectoryRecomputeForAllShips(e.timestamp);
    }
    else {
        std::cerr << "Warning: Unknown or unhandled event type encountered: " << static_cast<int>(e.type) << " at time "
                  << e.timestamp << std::endl;
    }
}

void Simulation::build_ship_id_map() {
    ship_id_map_.clear();
    ship_id_map_.reserve(ships_.size());
    for (const auto& ship_ptr : ships_) {
        if (ship_ptr) {
            if (ship_id_map_.count(ship_ptr->getID())) {
                std::cerr << "Error: Duplicate ship ID " << ship_ptr->getID() << " detected while building ship ID map."
                          << std::endl;
            } else {
                ship_id_map_[ship_ptr->getID()] = ship_ptr.get();
            }
        }
    }
}

int Simulation::run(double endtime, const ProgressCallback& progress_callback) {
    if (current_time_ == 0.0) {
        scheduleDisruptionsFromTime(0.0);
        scheduleClosuresFromTime(0.0);
    }
    int last_percent = -1;
    double start_time = event_queue_->empty() ? 0.0 : event_queue_->top().timestamp;
    double total_duration = endtime - start_time;
    if (total_duration <= 0) {
        std::cerr << "Warning: Simulation end time (" << endtime << ") is not after the current start time ("
                  << start_time << "). Loop might not execute." << std::endl;
    }

    while (!event_queue_->empty()) {
        const Event& next_event_ref = event_queue_->top();

        if (next_event_ref.timestamp > endtime) {
            break;
        }

        double current_time_for_progress = next_event_ref.timestamp;
        double elapsed_time = current_time_for_progress - start_time;
        double progress = (total_duration > 1e-9) ? (elapsed_time / total_duration)
                                                  : 1.0;
        int percent = static_cast<int>(progress * 100.0);
        percent = std::max(0, std::min(100, percent));

        if (percent > last_percent) {
            if (params_.show_progress) {
                std::cerr << "\r[";
                int TICS = 50;
                int filled_tics = static_cast<int>(static_cast<double>(percent) / 100.0 * TICS);
                for (int k = 0; k < TICS; ++k) {
                    std::cerr << (k < filled_tics ? "=" : " ");
                }
                std::cerr << "] " << percent << "% (T=" << std::fixed << std::setprecision(2)
                          << current_time_for_progress << ")";
                std::cerr.flush();
            }
            if (progress_callback) {
                progress_callback(percent, current_time_for_progress);
            }
            last_percent = percent;
        }

        Event current_event = event_queue_->pop();
        dispatchEvent(current_event);
    }

    if (last_percent < 100) {
        double final_time = endtime;
        if (total_duration > 1e-9) {

            if (params_.show_progress) {
                std::cerr << "\r[";
                int TICS = 50;
                for (int k = 0; k < TICS; ++k) std::cerr << "=";
                std::cerr << "] 100% (T=" << std::fixed << std::setprecision(2) << final_time << ")";
                std::cerr.flush();
            }
            if (progress_callback) {
                progress_callback(100, final_time);
            }
        }
    }

    double final_sim_time = endtime;
    current_time_ = final_sim_time;
    if (params_.show_progress) {
        std::cerr << "\r[";
        int TICS = 50;
        for (int k = 0; k < TICS; ++k) std::cerr << "=";
        std::cerr << "] 100% (T=" << std::fixed << std::setprecision(2) << final_sim_time << ")" << std::endl;
    }

    if (params_.verbose) {
        if (params_.port_mode) {
            std::cout << renderPortArrivals(params_.final_ship_history_cutoff_time);
        } else {
            std::cout << renderShipHistory(params_.final_ship_history_cutoff_time);
        }
    }

    return 0;
}

void Simulation::closeNode(int legend_id, double timestamp) {
    (void)timestamp;
    if (legend_id < 0 || static_cast<size_t>(legend_id) >= legend_to_network_id_map_.size()) {
        std::cerr << "Error: Legend ID " << legend_id << " is out of range. Cannot close node." << std::endl;
        return;
    }

    int network_id = legend_to_network_id_map_[legend_id];
    if (network_id == -1) {
        std::cerr << "Error: Legend ID " << legend_id << " has no network mapping. Cannot close node." << std::endl;
        return;
    }

    for (auto& [ship_type, markov_model] : markov_models_) {
        markov_model->closeNode(legend_id);
    }

    std::cout << "Closed node with legend ID " << legend_id << " (network ID " << network_id
              << ", node: " << network_.idToName(network_id) << ")" << std::endl;
}

void Simulation::reopenNode(int legend_id, double timestamp) {
    (void)timestamp;
    if (legend_id < 0 || static_cast<size_t>(legend_id) >= legend_to_network_id_map_.size()) {
        std::cerr << "Error: Legend ID " << legend_id << " is out of range. Cannot reopen node." << std::endl;
        return;
    }

    int network_id = legend_to_network_id_map_[legend_id];
    if (network_id == -1) {
        std::cerr << "Error: Legend ID " << legend_id << " has no network mapping. Cannot reopen node." << std::endl;
        return;
    }

    for (auto& [ship_type, markov_model] : markov_models_) {
        markov_model->reopenNode(legend_id);
    }

    std::cout << "Reopened node with legend ID " << legend_id << " (network ID " << network_id
              << ", node: " << network_.idToName(network_id) << ")" << std::endl;
}

void Simulation::setNodeResampleProbability(int legend_id, double probability, double timestamp) {
    (void)timestamp;
    if (legend_id < 0 || static_cast<size_t>(legend_id) >= legend_to_network_id_map_.size()) {
        std::cerr << "Error: Legend ID " << legend_id << " is out of range. Cannot set node resample probability."
                  << std::endl;
        return;
    }

    int network_id = legend_to_network_id_map_[legend_id];
    if (network_id == -1) {
        std::cerr << "Error: Legend ID " << legend_id
                  << " has no network mapping. Cannot set node resample probability." << std::endl;
        return;
    }

    for (auto& [ship_type, markov_model] : markov_models_) {
        markov_model->setResampleProbability(legend_id, probability);
    }

    std::cout << "Set resample probability for legend ID " << legend_id << " (network ID " << network_id
              << ", node: " << network_.idToName(network_id) << ") to " << probability << std::endl;
}
