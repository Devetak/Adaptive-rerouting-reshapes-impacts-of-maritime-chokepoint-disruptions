#include "MarkovModel.hpp"
#include <algorithm>
#include <boost/functional/hash.hpp>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <cstring>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <iostream>

namespace {
bool getSourceMetadata(const std::string& filename, std::uint64_t& size, std::int64_t& mtime) {
    std::error_code ec;
    const std::filesystem::path path(filename);
    size = std::filesystem::file_size(path, ec);
    if (ec) return false;
    const auto write_time = std::filesystem::last_write_time(path, ec);
    if (ec) return false;
    mtime = static_cast<std::int64_t>(write_time.time_since_epoch().count());
    return true;
}

std::string cacheDirectory(const std::string& override_directory) {
    std::filesystem::path directory;
    if (!override_directory.empty()) {
        directory = override_directory;
    } else if (const char* configured = std::getenv("XDG_CACHE_HOME"); configured && *configured) {
        directory = configured;
    } else {
        const char* home = std::getenv("HOME");
        if (!home || !*home) return {};
        directory = std::filesystem::path(home) / ".cache";
    }
    if (override_directory.empty()) directory /= "tides";
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec || !std::filesystem::is_directory(directory, ec) || ec) return {};
    return directory.string();
}

std::string sourceCacheKey(const std::string& filename) {
    std::error_code ec;
    auto path = std::filesystem::weakly_canonical(filename, ec);
    if (ec) {
        ec.clear();
        path = std::filesystem::absolute(filename, ec);
        if (ec) path = filename;
        path = path.lexically_normal();
    }
    const std::string value = path.string();
    std::uint64_t hash = 14695981039346656037ULL;
    for (unsigned char byte : value) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    std::ostringstream out;
    out << std::hex << hash;
    return out.str();
}
}

bool MarkovModel::loadFromFile(const std::string& filename) {
    const auto t_total_start = std::chrono::steady_clock::now();

    original_filename_ = filename;
    table_.clear();

    std::error_code ec;
    const std::filesystem::directory_entry file_entry(filename, ec);
    if (ec) {
        std::cerr << "[MarkovModel] Failed to stat file: " << ec.message() << std::endl;
        return false;
    }

    std::uint64_t source_size = 0;
    std::int64_t source_mtime = 0;
    if (!getSourceMetadata(filename, source_size, source_mtime)) return false;

    int order = 0;
    int state_count = 0;
    std::uint64_t transitions = 0;
    bool normalized = false;

    const std::string cache_path = getRawCacheFilename();
    if (binary_cache_enabled_ && !cache_path.empty()) {
        if (loadFromCache(cache_path, source_size, source_mtime, order, state_count,
                          transitions, normalized)) {
            if (cache_logging_) {
                std::cout << "[MarkovModel] Loaded " << transitions << " transitions from cache '" << cache_path << "'"
                          << std::endl;
            }
        } else if (cache_logging_) {
            std::cout << "[MarkovModel] Cache miss for '" << cache_path << "'" << std::endl;
        }
    }

    if (table_.empty()) {
        std::ifstream in(filename);
        if (!in) {
            std::cerr << "[MarkovModel] Failed to open file: " << filename << std::endl;
            return false;
        }

        in >> order >> state_count;
        if (cache_logging_) {
            std::cout << "[MarkovModel] Parsed header — order=" << order << ", states=" << state_count << std::endl;
        }
        if (order != 2 || state_count > MAX_STATES) {
            std::cerr << "[MarkovModel] Invalid order or state_count (order=" << order << ", states=" << state_count
                      << ")" << std::endl;
            return false;
        }

        if (state_count > 0) {
            table_.reserve(static_cast<size_t>(state_count));
        }

        std::string line;
        std::getline(in, line);

        const auto t_parse_start = std::chrono::steady_clock::now();
        int line_num = 1;
        while (std::getline(in, line)) {
            ++line_num;
            if (line.empty()) continue;

            const char* cstr = line.c_str();
            char* endptr = nullptr;

            long i = std::strtol(cstr, &endptr, 10);
            if (endptr == cstr) {
                if (cache_logging_) {
                    std::cout << "[MarkovModel] Skipping malformed line " << line_num << std::endl;
                }
                continue;
            }
            long j = std::strtol(endptr, &endptr, 10);
            long k = std::strtol(endptr, &endptr, 10);
            double value = std::strtod(endptr, &endptr);

            if (i < 0 || j < 0 || k < 0 || i >= state_count || j >= state_count || k >= state_count ||
                !std::isfinite(value)) {
                if (cache_logging_) {
                    std::cout << "[MarkovModel] Skipping invalid line " << line_num << std::endl;
                }
                continue;
            }

            StateKey key = {static_cast<int>(i), static_cast<int>(j)};
            table_[key].emplace_back(static_cast<int>(k), value);
            ++transitions;
        }

        if (cache_logging_) {
            auto parse_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_parse_start)
                    .count();
            std::cout << "[MarkovModel] Parsed " << transitions << " transitions in " << parse_ms << " ms" << std::endl;
        }

        normalize();
        pruneDanglingTransitions();
        normalized = true;

        if (binary_cache_enabled_ && !cache_path.empty()) {
            if (saveCache(cache_path, source_size, source_mtime, order, state_count,
                          normalized)) {
                if (cache_logging_) {
                    std::cout << "[MarkovModel] Saved binary cache to '" << cache_path << "'" << std::endl;
                }
            } else if (cache_logging_) {
                std::cout << "[MarkovModel] Failed to save binary cache to '" << cache_path << "'" << std::endl;
            }
        }
    }

    resample_probabilities_.assign(MAX_STATES, 0.0);
    initial_history_valid_ = false;

    if (normalized) {
        pruneDanglingTransitions();
    } else {
        normalize();
        pruneDanglingTransitions();
    }
    if (profile_loading_) {
        auto total_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_total_start)
                .count();
        std::cout << "[MarkovModel] loadFromFile total time: " << total_ms << " ms" << std::endl;
    }

    return true;
}

bool MarkovModel::loadFromCache(const std::string& cache_path, std::uint64_t source_size, std::int64_t source_mtime,
                                int& order_out, int& state_count_out, std::uint64_t& transitions_out,
                                bool& normalized_out) {
    std::ifstream cache(cache_path, std::ios::binary);
    if (!cache) {
        return false;
    }

    char magic[4];
    cache.read(magic, 4);
    if (!cache || magic[0] != 'M' || magic[1] != 'K' || magic[2] != 'B') {
        if (cache_logging_) {
            std::cout << "[MarkovModel] Cache magic mismatch" << std::endl;
        }
        return false;
    }
    const std::uint8_t version = static_cast<std::uint8_t>(magic[3]);
    if (version != 2) {
        if (cache_logging_) {
            std::cout << "[MarkovModel] Cache version mismatch (" << static_cast<int>(version) << ")" << std::endl;
        }
        return false;
    }

    std::uint64_t cached_size = 0;
    std::int64_t cached_mtime = 0;
    cache.read(reinterpret_cast<char*>(&cached_size), sizeof(cached_size));
    cache.read(reinterpret_cast<char*>(&cached_mtime), sizeof(cached_mtime));
    cache.read(reinterpret_cast<char*>(&order_out), sizeof(order_out));
    cache.read(reinterpret_cast<char*>(&state_count_out), sizeof(state_count_out));
    cache.read(reinterpret_cast<char*>(&transitions_out), sizeof(transitions_out));
    std::uint8_t normalized_flag = 0;
    cache.read(reinterpret_cast<char*>(&normalized_flag), sizeof(normalized_flag));
    if (!cache) {
        if (cache_logging_) {
            std::cout << "[MarkovModel] Cache metadata read failed" << std::endl;
        }
        return false;
    }

    if (state_count_out > MAX_STATES) {
        if (cache_logging_) {
            std::cout << "[MarkovModel] Cache state count exceeds MAX_STATES" << std::endl;
        }
        return false;
    }

    if (cached_size != source_size || cached_mtime != source_mtime) {
        if (cache_logging_) {
            std::cout << "[MarkovModel] Cache metadata mismatch (size/mtime)" << std::endl;
        }
        return false;
    }

    normalized_out = normalized_flag != 0;

    table_.clear();

    for (std::uint64_t idx = 0; idx < transitions_out; ++idx) {
        int i = 0, j = 0, k = 0;
        double value = 0.0;
        cache.read(reinterpret_cast<char*>(&i), sizeof(i));
        cache.read(reinterpret_cast<char*>(&j), sizeof(j));
        cache.read(reinterpret_cast<char*>(&k), sizeof(k));
        cache.read(reinterpret_cast<char*>(&value), sizeof(value));
        if (!cache) {
            if (cache_logging_) {
                std::cout << "[MarkovModel] Cache truncated" << std::endl;
            }
            table_.clear();
            return false;
        }
        StateKey key = {i, j};
        table_[key].emplace_back(k, value);
    }

    if (cache_logging_) {
        std::cout << "[MarkovModel] Cache load complete" << std::endl;
    }

    return true;
}

bool MarkovModel::saveCache(const std::string& cache_path, std::uint64_t source_size, std::int64_t source_mtime,
                            int order, int state_count, bool normalized) const {
    std::ofstream cache(cache_path, std::ios::binary | std::ios::trunc);
    if (!cache) {
        return false;
    }

    const char magic[4] = {'M', 'K', 'B', static_cast<char>(2)};
    cache.write(magic, 4);
    cache.write(reinterpret_cast<const char*>(&source_size), sizeof(source_size));
    cache.write(reinterpret_cast<const char*>(&source_mtime), sizeof(source_mtime));
    cache.write(reinterpret_cast<const char*>(&order), sizeof(order));
    cache.write(reinterpret_cast<const char*>(&state_count), sizeof(state_count));

    std::uint64_t total_transitions = 0;
    for (const auto& [key, transitions] : table_) {
        total_transitions += static_cast<std::uint64_t>(transitions.size());
    }
    cache.write(reinterpret_cast<const char*>(&total_transitions), sizeof(total_transitions));

    const std::uint8_t normalized_flag = normalized ? 1 : 0;
    cache.write(reinterpret_cast<const char*>(&normalized_flag), sizeof(normalized_flag));

    for (const auto& [key, transitions] : table_) {
        int i = key.first;
        int j = key.second;
        for (const auto& [k, value] : transitions) {
            cache.write(reinterpret_cast<const char*>(&i), sizeof(i));
            cache.write(reinterpret_cast<const char*>(&j), sizeof(j));
            cache.write(reinterpret_cast<const char*>(&k), sizeof(k));
            cache.write(reinterpret_cast<const char*>(&value), sizeof(value));
        }
    }

    if (!cache) {
        if (cache_logging_) {
            std::cout << "[MarkovModel] Failed to write cache" << std::endl;
        }
        return false;
    }

    return true;
}

void MarkovModel::normalize() {
    for (auto& [key, transitions] : table_) {
        double total = 0.0;
        for (const auto& t : transitions) {
            total += t.second;
        }
        if (total > 1e-10) {
            for (auto& t : transitions) {
                t.second /= total;
            }
        }
    }
    initial_history_valid_ = false;
}

void MarkovModel::pruneDanglingTransitions() {
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto it = table_.begin(); it != table_.end();) {
            auto& transitions = it->second;
            const int newer_state = it->first.second;
            transitions.erase(std::remove_if(transitions.begin(), transitions.end(),
                                             [&](const Transition& transition) {
                                                 return table_.find({newer_state, transition.first}) == table_.end();
                                             }),
                              transitions.end());
            if (transitions.empty()) {
                it = table_.erase(it);
                changed = true;
            } else {
                ++it;
            }
        }
    }
    normalize();
}

void MarkovModel::normalizeOptions(std::vector<std::pair<int, double>>& options) const {
    double total = 0.0;
    for (const auto& [_, prob] : options) {
        total += prob;
    }
    if (total > 1e-10) {
        for (auto& [_, prob] : options) {
            prob /= total;
        }
    }
}

int MarkovModel::sampleFromOptions(const std::vector<std::pair<int, double>>& options) const {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(rng_);
    double cumulative = 0.0;
    int sampled = options.back().first;
    for (const auto& [state, prob] : options) {
        cumulative += prob;
        if (r <= cumulative) {
            sampled = state;
            break;
        }
    }
    return sampled;
}

std::string MarkovModel::getCacheFilename() const {
    if (original_filename_.empty()) return {};
    const std::string directory = cacheDirectory(cache_directory_);
    if (directory.empty()) return {};
    return (std::filesystem::path(directory) / (sourceCacheKey(original_filename_) + ".steady_cache")).string();
}

bool MarkovModel::canUseStationaryCache() const {
    if (original_filename_.empty() || !binary_cache_enabled_) {
        return false;
    }
    for (double p : resample_probabilities_) {
        if (p != 0.0) return false;
    }
    return true;
}

bool MarkovModel::saveStationaryCache() const {
    if (!canUseStationaryCache() || initial_history_cache_.empty()) return false;

    std::uint64_t source_size = 0;
    std::int64_t source_mtime = 0;
    if (!getSourceMetadata(original_filename_, source_size, source_mtime)) {
        if (cache_logging_) {
            std::cout << "[MarkovModel] Failed to stat source for stationary cache" << std::endl;
        }
        return false;
    }

    const std::string cache_path = getCacheFilename();
    if (cache_path.empty()) return false;
    std::ofstream cache(cache_path, std::ios::binary | std::ios::trunc);
    if (!cache) {
        return false;
    }
    const char magic[4] = {'M', 'K', 'S', static_cast<char>(3)};
    const std::uint64_t pair_count = static_cast<std::uint64_t>(initial_history_cache_.size());
    cache.write(magic, 4);
    cache.write(reinterpret_cast<const char*>(&source_size), sizeof(source_size));
    cache.write(reinterpret_cast<const char*>(&source_mtime), sizeof(source_mtime));
    cache.write(reinterpret_cast<const char*>(&pair_count), sizeof(pair_count));
    for (const auto& [key, probability] : initial_history_cache_) {
        int first = key.first;
        int second = key.second;
        cache.write(reinterpret_cast<const char*>(&first), sizeof(first));
        cache.write(reinterpret_cast<const char*>(&second), sizeof(second));
        cache.write(reinterpret_cast<const char*>(&probability), sizeof(probability));
    }

    return static_cast<bool>(cache);
}

bool MarkovModel::loadStationaryCache() const {
    if (!canUseStationaryCache()) return false;

    std::uint64_t source_size = 0;
    std::int64_t source_mtime = 0;
    if (!getSourceMetadata(original_filename_, source_size, source_mtime)) return false;

    const std::string cache_path = getCacheFilename();
    if (cache_path.empty()) return false;
    std::ifstream cache(cache_path, std::ios::binary);
    if (!cache) return false;

    char magic[4];
    cache.read(magic, 4);
    if (!cache || magic[0] != 'M' || magic[1] != 'K' || magic[2] != 'S' || static_cast<std::uint8_t>(magic[3]) != 3) {
        if (cache_logging_) {
            std::cout << "[MarkovModel] Stationary cache magic/version mismatch" << std::endl;
        }
        return false;
    }

    std::uint64_t cached_size = 0;
    std::int64_t cached_mtime = 0;
    std::uint64_t pair_count = 0;
    cache.read(reinterpret_cast<char*>(&cached_size), sizeof(cached_size));
    cache.read(reinterpret_cast<char*>(&cached_mtime), sizeof(cached_mtime));
    cache.read(reinterpret_cast<char*>(&pair_count), sizeof(pair_count));
    if (!cache || cached_size != source_size || cached_mtime != source_mtime) {
        if (cache_logging_) {
            std::cout << "[MarkovModel] Stationary cache metadata mismatch" << std::endl;
        }
        return false;
    }

    std::vector<std::pair<StateKey, double>> loaded;
    loaded.reserve(static_cast<size_t>(pair_count));
    double total = 0.0;
    for (std::uint64_t idx = 0; idx < pair_count; ++idx) {
        int first = 0;
        int second = 0;
        double probability = 0.0;
        cache.read(reinterpret_cast<char*>(&first), sizeof(first));
        cache.read(reinterpret_cast<char*>(&second), sizeof(second));
        cache.read(reinterpret_cast<char*>(&probability), sizeof(probability));
        if (!cache || first < 0 || second < 0 || first >= MAX_STATES || second >= MAX_STATES ||
            !std::isfinite(probability) || probability < 0.0) {
            return false;
        }
        loaded.push_back({{first, second}, probability});
        total += probability;
    }
    if (std::abs(total - 1.0) > 1e-6) {
        if (cache_logging_) {
            std::cout << "[MarkovModel] Stationary cache probability sum mismatch" << std::endl;
        }
        return false;
    }

    initial_history_cache_ = std::move(loaded);
    std::vector<double> weights;
    weights.reserve(initial_history_cache_.size());
    for (const auto& entry : initial_history_cache_) weights.push_back(entry.second);
    initial_history_sampler_ = std::discrete_distribution<int>(weights.begin(), weights.end());
    initial_history_valid_ = true;
    return true;
}

std::vector<MarkovModel::Transition> MarkovModel::collectCurrentPortMarginalOptions(int newer_state) const {
    std::vector<Transition> fallback_options;
    for (const auto& [candidate_key, transitions] : table_) {
        if (candidate_key.second != newer_state) continue;
        for (const auto& [next_state, probability] : transitions) {
            if (table_.find({newer_state, next_state}) != table_.end()) {
                fallback_options.emplace_back(next_state, probability);
            }
        }
    }
    return fallback_options;
}

std::vector<MarkovModel::Transition> MarkovModel::collectOpenHistoryOptions(
    const std::vector<Transition>& options) const {
    std::vector<Transition> open_options;
    for (const auto& [next_state, probability] : options) {
        if (next_state >= 0 && next_state < MAX_STATES && resample_probabilities_[next_state] == 0.0) {
            open_options.emplace_back(next_state, probability);
        }
    }
    return open_options;
}

bool MarkovModel::shouldResampleNode(int node) const {
    if (node < 0 || node >= MAX_STATES) return false;
    const double probability = resample_probabilities_[node];
    if (probability <= 1e-12) return false;
    if (probability >= 1.0) return true;
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    return dist(rng_) < probability;
}

int MarkovModel::sampleFromHistoryOptions(std::vector<Transition> options, int newer_state) const {
    if (options.empty()) {
        throw std::runtime_error("MarkovModel missing order-2 transition for history state.");
    }

    normalizeOptions(options);
    const int sampled_node = sampleFromOptions(options);
    if (!shouldResampleNode(sampled_node)) {
        return sampled_node;
    }

    std::vector<Transition> replacement_options = collectOpenHistoryOptions(options);
    if (replacement_options.empty()) {
        replacement_options = collectOpenHistoryOptions(collectCurrentPortMarginalOptions(newer_state));
    }
    if (replacement_options.empty()) {
        std::cerr << "CRITICAL ERROR: No valid Markov-history destination found for ship after port disruption "
                     "resampling."
                  << std::endl;
        throw std::runtime_error(
            "No valid Markov-history destination found after resampling due to port disruption. Simulation cannot "
            "proceed.");
    }

    normalizeOptions(replacement_options);
    return sampleFromOptions(replacement_options);
}

std::vector<MarkovModel::Transition> MarkovModel::transitionOptionsForHistory(const HistoryLog& history) const {
    auto [older_state, newer_state] = history.recentValidStates();
    if (older_state < 0 || newer_state < 0) {
        throw std::runtime_error("MarkovModel requires two valid history states for order-2 sampling.");
    }

    StateKey key = {older_state, newer_state};
    auto it = table_.find(key);
    if (it != table_.end() && !it->second.empty()) {
        return it->second;
    }

    return collectCurrentPortMarginalOptions(newer_state);
}

int MarkovModel::sampleNext(const HistoryLog& history) {
    const int newer_state = history.recentValidStates().second;
    return sampleFromHistoryOptions(transitionOptionsForHistory(history), newer_state);
}

void MarkovModel::setResampleProbability(int node, double p) {
    if (node < 0 || node >= MAX_STATES) return;

    resample_probabilities_[node] = p;
    initial_history_valid_ = false;
}

void MarkovModel::closeNode(int node) {
    setResampleProbability(node, 1.0);
}

void MarkovModel::reopenNode(int node) {
    setResampleProbability(node, 0.0);
}

void MarkovModel::ensureInitialHistoryDistribution() const {
    if (!initial_history_valid_ && loadStationaryCache()) {
    }
    if (!initial_history_valid_) {
        std::unordered_map<StateKey, size_t, boost::hash<StateKey>> index;
        std::vector<StateKey> keys;
        for (const auto& [key, transitions] : table_) {
            if (!transitions.empty() && resample_probabilities_[key.first] == 0.0 &&
                resample_probabilities_[key.second] == 0.0) {
                index[key] = keys.size();
                keys.push_back(key);
            }
        }
        std::vector<std::vector<std::pair<size_t, double>>> indexed_transitions(keys.size());
        for (size_t n = 0; n < keys.size(); ++n) {
            for (const auto& [k, prob] : table_.at(keys[n])) {
                auto it = index.find({keys[n].second, k});
                if (it != index.end() && resample_probabilities_[k] == 0.0) {
                    indexed_transitions[n].push_back({it->second, prob});
                }
            }
        }
        std::vector<double> dist(keys.size(), keys.empty() ? 0.0 : 1.0 / keys.size()), next(keys.size());
        for (int iter = 0; iter < 128 && !keys.empty(); ++iter) {
            std::fill(next.begin(), next.end(), 0.0);
            for (size_t n = 0; n < keys.size(); ++n) {
                for (const auto& [next_index, prob] : indexed_transitions[n]) {
                    next[next_index] += dist[n] * prob;
                }
            }
            double sum = std::accumulate(next.begin(), next.end(), 0.0);
            if (sum <= 1e-12) break;
            double diff = 0.0;
            for (size_t n = 0; n < next.size(); ++n) {
                next[n] /= sum;
                diff += std::abs(next[n] - dist[n]);
            }
            dist = next;
            if (diff < 1e-10) break;
        }
        initial_history_cache_.clear();
        for (size_t n = 0; n < keys.size(); ++n) initial_history_cache_.push_back({keys[n], dist[n]});
        std::vector<double> weights;
        weights.reserve(initial_history_cache_.size());
        for (const auto& entry : initial_history_cache_) weights.push_back(entry.second);
        initial_history_sampler_ = std::discrete_distribution<int>(weights.begin(), weights.end());
        initial_history_valid_ = true;
        if (!saveStationaryCache() && cache_logging_ && canUseStationaryCache()) {
            std::cout << "[MarkovModel] Failed to save stationary cache to '" << getCacheFilename() << "'" << std::endl;
        }
    }
}

const std::vector<std::pair<MarkovModel::StateKey, double>>& MarkovModel::getInitialHistoryDistribution() const {
    ensureInitialHistoryDistribution();
    return initial_history_cache_;
}

std::pair<int, int> MarkovModel::sampleInitialHistoryFromSteadyState() const {
    ensureInitialHistoryDistribution();
    if (initial_history_cache_.empty()) return {0, 0};
    return initial_history_cache_[static_cast<size_t>(initial_history_sampler_(rng_))].first;
}

std::string MarkovModel::getRawCacheFilename() const {
    if (original_filename_.empty()) return {};
    const std::string directory = cacheDirectory(cache_directory_);
    if (directory.empty()) return {};
    return (std::filesystem::path(directory) / (sourceCacheKey(original_filename_) + ".raw_cache")).string();
}
