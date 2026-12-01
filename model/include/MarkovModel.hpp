#pragma once
#include <boost/functional/hash.hpp>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>
#include "HistoryEvent.hpp"

class MarkovModel {
   public:
    MarkovModel(std::mt19937& rng) : rng_(rng) { resample_probabilities_.assign(MAX_STATES, 0.0); }

    static constexpr int MAX_STATES = 20000;
    using StateKey = std::pair<int, int>;
    using Transition = std::pair<int, double>;

    void setLoadProfilingEnabled(bool enabled) { profile_loading_ = enabled; }

    void setCacheLoggingEnabled(bool enabled) { cache_logging_ = enabled; }

    void setBinaryCacheEnabled(bool enabled) { binary_cache_enabled_ = enabled; }
    void setCacheDirectory(const std::string& directory) { cache_directory_ = directory; }

    bool loadFromFile(const std::string& filename);
    int sampleNext(const HistoryLog& history);
    std::vector<Transition> transitionOptionsForHistory(const HistoryLog& history) const;
    void normalize();

    void setResampleProbability(int node, double probability);
    void closeNode(int node);
    void reopenNode(int node);

    bool isNodeAlwaysResampled(int node) const {
        return node >= 0 && node < MAX_STATES && resample_probabilities_[node] >= 1.0;
    }

    void setRNG(std::mt19937& rng) { rng_ = rng; }

    const std::unordered_map<StateKey, std::vector<Transition>, boost::hash<StateKey>>& getTable() const {
        return table_;
    }

    std::unordered_map<StateKey, std::vector<Transition>, boost::hash<StateKey>>& getTableMutable() { return table_; }

    void normalizeOptions(std::vector<std::pair<int, double>>& options) const;

    const std::vector<std::pair<StateKey, double>>& getInitialHistoryDistribution() const;
    std::pair<int, int> sampleInitialHistoryFromSteadyState() const;
   private:
    std::mt19937& rng_;
    std::unordered_map<StateKey, std::vector<Transition>, boost::hash<StateKey>> table_;
    std::vector<double>
        resample_probabilities_;

    mutable std::vector<std::pair<StateKey, double>> initial_history_cache_;
    mutable bool initial_history_valid_ = false;
    mutable std::discrete_distribution<int> initial_history_sampler_;

    mutable std::string original_filename_;
    std::string cache_directory_;
    std::string getCacheFilename() const;
    bool canUseStationaryCache() const;
    bool saveStationaryCache() const;
    bool loadStationaryCache() const;

    void pruneDanglingTransitions();
    void ensureInitialHistoryDistribution() const;
    std::vector<Transition> collectCurrentPortMarginalOptions(int newer_state) const;
    std::vector<Transition> collectOpenHistoryOptions(const std::vector<Transition>& options) const;
    int sampleFromOptions(const std::vector<std::pair<int, double>>& options) const;
    bool shouldResampleNode(int node) const;
    int sampleFromHistoryOptions(std::vector<Transition> options, int newer_state) const;

    bool loadFromCache(const std::string& cache_path, std::uint64_t source_size, std::int64_t source_mtime,
                       int& order_out, int& state_count_out, std::uint64_t& transitions_out, bool& normalized_out);
    bool saveCache(const std::string& cache_path, std::uint64_t source_size, std::int64_t source_mtime, int order,
                   int state_count, bool normalized) const;
    std::string getRawCacheFilename() const;

    bool profile_loading_ = false;
    bool cache_logging_ = false;
    bool binary_cache_enabled_ = true;
};
