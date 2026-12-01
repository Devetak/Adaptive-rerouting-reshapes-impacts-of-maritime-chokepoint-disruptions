#include "TidesRunner.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace {
bool sameFileTarget(const std::string& left, const std::string& right) {
    namespace fs = std::filesystem;
    std::error_code error;
    if (fs::equivalent(left, right, error)) return true;
    error.clear();
    const auto normalized_left = fs::weakly_canonical(left, error);
    if (error) return left == right;
    error.clear();
    const auto normalized_right = fs::weakly_canonical(right, error);
    return !error && normalized_left == normalized_right;
}

std::string trim_copy(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\n\r\f\v");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = s.find_last_not_of(" \t\n\r\f\v");
    return s.substr(first, last - first + 1);
}

class NullBuffer : public std::streambuf {
   protected:
    std::streamsize xsputn(const char*, std::streamsize count) override { return count; }

    int overflow(int ch) override { return ch; }
};

class ScopedOutputRedirect {
   public:
    explicit ScopedOutputRedirect(bool enabled, bool redirect_fds) : enabled_(enabled), redirect_fds_(redirect_fds) {
        if (!enabled_) {
            return;
        }
        std::fflush(stdout);
        std::fflush(stderr);
        old_cout_ = std::cout.rdbuf(&null_buffer_);
        old_cerr_ = std::cerr.rdbuf(&null_buffer_);

        if (redirect_fds_) {
            null_fd_ = ::open("/dev/null", O_WRONLY);
            if (null_fd_ >= 0) {
                old_stdout_fd_ = ::dup(STDOUT_FILENO);
                old_stderr_fd_ = ::dup(STDERR_FILENO);
                if (old_stdout_fd_ >= 0) {
                    ::dup2(null_fd_, STDOUT_FILENO);
                }
                if (old_stderr_fd_ >= 0) {
                    ::dup2(null_fd_, STDERR_FILENO);
                }
            }
        }
    }

    ~ScopedOutputRedirect() {
        if (!enabled_) {
            return;
        }

        std::fflush(stdout);
        std::fflush(stderr);
        if (old_stdout_fd_ >= 0) {
            ::dup2(old_stdout_fd_, STDOUT_FILENO);
            ::close(old_stdout_fd_);
            old_stdout_fd_ = -1;
        }
        if (old_stderr_fd_ >= 0) {
            ::dup2(old_stderr_fd_, STDERR_FILENO);
            ::close(old_stderr_fd_);
            old_stderr_fd_ = -1;
        }
        if (null_fd_ >= 0) {
            ::close(null_fd_);
            null_fd_ = -1;
        }
        std::cout.rdbuf(old_cout_);
        std::cerr.rdbuf(old_cerr_);
    }

   private:
    bool enabled_ = false;
    bool redirect_fds_ = true;
    std::streambuf* old_cout_ = nullptr;
    std::streambuf* old_cerr_ = nullptr;
    NullBuffer null_buffer_;
    int null_fd_ = -1;
    int old_stdout_fd_ = -1;
    int old_stderr_fd_ = -1;
};
}

bool validateRunOptions(const RunOptions& options, std::string& error) {
    if (options.params_path.empty() || options.seed == 0 || options.endtime <= 0.0) {
        error = "--params, --seed, and --endtime are required.";
        return false;
    }
    const std::optional<std::string>* paths[] = {&options.warm_start_path, &options.warm_start_output_path,
                                                 &options.ship_history_output_path};
    for (size_t i = 0; i < 3; ++i) {
        if (!paths[i]->has_value()) continue;
        for (size_t j = i + 1; j < 3; ++j) {
            if (paths[j]->has_value() && sameFileTarget(paths[i]->value(), paths[j]->value())) {
                error =
                    "Warm-start input, warm-start output, and ship-history output "
                    "must be different files.";
                return false;
            }
        }
    }
    return true;
}

bool applyRunOptions(const RunOptions& options, SimulationParams& params, std::string& error) {
    if (options.use_port_queues) {
        params.use_port_queues = true;
    }
    if (options.use_pass_queues) {
        params.use_pass_queues = true;
    }
    if (options.resample_unreachable_destination) {
        params.resample_unreachable_destination = true;
    }
    params.port_mode = options.port_mode;
    if (options.port_arrival_count_mode.has_value()) {
        params.port_arrival_count_mode = options.port_arrival_count_mode.value();
    }
    if (params.port_arrival_count_mode == PortArrivalCountMode::All && !params.disruptions.empty()) {
        error =
            "All arrival timings currently support scenarios without port "
            "sampling disruptions.";
        return false;
    }
    params.show_progress = options.show_progress;
    if (options.markov_cache_dir.has_value()) {
        params.markov_cache_dir = options.markov_cache_dir.value();
    }

    if (!options.chokepoints.empty()) {
        std::unordered_set<std::string> seen;
        params.closures.clear();
        params.closures.reserve(options.chokepoints.size());
        const double start_time = options.closure_start.value_or(1200.0);
        std::vector<std::string> unique_edges;
        unique_edges.reserve(options.chokepoints.size());
        for (const auto& raw_edge_name : options.chokepoints) {
            const std::string edge_name = trim_copy(raw_edge_name);
            if (edge_name.empty() || !seen.insert(edge_name).second) {
                continue;
            }
            unique_edges.push_back(edge_name);
        }

        if (unique_edges.empty()) {
            error = "chokepoints were provided but no valid edge names were found.";
            return false;
        }

        std::vector<double> durations;
        const size_t n = unique_edges.size();
        if (!options.chokepoint_durations.empty()) {
            if (options.chokepoint_durations.size() == 1) {
                durations.assign(n, options.chokepoint_durations.front());
            } else if (options.chokepoint_durations.size() == n) {
                durations = options.chokepoint_durations;
            } else {
                error = "chokepoint duration count must be 1 or match chokepoint count.";
                return false;
            }
        } else if (options.closure_duration.has_value()) {
            durations.assign(n, options.closure_duration.value());
        } else {
            error =
                "chokepoint durations were not provided. Set closure_duration or "
                "chokepoint_durations.";
            return false;
        }

        std::vector<std::string> predictabilities;
        if (!options.chokepoint_predictabilities.empty()) {
            if (options.chokepoint_predictabilities.size() == 1) {
                predictabilities.assign(n, options.chokepoint_predictabilities.front());
            } else if (options.chokepoint_predictabilities.size() == n) {
                predictabilities = options.chokepoint_predictabilities;
            } else {
                error =
                    "chokepoint knowledge-level count must be 1 or match "
                    "chokepoint count.";
                return false;
            }
        } else {
            predictabilities.assign(n, "none");
        }

        for (size_t i = 0; i < n; ++i) {
            if (!(durations[i] >= 0.0)) {
                error = "chokepoint duration must be >= 0.";
                return false;
            }
            EdgeClosure closure;
            closure.edge_name = unique_edges[i];
            closure.time_of_disruption = start_time;
            closure.length_of_disruption = durations[i];
            closure.new_capacity = 0;
            try {
                closure.predictability = parseShockPredictability(trim_copy(predictabilities[i]));
            } catch (const std::exception& ex) {
                error = ex.what();
                return false;
            }
            params.closures.push_back(closure);
        }
    } else if (options.closure_duration.has_value()) {
        for (auto& closure : params.closures) {
            closure.length_of_disruption = options.closure_duration.value();
        }
    }

    return true;
}

RunResult runSimulation(const RunOptions& options, ReportMode report_mode) {
    const bool has_progress_callback = static_cast<bool>(options.progress_callback);
    ScopedOutputRedirect output_redirect(options.suppress_output, !has_progress_callback);
    auto emit_progress = [&](const char* phase, int percent, double sim_time, const char* message) {
        if (!options.progress_callback) {
            return;
        }
        ProgressEvent event;
        event.phase = phase;
        event.percent = percent;
        event.sim_time = sim_time;
        event.endtime = options.endtime;
        event.seed = options.seed;
        event.message = message;
        options.progress_callback(event);
    };

    emit_progress("setup", 0, 0.0, "Starting simulation setup.");

    std::string validation_error;
    if (!validateRunOptions(options, validation_error)) {
        throw std::runtime_error(validation_error);
    }

    std::mt19937 global_rng(options.seed);
    SimulationParams params = load_params_from_json(options.params_path);

    RunOptions effective_options = options;
    effective_options.port_mode = (report_mode == ReportMode::Port);

    std::string apply_error;
    if (!applyRunOptions(effective_options, params, apply_error)) {
        throw std::runtime_error(apply_error);
    }
    if (options.suppress_output) {
        params.verbose = false;
    }
    emit_progress("initialize", 0, 0.0, "Initializing simulation state.");
    Simulation simulation(params, global_rng);
    auto emit_initialize_progress = [&](int percent, const std::string& message) {
        emit_progress("initialize", percent, 0.0, message.c_str());
    };
    if (options.warm_start_path.has_value()) {
        std::ifstream input(options.warm_start_path.value());
        if (!input) throw std::runtime_error("Failed to open warm-start file: " + options.warm_start_path.value());
        simulation.initializeFromWarmStart(input, emit_initialize_progress, options.warm_start_seed);
    } else {
        simulation.initialize(emit_initialize_progress);
    }
    simulation.setQueueFlags(params.use_port_queues, params.use_pass_queues);

    emit_progress("run", 0, simulation.getCurrentTime(), "Running event loop.");
    const int exit_code = simulation.run(options.endtime, [&](int percent, double sim_time) {
        emit_progress("run", percent, sim_time, "Simulation progress update.");
    });
    RunResult result;
    result.exit_code = exit_code;
    result.final_time = simulation.getCurrentTime();
    result.report_mode = report_mode;
    result.cutoff_time = params.final_ship_history_cutoff_time;
    result.stuck_ships = simulation.getStuckShips();
    if (params.suez_daily_capacity > 0) {
        const auto &network = simulation.getNetwork();
        result.suez_daily_entries = network.getGraph()[network.findEdgeByName("suez_1")].daily_entries;
    }
    if (options.warm_start_output_path.has_value()) {
        std::ofstream output(options.warm_start_output_path.value());
        if (!output) {
            throw std::runtime_error("Failed to open warm-start output file: " +
                                     options.warm_start_output_path.value());
        }
        simulation.writeWarmStart(output);
        output.close();
        if (!output) {
            throw std::runtime_error("Failed to write warm-start output file: " +
                                     options.warm_start_output_path.value());
        }
    }
    emit_progress("report", 100, result.final_time, "Collecting report.");
    if (report_mode == ReportMode::Port) {
        result.port_report = simulation.collectPortArrivalsReport(result.cutoff_time);
    } else if (options.ship_history_output_path.has_value()) {
        if (!validateRunOptions(options, validation_error)) throw std::runtime_error(validation_error);
        std::ofstream out(options.ship_history_output_path.value());
        if (!out) {
            throw std::runtime_error("Failed to open ship history output file: " +
                                     options.ship_history_output_path.value());
        }
        simulation.writeShipHistoryReport(out, result.cutoff_time);
    } else {
        result.ship_report = simulation.collectShipHistoryReport(result.cutoff_time);
    }
    emit_progress("done", 100, result.final_time, "Simulation completed.");

    return result;
}
