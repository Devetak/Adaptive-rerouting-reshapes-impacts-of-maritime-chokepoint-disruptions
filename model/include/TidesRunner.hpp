#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "ConfigLoader.hpp"
#include "PortArrivalCountMode.hpp"
#include "SimulationReport.hpp"

enum class ReportMode { Ship, Port };

struct ProgressEvent {
    std::string phase;
    int percent = 0;
    double sim_time = 0.0;
    double endtime = 0.0;
    unsigned int seed = 0;
    std::string message;
};

using ProgressCallback = std::function<void(const ProgressEvent&)>;

struct RunOptions {
    std::string params_path;
    unsigned int seed = 0;
    double endtime = -1.0;
    bool use_port_queues = false;
    bool use_pass_queues = false;
    bool resample_unreachable_destination = false;
    bool port_mode = false;
    std::optional<PortArrivalCountMode> port_arrival_count_mode;
    bool show_progress = true;
    bool suppress_output = false;
    std::optional<double> closure_duration;
    std::vector<std::string> chokepoints;
    std::vector<double> chokepoint_durations;
    std::vector<std::string> chokepoint_predictabilities;
    std::optional<double> closure_start;
    std::optional<std::string> markov_cache_dir;
    std::optional<std::string> ship_history_output_path;
    std::optional<std::string> warm_start_path;
    std::optional<unsigned int> warm_start_seed;
    std::optional<std::string> warm_start_output_path;
    ProgressCallback progress_callback;
};

struct RunResult {
    int exit_code = 0;
    double final_time = 0.0;
    ReportMode report_mode = ReportMode::Ship;
    double cutoff_time = 0.0;
    std::optional<ShipHistoryReport> ship_report;
    std::optional<PortArrivalsReport> port_report;
    std::vector<StuckShipRecord> stuck_ships;
    std::map<int, int> suez_daily_entries;
};

bool validateRunOptions(const RunOptions& options, std::string& error);
bool applyRunOptions(const RunOptions& options, SimulationParams& params, std::string& error);
RunResult runSimulation(const RunOptions& options, ReportMode report_mode);
