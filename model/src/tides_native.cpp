#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "PortArrivalCountMode.hpp"
#include "TidesRunner.hpp"
#include "cJSON.h"

using tides_progress_callback = void (*)(const char* phase, int percent, double sim_time, double endtime,
                                         unsigned int seed, const char* message, void* user_data);

namespace {
char* duplicateCString(const std::string& value) {
    char* buffer = static_cast<char*>(std::malloc(value.size() + 1));
    if (!buffer) {
        return nullptr;
    }
    std::memcpy(buffer, value.c_str(), value.size() + 1);
    return buffer;
}

std::string requireString(cJSON* obj, const char* key) {
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (!item || !cJSON_IsString(item) || item->valuestring == nullptr) {
        throw std::runtime_error(std::string("Missing string field '") + key + "'.");
    }
    return item->valuestring;
}

void setOptionalBool(cJSON* obj, const char* key, bool& out) {
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (item && cJSON_IsBool(item)) {
        out = cJSON_IsTrue(item);
    }
}

void setOptionalDouble(cJSON* obj, const char* key, std::optional<double>& out) {
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (item && cJSON_IsNumber(item)) {
        out = item->valuedouble;
    }
}

void setOptionalStringValue(cJSON* obj, const char* key, std::optional<std::string>& out) {
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (item && cJSON_IsString(item) && item->valuestring) {
        out = std::string(item->valuestring);
    }
}

void setOptionalPortArrivalCountMode(cJSON* obj, const char* key, std::optional<PortArrivalCountMode>& out) {
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (item && cJSON_IsString(item) && item->valuestring) {
        out = parsePortArrivalCountMode(item->valuestring);
    }
}

void setOptionalNumberArray(cJSON* obj, const char* key, std::vector<double>& out) {
    cJSON* arr = cJSON_GetObjectItem(obj, key);
    if (!arr || !cJSON_IsArray(arr)) {
        return;
    }
    out.clear();
    const int size = cJSON_GetArraySize(arr);
    out.reserve(static_cast<size_t>(size));
    for (int i = 0; i < size; ++i) {
        cJSON* item = cJSON_GetArrayItem(arr, i);
        if (item && cJSON_IsNumber(item)) {
            out.push_back(item->valuedouble);
        }
    }
}

void setOptionalStringArray(cJSON* obj, const char* key, std::vector<std::string>& out) {
    cJSON* arr = cJSON_GetObjectItem(obj, key);
    if (!arr || !cJSON_IsArray(arr)) {
        return;
    }
    out.clear();
    const int size = cJSON_GetArraySize(arr);
    out.reserve(static_cast<size_t>(size));
    for (int i = 0; i < size; ++i) {
        cJSON* item = cJSON_GetArrayItem(arr, i);
        if (item && cJSON_IsString(item) && item->valuestring) {
            out.emplace_back(item->valuestring);
        }
    }
}

RunOptions parseRunOptions(const char* request_json, ReportMode& report_mode) {
    cJSON* root = cJSON_Parse(request_json);
    if (!root) {
        const char* error_ptr = cJSON_GetErrorPtr();
        std::string message = "Failed to parse request JSON.";
        if (error_ptr) {
            message += " Error before: ";
            message += error_ptr;
        }
        throw std::runtime_error(message);
    }

    RunOptions options;
    try {
        options.params_path = requireString(root, "params_path");

        cJSON *seed_item = cJSON_GetObjectItem(root, "seed");
        cJSON *endtime_item = cJSON_GetObjectItem(root, "endtime");
        if (!seed_item || !cJSON_IsNumber(seed_item) || !endtime_item || !cJSON_IsNumber(endtime_item)) {
            throw std::runtime_error("Both numeric fields 'seed' and 'endtime' are required.");
        }
        options.seed = static_cast<unsigned int>(seed_item->valuedouble);
        options.endtime = endtime_item->valuedouble;

        std::string report_mode_str = "ship";
        cJSON *report_item = cJSON_GetObjectItem(root, "report_mode");
        if (report_item && cJSON_IsString(report_item) && report_item->valuestring) {
            report_mode_str = report_item->valuestring;
        }
        report_mode = (report_mode_str == "port") ? ReportMode::Port : ReportMode::Ship;

        setOptionalBool(root, "use_port_queues", options.use_port_queues);
        setOptionalBool(root, "use_pass_queues", options.use_pass_queues);
        setOptionalBool(root, "resample_unreachable_destination", options.resample_unreachable_destination);
        setOptionalPortArrivalCountMode(root, "port_arrival_count_mode", options.port_arrival_count_mode);
        setOptionalBool(root, "show_progress", options.show_progress);
        setOptionalBool(root, "suppress_output", options.suppress_output);
        setOptionalDouble(root, "closure_duration", options.closure_duration);
        setOptionalDouble(root, "closure_start", options.closure_start);
        setOptionalNumberArray(root, "chokepoint_durations", options.chokepoint_durations);
        setOptionalStringArray(root, "chokepoint_knowledge_levels", options.chokepoint_predictabilities);

        std::optional<std::string> cache_dir;
        setOptionalStringValue(root, "markov_cache_dir", cache_dir);
        options.markov_cache_dir = cache_dir;
        setOptionalStringValue(root, "ship_history_output_path", options.ship_history_output_path);
        setOptionalStringValue(root, "warm_start_path", options.warm_start_path);
        setOptionalStringValue(root, "warm_start_output_path", options.warm_start_output_path);
        cJSON *warm_seed = cJSON_GetObjectItem(root, "warm_start_seed");
        if (warm_seed && cJSON_IsNumber(warm_seed)) {
            if (!std::isfinite(warm_seed->valuedouble) || warm_seed->valuedouble < 0.0 ||
                warm_seed->valuedouble > static_cast<double>(std::numeric_limits<unsigned int>::max()) ||
                std::floor(warm_seed->valuedouble) != warm_seed->valuedouble)
                throw std::runtime_error("warm_start_seed must be an unsigned 32-bit integer.");
            options.warm_start_seed = static_cast<unsigned int>(warm_seed->valuedouble);
        } else if (warm_seed) {
            throw std::runtime_error("warm_start_seed must be an unsigned 32-bit integer.");
        }

        cJSON *chokepoints = cJSON_GetObjectItem(root, "chokepoints");
        if (chokepoints && cJSON_IsArray(chokepoints)) {
            const int size = cJSON_GetArraySize(chokepoints);
            options.chokepoints.reserve(size);
            for (int i = 0; i < size; ++i) {
                cJSON* item = cJSON_GetArrayItem(chokepoints, i);
                if (item && cJSON_IsString(item) && item->valuestring) {
                    options.chokepoints.push_back(item->valuestring);
                }
            }
        }
    } catch (...) {
        cJSON_Delete(root);
        throw;
    }

    cJSON_Delete(root);
    return options;
}

cJSON* serializeHistoryEvent(const HistoryEvent& event) {
    cJSON* root = cJSON_CreateObject();
    cJSON_AddNumberToObject(root, "timestamp", event.timestamp);
    cJSON_AddNumberToObject(root, "id", event.id);
    cJSON_AddStringToObject(root, "name", event.name.c_str());
    return root;
}

cJSON* serializeShipHistoryReport(const ShipHistoryReport& report) {
    cJSON* root = cJSON_CreateObject();
    cJSON_AddNumberToObject(root, "cutoff_time", report.cutoff_time);
    cJSON *ships = cJSON_AddArrayToObject(root, "ships");
    for (const auto& ship : report.ships) {
        cJSON* ship_obj = cJSON_CreateObject();
        cJSON_AddNumberToObject(ship_obj, "ship_id", ship.ship_id);
        cJSON_AddStringToObject(ship_obj, "ship_type", shipTypeToString(ship.ship_type).c_str());
        cJSON_AddStringToObject(ship_obj, "final_location", ship.final_location.c_str());
        cJSON_AddStringToObject(ship_obj, "next_destination", ship.next_destination.c_str());
        cJSON *history = cJSON_AddArrayToObject(ship_obj, "history");
        for (const auto& event : ship.history) {
            cJSON_AddItemToArray(history, serializeHistoryEvent(event));
        }
        cJSON_AddItemToArray(ships, ship_obj);
    }
    return root;
}

cJSON* serializePortArrivalsReport(const PortArrivalsReport& report) {
    cJSON* root = cJSON_CreateObject();
    cJSON_AddNumberToObject(root, "cutoff_time", report.cutoff_time);
    cJSON *ports = cJSON_AddArrayToObject(root, "ports");
    for (const auto& port : report.ports) {
        cJSON* port_obj = cJSON_CreateObject();
        cJSON_AddNumberToObject(port_obj, "port_id", port.port_id);
        cJSON_AddStringToObject(port_obj, "port_name", port.port_name.c_str());
        if (!port.count_mode.empty()) cJSON_AddStringToObject(port_obj, "count_mode", port.count_mode.c_str());
        cJSON *days = cJSON_AddArrayToObject(port_obj, "days");
        for (const auto& day : port.days) {
            cJSON* day_obj = cJSON_CreateObject();
            cJSON_AddNumberToObject(day_obj, "day", day.day);
            cJSON_AddNumberToObject(day_obj, "general_cargo", day.general_cargo);
            cJSON_AddNumberToObject(day_obj, "container", day.container);
            cJSON_AddNumberToObject(day_obj, "roro", day.roro);
            cJSON_AddNumberToObject(day_obj, "drybulk", day.drybulk);
            cJSON_AddNumberToObject(day_obj, "tanker", day.tanker);
            cJSON_AddNumberToObject(day_obj, "default_count", day.default_count);
            cJSON_AddNumberToObject(day_obj, "total", day.total);
            cJSON_AddItemToArray(days, day_obj);
        }
        cJSON_AddItemToArray(ports, port_obj);
    }
    return root;
}

cJSON* serializeStuckShip(const StuckShipRecord& record) {
    cJSON* root = cJSON_CreateObject();
    cJSON_AddNumberToObject(root, "ship_id", record.ship_id);
    cJSON_AddStringToObject(root, "ship_type", shipTypeToString(record.ship_type).c_str());
    cJSON_AddNumberToObject(root, "timestamp", record.timestamp);
    cJSON_AddStringToObject(root, "current_node", record.current_node.c_str());
    cJSON_AddStringToObject(root, "reason", record.reason.c_str());
    cJSON_AddNumberToObject(root, "older_history_id", record.older_history_id);
    cJSON_AddNumberToObject(root, "newer_history_id", record.newer_history_id);
    return root;
}

char* serializeRunResult(const RunResult& result) {
    cJSON* root = cJSON_CreateObject();
    cJSON_AddNumberToObject(root, "exit_code", result.exit_code);
    cJSON_AddNumberToObject(root, "final_time", result.final_time);
    cJSON_AddStringToObject(root, "report_mode", result.report_mode == ReportMode::Port ? "port" : "ship");
    cJSON_AddNumberToObject(root, "cutoff_time", result.cutoff_time);
    cJSON *daily_entries = cJSON_AddObjectToObject(root, "suez_daily_entries");
    for (const auto &[day, count] : result.suez_daily_entries) {
        cJSON_AddNumberToObject(daily_entries, std::to_string(day).c_str(), count);
    }
    if (result.ship_report.has_value()) {
        cJSON_AddItemToObject(root, "ship_report", serializeShipHistoryReport(result.ship_report.value()));
    } else {
        cJSON_AddNullToObject(root, "ship_report");
    }
    if (result.port_report.has_value()) {
        cJSON_AddItemToObject(root, "port_report", serializePortArrivalsReport(result.port_report.value()));
    } else {
        cJSON_AddNullToObject(root, "port_report");
    }
    cJSON *stuck_ships = cJSON_AddArrayToObject(root, "stuck_ships");
    for (const auto& record : result.stuck_ships) {
        cJSON_AddItemToArray(stuck_ships, serializeStuckShip(record));
    }

    char* rendered = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    if (!rendered) {
        return nullptr;
    }
    char* duplicated = duplicateCString(rendered);
    std::free(rendered);
    return duplicated;
}

int run_json_impl(const char* request_json, char** response_json, char** error_message,
                  tides_progress_callback progress_callback, void* user_data) {
    if (response_json) {
        *response_json = nullptr;
    }
    if (error_message) {
        *error_message = nullptr;
    }

    try {
        if (!request_json) {
            throw std::runtime_error("request_json must not be null.");
        }

        ReportMode report_mode = ReportMode::Ship;
        RunOptions options = parseRunOptions(request_json, report_mode);
        if (progress_callback) {
            options.progress_callback = [progress_callback, user_data](const ProgressEvent& event) {
                progress_callback(event.phase.c_str(), event.percent, event.sim_time, event.endtime, event.seed,
                                  event.message.c_str(), user_data);
            };
        }
        RunResult result = runSimulation(options, report_mode);
        char* rendered = serializeRunResult(result);
        if (!rendered) {
            throw std::runtime_error("Failed to serialize simulation result.");
        }
        if (response_json) {
            *response_json = rendered;
        } else {
            std::free(rendered);
        }
        return 0;
    } catch (const std::exception& ex) {
        if (error_message) {
            *error_message = duplicateCString(ex.what());
        }
        return 1;
    } catch (...) {
        if (error_message) {
            *error_message = duplicateCString("Unknown error.");
        }
        return 1;
    }
}
}

extern "C" int tides_run_json(const char *request_json, char **response_json, char **error_message) {
    return run_json_impl(request_json, response_json, error_message, nullptr, nullptr);
}

extern "C" int tides_run_json_with_progress(const char *request_json, char **response_json, char **error_message,
                                            tides_progress_callback progress_callback, void* user_data) {
    return run_json_impl(request_json, response_json, error_message, progress_callback, user_data);
}

extern "C" void tides_free_string(char *value) { std::free(value); }
