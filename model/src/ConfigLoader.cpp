#include "ConfigLoader.hpp"

#include "cJSON.h"
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include "PortArrivalCountMode.hpp"
#include "Shock.hpp"

namespace {
cJSON* require_item(cJSON* obj, const char* key, const std::string& filename) {
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (!item) {
        throw std::runtime_error(std::string("Missing JSON key '") + key + "' in file " + filename);
    }
    return item;
}

std::string require_string(cJSON* obj, const char* key, const std::string& filename) {
    cJSON* item = require_item(obj, key, filename);
    return item->valuestring;
}

int require_int(cJSON* obj, const char* key, const std::string& filename) {
    cJSON* item = require_item(obj, key, filename);
    return item->valueint;
}

double require_double(cJSON* obj, const char* key, const std::string& filename) {
    cJSON* item = require_item(obj, key, filename);
    return item->valuedouble;
}

bool require_bool(cJSON* obj, const char* key, const std::string& filename) {
    cJSON* item = require_item(obj, key, filename);
    return item->valueint != 0;
}

void set_optional_bool(cJSON* obj, const char* key, bool& out_value) {
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (item) out_value = item->valueint != 0;
}

void set_optional_double(cJSON* obj, const char* key, double& out_value) {
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (item) out_value = item->valuedouble;
}

void set_optional_string(cJSON* obj, const char* key, std::string& out_value) {
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (item && cJSON_IsString(item) && item->valuestring) out_value = item->valuestring;
}

void set_optional_port_arrival_count_mode(cJSON* obj, const char* key, PortArrivalCountMode& out_value) {
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (item && cJSON_IsString(item) && item->valuestring) {
        out_value = parsePortArrivalCountMode(item->valuestring);
    }
}

ShipTypeConfig parse_ship_type_config(cJSON* config_item, const std::string& filename) {
    ShipTypeConfig stc;
    stc.name = require_string(config_item, "name", filename);
    stc.type = stringToShipType(stc.name);
    stc.markov_file_path = require_string(config_item, "markov_file", filename);
    stc.count = require_int(config_item, "count", filename);
    cJSON* speed = require_item(config_item, "speed_knots", filename);
    if (!cJSON_IsNumber(speed) || !std::isfinite(speed->valuedouble) || speed->valuedouble <= 0.0)
        throw std::runtime_error("speed_knots must be finite and positive for ship type '" + stc.name + "' in " +
                                 filename);
    stc.speed_knots = speed->valuedouble;
    return stc;
}

EdgeClosure parse_edge_closure(cJSON* closure_item, const std::string& filename) {
    EdgeClosure closure;
    closure.edge_name = require_string(closure_item, "edge_name", filename);
    closure.time_of_disruption = require_double(closure_item, "time_of_disruption", filename);
    closure.length_of_disruption = require_double(closure_item, "length_of_disruption", filename);
    closure.new_capacity = require_int(closure_item, "new_capacity", filename);

    cJSON* predictability_item = cJSON_GetObjectItem(closure_item, "predictability");
    if (predictability_item && cJSON_IsString(predictability_item) && predictability_item->valuestring) {
        closure.predictability = parseShockPredictability(predictability_item->valuestring);
    }

    return closure;
}

PortDisruption parse_port_disruption(cJSON* disruption_item, const std::string& filename) {
    PortDisruption disruption;
    disruption.port_name = require_string(disruption_item, "port_name", filename);
    disruption.time_of_disruption = require_double(disruption_item, "time_of_disruption", filename);
    disruption.length_of_disruption = require_double(disruption_item, "length_of_disruption", filename);
    disruption.delta_port_service_change = require_int(disruption_item, "delta_port_service_change", filename);

    const double raw_sampling = require_double(disruption_item, "sampling_percentage", filename);
    if (raw_sampling >= 0.0 && raw_sampling <= 1.0) {
        disruption.sampling_probability = 1.0 - raw_sampling;
    } else {
        disruption.sampling_probability = raw_sampling;
    }

    return disruption;
}
}

SimulationParams load_params_from_json(const std::string& filename) {
    SimulationParams params;
    std::ifstream file(filename);
    if (!file) {
        throw std::runtime_error("Error opening JSON config file: " + filename);
    }
    std::string data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();

    cJSON* json = cJSON_Parse(data.c_str());
    if (!json) {
        const char* error_ptr = cJSON_GetErrorPtr();
        std::string error_msg = "Failed to parse JSON file.";
        if (error_ptr != nullptr) {
            error_msg += " Error before: ";
            error_msg += error_ptr;
        }
        cJSON_Delete(json);
        throw std::runtime_error(error_msg);
    }

    try {
        params.network_file = require_string(json, "network_file", filename);
        params.legend_file = require_string(json, "legend_file", filename);
        if (cJSON_GetObjectItem(json, "network_scaling_factor"))
            throw std::runtime_error("network_scaling_factor is obsolete; add positive speed_knots to each "
                                     "ship_type_configs row in " + filename);
        cJSON* ship_configs_json = require_item(json, "ship_type_configs", filename);
        int num_ship_types = cJSON_GetArraySize(ship_configs_json);
        for (int i = 0; i < num_ship_types; ++i) {
            cJSON* config_item = cJSON_GetArrayItem(ship_configs_json, i);
            params.ship_types_config.push_back(parse_ship_type_config(config_item, filename));
        }
        params.verbose = require_bool(json, "verbose", filename);
        params.debug_logging = require_bool(json, "debug_logging", filename);

        set_optional_bool(json, "profile_markov_loading", params.profile_markov_loading);
        set_optional_bool(json, "markov_cache_logging", params.markov_cache_logging);
        set_optional_bool(json, "markov_binary_cache", params.markov_binary_cache);
        set_optional_string(json, "markov_cache_dir", params.markov_cache_dir);

        set_optional_double(json, "service_time_shape_k", params.service_time_shape_k);
        set_optional_double(json, "idle_time_shape_k", params.idle_time_shape_k);
        set_optional_bool(json, "use_port_queues", params.use_port_queues);
        set_optional_bool(json, "use_pass_queues", params.use_pass_queues);
        if (cJSON* capacity = cJSON_GetObjectItem(json, "suez_daily_capacity")) {
            if (!cJSON_IsNumber(capacity) || capacity->valuedouble < 0 ||
                capacity->valuedouble != capacity->valueint) {
                throw std::runtime_error("suez_daily_capacity must be a nonnegative integer");
            }
            params.suez_daily_capacity = capacity->valueint;
        }
        set_optional_bool(json, "resample_unreachable_destination", params.resample_unreachable_destination);
        set_optional_bool(json, "port_mode", params.port_mode);
        set_optional_port_arrival_count_mode(json, "port_arrival_count_mode", params.port_arrival_count_mode);
        set_optional_bool(json, "show_progress", params.show_progress);
        set_optional_double(json, "final_ship_history_cutoff_time", params.final_ship_history_cutoff_time);

        cJSON* closures = cJSON_GetObjectItem(json, "closures");
        if (closures && cJSON_IsArray(closures)) {
            int num_closures = cJSON_GetArraySize(closures);
            for (int i = 0; i < num_closures; ++i) {
                cJSON* closure_item = cJSON_GetArrayItem(closures, i);
                if (!closure_item) continue;
                params.closures.push_back(parse_edge_closure(closure_item, filename));
            }
        }

        cJSON* disruptions = require_item(json, "port_disruptions", filename);
        int num_disruptions = cJSON_GetArraySize(disruptions);
        for (int i = 0; i < num_disruptions; ++i) {
            cJSON* disruption_item = cJSON_GetArrayItem(disruptions, i);
            if (!disruption_item) continue;
            params.disruptions.push_back(parse_port_disruption(disruption_item, filename));
        }
    } catch (const std::runtime_error& e) {
        cJSON_Delete(json);
        throw std::runtime_error(std::string("Error parsing JSON parameters: ") + e.what());
    }

    cJSON_Delete(json);
    return params;
}
