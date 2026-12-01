#pragma once
#include <string>

struct PortSamplingChange {
    std::string port_name;
    double new_probability;
    int delta_port_service_change;
};
