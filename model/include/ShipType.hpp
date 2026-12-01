#pragma once
#include <string>

enum class ShipType { GeneralCargo, Container, RoRo, DryBulk, Tanker, Default };

inline ShipType stringToShipType(const std::string& name) {
    if (name == "GeneralCargo") return ShipType::GeneralCargo;
    if (name == "Container") return ShipType::Container;
    if (name == "RoRo") return ShipType::RoRo;
    if (name == "DryBulk") return ShipType::DryBulk;
    if (name == "Tanker") return ShipType::Tanker;
    return ShipType::Default;
}

inline std::string shipTypeToString(ShipType type) {
    switch (type) {
        case ShipType::GeneralCargo:
            return "GeneralCargo";
        case ShipType::Container:
            return "Container";
        case ShipType::RoRo:
            return "RoRo";
        case ShipType::DryBulk:
            return "DryBulk";
        case ShipType::Tanker:
            return "Tanker";
        default:
            return "Default";
    }
}
