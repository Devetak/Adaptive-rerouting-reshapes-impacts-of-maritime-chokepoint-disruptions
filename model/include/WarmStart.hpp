#pragma once

#include <istream>
#include <optional>
#include <ostream>

class Simulation;

class WarmStartSerializer {
public:
  static void write(const Simulation &simulation, std::ostream &output);
  static void read(Simulation &simulation, std::istream &input,
                   std::optional<unsigned int> reseed);
};
