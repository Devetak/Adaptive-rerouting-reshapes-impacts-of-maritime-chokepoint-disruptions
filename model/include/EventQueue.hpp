#pragma once
#include "Event.hpp"
#include <memory>
#include <utility>
#include <vector>

struct EventCompare {
  bool operator()(const Event &a, const Event &b) const {
    return a.timestamp > b.timestamp;
  }
};

class EventQueue {
public:
  void push(const Event &event);
  Event pop();
  const Event &top() const;
  bool empty() const;
  size_t size() const;
  void removeIf(std::function<bool(const Event &)> predicate);
  std::vector<Event> getAllEvents() const;
  std::vector<Event> getHeapForWarmStart() const { return heap_; }
  void restoreHeapForWarmStart(std::vector<Event> events) {
    heap_ = std::move(events);
  }

private:
  std::vector<Event> heap_;
};
