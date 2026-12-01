#include "EventQueue.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

void EventQueue::push(const Event& event) {
    heap_.push_back(event);
    std::push_heap(heap_.begin(), heap_.end(), EventCompare{});
}

Event EventQueue::pop() {
    if (heap_.empty()) {
        return Event(INFINITY, nullptr, EventType::NONE);
    }
    std::pop_heap(heap_.begin(), heap_.end(), EventCompare{});
    Event top = std::move(heap_.back());
    heap_.pop_back();
    return top;
}

const Event& EventQueue::top() const {
    static const Event dummy(INFINITY, nullptr, EventType::NONE);
    if (heap_.empty()) return dummy;
    return heap_.front();
}

bool EventQueue::empty() const { return heap_.empty(); }

size_t EventQueue::size() const { return heap_.size(); }

void EventQueue::removeIf(std::function<bool(const Event&)> predicate) {
    std::vector<Event> retained;
    while (!heap_.empty()) {
        std::pop_heap(heap_.begin(), heap_.end(), EventCompare{});
        Event event = std::move(heap_.back());
        heap_.pop_back();
        if (!predicate(event)) {
            retained.push_back(std::move(event));
            std::push_heap(retained.begin(), retained.end(), EventCompare{});
        }
    }
    heap_ = std::move(retained);
}

std::vector<Event> EventQueue::getAllEvents() const {
    if (heap_.size() > 10000000) {
        std::fprintf(stderr, "[FATAL] queue_.size() is unreasonably large: %zu\n", heap_.size());
        std::abort();
    }
    std::vector<Event> events;
    auto temp_heap = heap_;
    while (!temp_heap.empty()) {
        std::pop_heap(temp_heap.begin(), temp_heap.end(), EventCompare{});
        events.push_back(std::move(temp_heap.back()));
        temp_heap.pop_back();
    }
    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
        return a.timestamp < b.timestamp;
    });
    return events;
}
