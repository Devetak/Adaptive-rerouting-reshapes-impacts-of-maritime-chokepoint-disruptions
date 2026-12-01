#include "HistoryEvent.hpp"

#include <iostream>
#include <vector>

void HistoryLog::add(double timestamp, int id, const std::string& name) {
    if (port_mode_ && id < 0) {
        return;
    }
    events_.emplace_front(timestamp, id, name);
    ++size_;
}

void HistoryLog::clear() {
    events_.clear();
    size_ = 0;
}

void HistoryLog::resetToMarkovStates(double older_timestamp, int older_id, const std::string &older_name,
                                     double newer_timestamp, int newer_id, const std::string &newer_name) {
    clear();
    add(older_timestamp, older_id, older_name);
    add(newer_timestamp, newer_id, newer_name);
}

void HistoryLog::setPortMode(bool enabled) { port_mode_ = enabled; }

void HistoryLog::maybeTrim(int keep) {
    if (keep <= 0) {
        clear();
        return;
    }
    if (size_ <= 100) {
        return;
    }

    auto prev = events_.before_begin();
    auto it = events_.begin();
    int kept = 0;
    while (it != events_.end() && kept < keep) {
        ++kept;
        ++prev;
        ++it;
    }

    if (it == events_.end()) {
        return;
    }
    events_.erase_after(prev, events_.end());
    size_ = static_cast<size_t>(keep);
}

std::pair<int, int> HistoryLog::recentValidStates() const {
    int newer = -1;
    for (const auto& event : events_) {
        if (event.id < 0) continue;
        if (newer < 0)
            newer = event.id;
        else
            return {event.id, newer};
    }
    return {-1, newer};
}

void HistoryLog::printAfter(std::ostream& os, double cutoff_time) const {
    std::vector<HistoryEvent> reversed(events_.begin(), events_.end());
    for (auto it = reversed.rbegin(); it != reversed.rend(); ++it) {
        if (it->timestamp >= cutoff_time) {
            os << "Timestamp: " << it->timestamp << ", ID: " << it->id << ", Name: " << it->name << '\n';
        }
    }
}

std::ostream& operator<<(std::ostream& os, const HistoryLog& log) {
    std::vector<HistoryEvent> reversed(log.events_.begin(), log.events_.end());
    for (auto it = reversed.rbegin(); it != reversed.rend(); ++it) {
        os << "Timestamp: " << it->timestamp << ", ID: " << it->id << ", Name: " << it->name << '\n';
    }
    return os;
}
