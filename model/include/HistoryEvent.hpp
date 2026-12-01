#pragma once
#include <cstddef>
#include <forward_list>
#include <string>
#include <utility>

struct HistoryEvent {
    double timestamp;
    int id;
    std::string name;

    HistoryEvent(double ts, int i, const std::string& n) : timestamp(ts), id(i), name(n) {}
};

class HistoryLog {
   public:
    void add(double timestamp, int id, const std::string& name);
    void clear();
    void setPortMode(bool enabled);
    void resetToMarkovStates(double older_timestamp, int older_id, const std::string &older_name,
                             double newer_timestamp, int newer_id, const std::string &newer_name);
    void maybeTrim(int keep);

    size_t size() const { return size_; }

    std::pair<int, int> recentValidStates() const;

    const std::forward_list<HistoryEvent>& getEvents() const { return events_; }

    void printAfter(std::ostream& os, double cutoff_time) const;

    friend std::ostream& operator<<(std::ostream& os, const HistoryLog& log);

   private:
    bool port_mode_ = false;
    size_t size_ = 0;
    std::forward_list<HistoryEvent> events_;
};
