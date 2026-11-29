#include "collective_graph.hpp"
#include "fair_rates.hpp"

#include <stdexcept>

namespace comm::detail {

Count checked_product(Count a, Count b) {
    if (b && a > std::numeric_limits<Count>::max() / b)
        throw std::overflow_error("collective byte or message count exceeds uint64");
    return a * b;
}

Count checked_add(Count a, Count b) {
    if (a > std::numeric_limits<Count>::max() - b)
        throw std::overflow_error("collective byte or message count exceeds uint64");
    return a + b;
}

ActionId ActionGraph::append(unsigned route, Count bytes, Count copies, const std::vector<ActionId>& after) {
    ActionId id = actions.size();
    actions.push_back({route, bytes, copies, 0, {}});
    for (auto pred : after) {
        if (pred == ready) continue;
        actions[pred].successors.push_back(id);
        ++actions[id].predecessors;
    }
    return id;
}

CollectiveResult ActionGraph::run() const {
    struct RouteService {
        Count messages{};
        Real served{}, deadline{};
        // Finishing order is by per-message service target, including unequal payloads.
        std::map<Real, std::vector<ActionId>> targets;
    };
    auto result = metadata;
    if (bytes_per_work_unit != 1) {
        for (auto* card : {&result.card_tx_bytes, &result.card_rx_bytes})
            for (auto& bytes : *card) bytes *= bytes_per_work_unit;
        for (auto* work : {&result.group, &result.world}) {
            for (auto& bytes : work->network_bytes) bytes *= bytes_per_work_unit;
            work->copy_bytes *= bytes_per_work_unit;
            work->hbm_bytes *= bytes_per_work_unit;
        }
    }
    result.planned_actions = actions.size();
    result.route_classes = routes.size();
    std::vector<RouteService> flows(routes.size());
    std::vector<std::size_t> pending;
    std::vector<Real> completed(actions.size());
    std::vector<ActionId> unlocked;
    std::map<Real, std::vector<ActionId>> arrivals;
    for (ActionId i = 0; i < actions.size(); ++i) {
        pending.push_back(actions[i].predecessors);
        if (!pending.back()) unlocked.push_back(i);
    }
    auto complete = [&](ActionId i, Real now) {
        completed[i] = now;
        for (auto child : actions[i].successors)
            if (--pending[child] == 0) unlocked.push_back(child);
    };
    const Real inf = std::numeric_limits<Real>::infinity();
    Real now = 0;
    std::size_t finished = 0;
    while (finished < actions.size()) {
        while (!arrivals.empty() && due(arrivals.begin()->first, now)) {
            for (auto i : arrivals.begin()->second) { complete(i, now); ++finished; }
            arrivals.erase(arrivals.begin());
        }
        while (!unlocked.empty()) {
            auto i = unlocked.back();
            unlocked.pop_back();
            const auto& a = actions[i];
            if (!a.bytes || routes[a.route].ports.empty()) {
                complete(i, now);
                ++finished;
                continue;
            }
            auto& f = flows[a.route];
            // A drained route starts a new service epoch, preserving small later jobs.
            if (!f.messages) f.served = 0;
            f.targets[f.served + a.bytes * bytes_per_work_unit].push_back(i);
            f.messages = checked_add(f.messages, a.copies);
        }
        if (finished == actions.size()) break;
        auto rates = fair_rates(*this, flows);
        Real next = arrivals.empty() ? inf : arrivals.begin()->first;
        for (unsigned j = 0; j < flows.size(); ++j) {
            auto& f = flows[j];
            if (!f.messages) continue;
            if (!(rates[j] > 0)) throw std::logic_error("active collective action has no service rate");
            f.deadline = now + std::max(Real{0}, f.targets.begin()->first - f.served) / rates[j];
            next = std::min(next, f.deadline);
        }
        if (!std::isfinite(next)) throw std::runtime_error("unreachable collective action or time outside numeric range");
        if (next > now) ++result.event_intervals;
        if (trace && next > now) {
            auto& interval = result.timeline.emplace_back();
            interval.begin_us = result.startup_us + now;
            interval.end_us = result.startup_us + next;
            std::vector<Real> load(capacity.size());
            for (unsigned j = 0; j < flows.size(); ++j) {
                if (!flows[j].messages) continue;
                Real total = rates[j] * flows[j].messages;
                for (auto u : routes[j].ports) load[u.id] += total * u.units;
                if (auto h = routes[j].network_tier) {
                    interval.world_messages_in_service[*h] = checked_add(interval.world_messages_in_service[*h],
                        checked_product(flows[j].messages,timeline_copies));
                    interval.world_network_GBps[*h] += total * timeline_copies / 1000;
                }
            }
            for (unsigned p = 0; p < load.size(); ++p) if (load[p] > 0) {
                auto& peak = interval.peak_utilization[port_families[p]];
                peak = std::max(peak,load[p]/capacity[p]);
            }
        }
        for (unsigned j = 0; j < flows.size(); ++j) {
            auto& f = flows[j];
            if (!f.messages) continue;
            f.served += rates[j] * (next - now);
            if (!due(f.deadline, next)) continue;
            auto first = f.targets.begin();
            // Snap only the finishing cohort. Later targets on this route may be much smaller.
            f.served = std::max(f.served, first->first);
            auto& arrived = arrivals[next + routes[j].latency];
            for (auto i : first->second) {
                f.messages -= actions[i].copies;
                arrived.push_back(i);
            }
            f.targets.erase(first);
        }
        now = next;
    }
    result.round_elapsed_us = result.startup_us + now;
    result.group_elapsed_us = result.startup_us;
    for (const auto& list : outputs) {
        Real t = 0;
        for (auto i : list) if (i != ready) t = std::max(t, completed[i]);
        result.output_ready_us.insert(result.output_ready_us.end(),result.group_size / outputs.size(),result.startup_us + t);
        result.group_elapsed_us = std::max(result.group_elapsed_us, result.output_ready_us.back());
    }
    if (result.group_barrier_us)
        result.group_barrier_us = result.startup_us + (group_barrier == ready ? 0 : completed[group_barrier]);
    return result;
}

} // namespace comm::detail
