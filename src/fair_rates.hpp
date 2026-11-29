#pragma once

#include "allgather_plan.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>

namespace comm::detail {

// Progressive filling over the directional ports of each route. A rate is per P2P
// message, so a cohort of k simultaneous messages consumes k times that rate.
template<class Network, class Flows>
std::vector<Real> fair_rates(const Network& p, const Flows& flows) {
    std::vector<Real> rates(flows.size()), remaining = p.capacity;
    std::vector<Count> weight(remaining.size());
    for (unsigned i = 0; i < flows.size(); ++i)
        for (auto port : p.routes[i].ports) weight[port.id] += flows[i].messages * port.units;
    using Limit = std::pair<Real, unsigned>;  // lower bound on the next bottleneck rate
    std::priority_queue<Limit, std::vector<Limit>, std::greater<Limit>> limits;
    for (unsigned port = 0; port < weight.size(); ++port)
        if (weight[port]) limits.emplace(remaining[port] / weight[port], port);
    while (!limits.empty()) {
        auto [bound, port] = limits.top();
        limits.pop();
        if (weight[port] == 0) continue;
        // Freezing a flow on another port can only increase this port's fair share.
        // Keep one heap entry per port and refresh it only when it might limit a flow.
        const Real rate = std::max(bound, remaining[port] / weight[port]);
        if (!limits.empty() && rate > limits.top().first) {
            limits.emplace(rate, port);
            continue;
        }
        for (auto i : p.routes_using_port[port]) {
            Count messages = flows[i].messages;
            if (!messages || rates[i] != 0) continue;
            rates[i] = rate;
            for (auto k : p.routes[i].ports) {
                const Count load = messages * k.units;
                remaining[k.id] -= rate * load;
                weight[k.id] -= load;
            }
        }
    }
    return rates;
}

inline bool due(Real deadline, Real now) {
    return deadline <= now || (std::isfinite(deadline) &&
           deadline - now <= 8 * std::numeric_limits<Real>::epsilon() * std::abs(now));
}

} // namespace comm::detail
