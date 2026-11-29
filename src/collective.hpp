#pragma once

#include "topology.hpp"

#include <array>
#include <memory>

namespace comm {

enum class Collective { reduce_scatter, allreduce, all_to_all, moe_all_to_allv };
std::string_view name(Collective op);
std::vector<unsigned> ordered_ranks(std::string_view ranges);

struct CollectiveRequest {
    Collective op = Collective::reduce_scatter;
    Count input_bytes{};                         // whole input on each rank
    std::string dtype = "float32";               // reductions only
    bool same_buffer = false;
    bool timeline = false;
    std::optional<unsigned> view_rank;           // member of the observed group; default first ordinal
    std::optional<long double> hbm_GBps, sum_elements_per_us, premul_elements_per_us;
};

struct CollectiveWork {
    std::array<Count, 4> messages{};
    std::array<long double, 4> network_bytes{};  // per hop, inner to outer; MoE uses expected bytes
    long double copy_bytes{}, hbm_bytes{};
    Count sum_additions{}, premul_elements{};
};

struct CollectiveInterval {
    long double begin_us{}, end_us{};
    std::array<Count, 4> world_messages_in_service{};
    std::array<long double, 4> world_network_GBps{};
    // Highest utilization of any modeled physical cut in each resource family.
    std::map<std::string,long double> peak_utilization;
};

struct CollectiveResult {
    unsigned groups{}, group_size{}, view_rank{};
    std::array<long double,4> card_tx_bytes{}, card_rx_bytes{};
    std::string compression;
    std::size_t planned_actions{}, route_classes{}, event_intervals{};
    CollectiveWork group, world;
    long double startup_us{}, group_elapsed_us{}, round_elapsed_us{};
    std::optional<long double> group_barrier_us, hbm_GBps, sum_elements_per_us;
    std::vector<CollectiveInterval> timeline;
    std::vector<long double> output_ready_us;    // seed group, in caller's order
};

// Nonzero world: simultaneous groups covering [0, world). Zero: isolated seed.
// Planning fixes the ordered domain, workload, and capacities. solve() is reentrant.
class CollectivePlan {
public:
    CollectivePlan(const Topology& topo, unsigned world, const std::vector<unsigned>& seed,
                   const CollectiveRequest& request);
    // Complete ordered partition, for placements that cannot be inferred by translation.
    CollectivePlan(const Topology& topo, unsigned world, const std::vector<std::vector<unsigned>>& groups,
                   unsigned observed_group, const CollectiveRequest& request);
    CollectiveResult solve() const;
private:
    struct State;
    std::shared_ptr<const State> state_;
};

} // namespace comm
