#include "allgather_plan.hpp"

#include <algorithm>
#include <stdexcept>

namespace comm {
namespace {
using namespace detail;

AllGatherResult world_query(const Topology& topo, unsigned world, unsigned view) {
    if (!world || world > topo.xpu_count() || world > RankDomain::max_ranks)
        throw std::invalid_argument("world size exceeds the physical topology or is zero");
    if (view >= world) throw std::invalid_argument("view rank is outside the active world");
    AllGatherResult out;
    out.world_size = world;
    out.view_rank = view;
    return out;
}

Plan axis_plan(unsigned mask, const Fabric& fabric, AllGatherResult& out, bool trace, bool isolated) {
    const std::array<unsigned, 4> fields{mask & 7u, mask & 56u, mask & 960u, mask & ~1023u};
    const unsigned c = 1u << popcount(fields[mesh]);
    const unsigned b = 1u << popcount(fields[pod_fabric]);
    const unsigned d = 1u << popcount(fields[global_fabric]);
    const unsigned s = 1u << popcount(fields[cluster_fabric]);
    const unsigned view = out.view_rank, world = out.world_size;
    out.member_mask = mask;
    out.group_first_rank = view & ~mask;
    Plan p;
    p.active_blades = b * d * s;
    p.active_pods = d * s;
    p.active_superpods = s;
    p.pod_shapes = 1;
    // All world cards have the same per-card sends and arrivals. Each physical
    // blade contributes its bandwidth once and each sender contributes its own
    // group's fanout. Partial last blades are possible here only for mesh-only groups.
    p.blade_copies = {isolated ? p.active_blades : (world + cards - 1) / cards};
    auto local_count = [&](unsigned unit, unsigned per_group) {
        return isolated ? per_group : std::min(unit, world - view / unit * unit);
    };
    p.ranks.push_back({0, 0, world, c - 1, out.ranks, local_count(cards, c),
                       local_count(64, c*b), local_count(1024, c*b*d)});
    if (fabric.cluster) {
        const unsigned leaf_span = cards * fabric.cluster->blades_per_leaf;
        p.leaf_copies = {isolated ? (1u << popcount(mask & ~(leaf_span - 1))) : (world + leaf_span - 1) / leaf_span};
        p.blade_leaf = {0};
    }
    p.group_blades.emplace_back(c, 0u);
    p.init_ports(fabric);
    p.add_route(0, 0, pod_fabric, b - 1);
    p.add_route(0, 0, global_fabric, d - 1);
    p.add_route(0, 0, cluster_fabric, s - 1);
    if (trace) {
        for (unsigned h = 0; h < fields.size(); ++h) {
            auto& peers = out.initial_peers[h];
            for (unsigned bits = fields[h]; bits; bits = (bits - 1) & fields[h])
                peers.push_back(view ^ bits);
            std::sort(peers.begin(), peers.end());
        }
    }
    return p;
}

// For a non-wrapping translated pattern, its minimum must occupy the first
// uncovered rank. This determines the next copy uniquely, including when the
// supplied seed is in the middle of the world.
std::vector<RankDomain> translated_groups(const RankDomain& seed, unsigned first, unsigned world) {
    Row offsets;
    for (auto [start, last] : seed.ranges())
        for (unsigned r = start; r <= last; ++r) offsets.push_back(r - first);
    std::vector<bool> used(world);
    std::vector<RankDomain> groups;
    bool seed_found = false;
    for (unsigned base = 0; base < world; ++base) {
        if (used[base]) continue;
        seed_found |= base == first;
        auto& group = groups.emplace_back();
        for (auto offset : offsets) {
            const unsigned r = base + offset;
            if (r >= world || used[r])
                throw std::invalid_argument("seed translations cannot cover the world; specify the partition with --groups");
            used[r] = true;
            group.add_range(r, r);
        }
    }
    if (!seed_found) throw std::invalid_argument("seed is not one of the inferred groups; specify --groups");
    return groups;
}

Plan infer_plan(const RankDomain& seed, const Fabric& fabric, AllGatherResult& out, bool trace) {
    const unsigned world_size = out.world_size;
    const unsigned first = seed.first_rank();
    if (seed.last_rank() >= world_size) throw std::invalid_argument("seed rank is outside the active world");
    const auto mask = seed.varying_bits();
    out.ranks = seed.size();
    if (world_size % out.ranks) throw std::invalid_argument("group size must divide world size");
    out.group_count = world_size / out.ranks;
    const unsigned aligned_bits = (world_size & (0u - world_size)) - 1;
    if (out.ranks == (1u << popcount(mask)) && !(mask & ~aligned_bits))
        return axis_plan(mask, fabric, out, trace, false);
    if (out.group_count == 1) return isolated_plan(seed, fabric, out, trace);
    return partition_plan(RankDomain::prefix(world_size), translated_groups(seed, first, world_size), fabric, out, trace);
}

} // namespace

detail::Plan detail::isolated_plan(const RankDomain& domain, const Fabric& fabric, AllGatherResult& out, bool trace) {
    out.group_first_rank = domain.first_rank();
    if (domain.size() == (1u << popcount(domain.varying_bits())))
        return axis_plan(domain.varying_bits(), fabric, out, trace, true);
    if (!fabric.cluster) return make_plan(domain, out.view_rank, fabric, trace ? &out.initial_peers : nullptr);
    return partition_plan(domain, {domain}, fabric, out, trace);
}

struct WorldAllGatherPlan::State {
    AllGatherResult metadata;
    detail::Fabric fabric;
    detail::Plan plan;
    bool trace;

    State(const Topology& topo, unsigned world, const RankDomain& seed, unsigned view, bool timeline)
        : metadata(world_query(topo, world, view)), fabric(detail::read_fabric(topo)),
          plan(infer_plan(seed, fabric, metadata, timeline)), trace(timeline) {}

    State(const Topology& topo, unsigned world, const std::vector<RankDomain>& groups, unsigned view, bool timeline)
        : metadata(world_query(topo, world, view)), fabric(detail::read_fabric(topo)),
          plan(detail::partition_plan(RankDomain::prefix(world), groups, fabric, metadata, timeline)), trace(timeline) {}
};

WorldAllGatherPlan::WorldAllGatherPlan(const Topology& topo, unsigned world, const RankDomain& seed,
                                       unsigned view, bool timeline)
    : state_(std::make_shared<State>(topo, world, seed, view, timeline)) {}

WorldAllGatherPlan::WorldAllGatherPlan(const Topology& topo, unsigned world, const std::vector<RankDomain>& groups,
                                       unsigned view, bool timeline)
    : state_(std::make_shared<State>(topo, world, groups, view, timeline)) {}

AllGatherResult WorldAllGatherPlan::solve(Count bytes) const {
    auto out = state_->metadata;
    out.input_bytes = bytes;
    if (!bytes) out.initial_peers = {};
    detail::solve_plan(state_->plan, state_->fabric, out, state_->trace);
    return out;
}

AllGatherResult atlas_allgather_world(const Topology& topology, unsigned world_size, const RankDomain& seed,
                                      Count bytes, unsigned view, bool timeline) {
    return WorldAllGatherPlan(topology, world_size, seed, view, timeline && bytes).solve(bytes);
}

AllGatherResult atlas_allgather_world(const Topology& topology, unsigned world_size,
                                      const std::vector<RankDomain>& groups, Count bytes, unsigned view, bool timeline) {
    return WorldAllGatherPlan(topology, world_size, groups, view, timeline && bytes).solve(bytes);
}

} // namespace comm
