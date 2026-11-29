#include "allgather_plan.hpp"

#include <algorithm>
#include <stdexcept>

namespace comm::detail {

Fabric read_fabric(const Topology& topology) {
    const auto& h = topology.hierarchy();
    const auto& config = topology.config();
    const bool cluster = h.size() == 4;
    if ((!cluster && h.size() != 3) || h[0].name != "node" || h[1].name != "pod" ||
        h[2].name != (cluster ? "superpod" : "network") || h[0].xpus_per_unit != cards ||
        h[1].xpus_per_unit != 64 || h[2].xpus_per_unit != 1024 ||
        h[0].connections.size() != (cluster ? 3u : 2u) || h[1].connections.size() != 1 ||
        h[2].connections.size() != 1 || topology.xpu_count() > RankDomain::max_ranks ||
        (cluster && (h[3].name != "cluster" || h[3].connections.size() != 3)))
        throw std::invalid_argument("allgather expects an Atlas SuperPoD or an Atlas Leaf-Spine cluster");
    if (!config.resource_pools.empty()) throw std::invalid_argument("extra resource pools are unsupported by this Atlas model");

    // Match resolved physical endpoints, including the two local 1825 indices and
    // the disjoint Leaf ranges. links already contains the parallel-port multiplicity.
    auto bandwidth = [&](unsigned level, const char* src_unit, const char* src, Count src_first, Count sources,
                         const char* dst, Count dst_first, Count targets, Wiring type, Count replicas) -> Real {
        const auto& g = h[level];
        const auto& unit = config.units.at(g.name);
        for (std::size_t i = 0; i < g.connections.size(); ++i) {
            const auto& rule = unit.connections[i];
            const auto& link = g.connections[i];
            if (link.src.declaring_unit != src_unit || link.src.component != src || link.src.devices.first != src_first ||
                link.tar.declaring_unit != g.name || link.tar.component != dst || link.tar.devices.first != dst_first)
                continue;
            if (rule.type != type || !rule.full_duplex || rule.pairing != Pairing::all ||
                link.src.count != sources || link.tar.count != targets || !link.links || link.links % replicas ||
                (cluster && (!rule.src.indices.empty() || !rule.tar.indices.empty())) ||
                (cluster && type == Wiring::clos && rule.plane_num != 8) ||
                (type == Wiring::grouped && (link.src.devices.count != 1 ||
                 rule.group_size != std::make_pair(Count{64}, Count{1}))))
                throw std::invalid_argument("unexpected Atlas wiring in " + g.name + ": " + src + " -> " + dst);
            return (link.links / replicas) * static_cast<Real>(rule.port_gigabytes_per_second) * 1000 *
                   rule.utilization.value_or(config.communication.bandwidth_utilization);
        }
        throw std::invalid_argument("missing Atlas wiring " + std::string(src) + " -> " + dst);
    };
    const auto l1 = config.units.at("node").devices.at("SWITCH_L1");
    const auto& overheads = config.communication.overheads_us;
    Fabric f{bandwidth(0, "node", "NPU", 0, 8, "NPU", 0, 8, Wiring::fullmesh, 28),
             bandwidth(0, "node", "NPU", 0, 8, "SWITCH_L1", 0, l1, Wiring::clos, 8),
             bandwidth(1, "node", "SWITCH_L1", 0, 8*l1, "SWITCH_L2", 0,
                       config.units.at("pod").devices.at("SWITCH_L2"), Wiring::clos, 8),
             bandwidth(2, "node", "SWITCH_L1", 0, 128*l1, "5808", 0,
                       config.units.at(h[2].name).devices.at("5808"), Wiring::clos, 128),
             {h[0].p2p_latency_us, h[1].p2p_latency_us, h[2].p2p_latency_us, 0},
             overheads.count("allgather") ? overheads.at("allgather") : 0, std::nullopt};
    if (cluster) {
        const auto nodes = h[0].instances, pairs = nodes / 64;
        const auto& devices = config.units.at("cluster").devices;
        if (l1 != 8 || config.units.at("node").devices.at("1825") != 2 || devices.at("Leaf") != 2*pairs)
            throw std::invalid_argument("expected four of eight L1 planes and two 1825/Leaf banks");
        const auto down = bandwidth(0, "node", "SWITCH_L1", 0, 4, "1825", 0, 2, Wiring::fullmesh, 1);
        const auto a = bandwidth(3, "node", "1825", 1, nodes, "Leaf", 0, pairs, Wiring::grouped, nodes);
        const auto b = bandwidth(3, "node", "1825", 0, nodes, "Leaf", pairs, pairs, Wiring::grouped, nodes);
        const auto up = bandwidth(3, "cluster", "Leaf", 0, 2*pairs, "Spine", 0, devices.at("Spine"),
                                  Wiring::fullmesh, pairs);
        // Both banks carry exactly half of every cluster message under uniform striping.
        f.cluster = ClusterFabric{down, 2*std::min(a, b), up, 64};
        f.latency[cluster_fabric] = h[3].p2p_latency_us;
    }
    return f;
}

} // namespace comm::detail
