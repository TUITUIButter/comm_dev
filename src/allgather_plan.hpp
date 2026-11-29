#pragma once

#include "allgather.hpp"

#include <bitset>

namespace comm::detail {

using Real = long double;
using Row = std::vector<unsigned>;
constexpr unsigned cards = 8, blades = 8, pods = 16;
using PodBlades = std::array<Row, pods>;
using Peers = std::array<Row, 4>;
inline unsigned popcount(unsigned mask) { return std::bitset<32>(mask).count(); }

struct ClusterFabric {
    Real l1_bridge, bridge_leaf, leaf_spine; // B/us, first two per blade, last per pair of Leaves
    unsigned blades_per_leaf;
};

struct Fabric {
    Real direct, access, pod, global; // B/us: one directed pair, one card, two per-blade cuts
    std::array<Real, 4> latency;
    Real launch;
    std::optional<ClusterFabric> cluster;
};

struct RankRole {
    unsigned blade_role, slot, copies;
    unsigned mesh_peers{};                       // in this rank's own group and blade
    unsigned in_group{}, on_blade{}, in_pod{};   // copies in the three reported scopes
    unsigned in_superpod{};
};

struct PortUse { unsigned id, units; };
struct Route {
    unsigned src, dst;
    Hop hop;
    unsigned targets_per_sender;
    std::vector<PortUse> ports;
};

struct Plan {
    std::vector<RankRole> ranks;
    Row blade_copies;                         // physical blades in each resource class
    Row leaf_copies, blade_leaf;               // Leaf pairs serving aligned blocks of blades
    std::vector<Row> group_blades;             // rank roles on a blade for one group, with multiplicity
    std::vector<Route> routes;
    std::vector<std::array<Row, 2>> forward;   // PoD and SuperPoD fanouts at each receiving role
    unsigned view{}, active_blades{}, active_pods{}, active_superpods{1}, pod_shapes{};
    std::vector<Real> capacity;                // summed over equivalent physical resources
    std::vector<Row> routes_using_port;

    unsigned branch_port(unsigned blade, Hop hop) const {
        return 2 * (ranks.size() + (hop - pod_fabric) * blade_copies.size() + blade);
    }
    unsigned bridge_leaf_port(unsigned blade) const { return branch_port(blade, cluster_fabric) + 2 * blade_copies.size(); }
    unsigned leaf_spine_port(unsigned blade) const { return 2 * (ranks.size() + 4 * blade_copies.size() + blade_leaf[blade]); }
    void init_ports(const Fabric& fabric);
    void add_route(unsigned src, unsigned dst, Hop hop, unsigned fanout);
};

Fabric read_fabric(const Topology& topology);
Row ordered_blades(const RankDomain& group, unsigned pod);
Peers initial_peers(const RankDomain& group, const PodBlades& occupied, unsigned rank,
                    unsigned blade_slot, unsigned card_slot);
Plan make_plan(const RankDomain& domain, unsigned view, const Fabric& fabric, Peers* peers);
Plan isolated_plan(const RankDomain& domain, const Fabric& fabric, AllGatherResult& out, bool trace);
Plan partition_plan(const RankDomain& active, const std::vector<RankDomain>& groups, const Fabric& fabric,
                    AllGatherResult& out, bool trace);
void solve_plan(const Plan& plan, const Fabric& fabric, AllGatherResult& result, bool timeline);

} // namespace comm::detail
