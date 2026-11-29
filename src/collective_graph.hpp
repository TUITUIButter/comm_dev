#pragma once

#include "collective.hpp"
#include "allgather_plan.hpp"

#include <limits>
#include <map>
#include <tuple>

namespace comm::detail {

using ActionId = std::size_t;
constexpr ActionId ready = std::numeric_limits<ActionId>::max(); // input present at launch
enum class ActionKind { send, copy, sum, premul, fence };

Count checked_product(Count a, Count b);
Count checked_add(Count a, Count b);

struct CollectiveRoute {
    std::vector<PortUse> ports;
    Real latency{};
    std::optional<unsigned> network_tier;
};

struct Action {
    unsigned route;
    Count bytes, copies;                         // copies sharing the same time and rate
    std::size_t predecessors{};
    std::vector<ActionId> successors;
};

struct ActionGraph {
    Real bytes_per_work_unit = 1;                // uniform MoE: E[bytes] for one src/dst cell
    bool trace = false;
    Count timeline_copies = 1;                   // identical replicas omitted by symmetry
    std::vector<std::string> port_families;
    std::vector<Real> capacity;
    std::vector<CollectiveRoute> routes;
    std::vector<Row> routes_using_port;
    std::vector<Action> actions;
    std::vector<std::vector<ActionId>> outputs;   // observed group; one list for symmetric rank roles
    ActionId group_barrier = ready;
    CollectiveResult metadata;
    ActionId append(unsigned route, Count bytes, Count copies, const std::vector<ActionId>& after);
    CollectiveResult run() const;
};

struct CollectiveFabric {
    Fabric atlas;
    unsigned blade_size{}, leaf_span{};
    Row unit_sizes;                              // ranks per physical unit, bottom up
    bool switched_local{};
    static CollectiveFabric read(const Topology& topo);
    unsigned tier(unsigned src, unsigned dst) const;
};

// Directed physical cuts used by all simultaneous groups. On an axis tiling each
// representative gets the exact fraction of its blade and Leaf pair it shares.
class CollectivePorts {
public:
    CollectivePorts(ActionGraph& graph, const CollectiveFabric& fabric, const CollectiveRequest& req,
                    unsigned elem, unsigned mask, unsigned world, bool axis, unsigned folded_mask);
    unsigned route(ActionKind kind, unsigned src = 0, unsigned dst = 0, unsigned tier = 0);
private:
    ActionGraph& g;
    const CollectiveFabric& f;
    const CollectiveRequest& request;
    unsigned elem, mask, world;
    bool axis;
    unsigned folded_mask;
    enum class Port { mesh_link, access, pod, global, bridge, bridge_leaf, leaf_spine, hbm, sum, premul };
    std::map<std::tuple<Port,unsigned,unsigned>, unsigned> ids;
    std::map<std::tuple<ActionKind,unsigned,unsigned,unsigned>, unsigned> cache;
    Real divisor(unsigned span) const;
    unsigned port(Port kind, unsigned unit, unsigned direction, Real capacity);
};

} // namespace comm::detail
