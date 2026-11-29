#pragma once

#include "topology.hpp"

#include <array>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace comm {

// Physical Atlas rank = 1024 * superpod + 64 * pod_in_superpod + 8 * blade_in_pod + card.
class RankDomain {
public:
    static constexpr unsigned max_ranks = 131072;
    static RankDomain prefix(unsigned size);
    static RankDomain parse(std::string_view ranges); // e.g. "0-7,64-71,130" or "0-130048:1024"
    void add_range(unsigned first, unsigned last);    // inclusive, disjoint
    bool contains(unsigned rank) const;
    unsigned blade_mask(unsigned blade) const;
    unsigned size() const { return size_; }
    unsigned first_rank() const;
    unsigned last_rank() const;
    unsigned varying_bits() const { return varying_; }
    const std::vector<std::pair<unsigned, unsigned>>& ranges() const { return ranges_; } // inclusive
private:
    std::vector<std::pair<unsigned, unsigned>> ranges_;
    unsigned size_{}, varying_{};
};

enum Hop : unsigned { mesh, pod_fabric, global_fabric, cluster_fabric };
struct Traffic {
    // Coefficients of S bytes, per physical representative, in each direction.
    std::array<Count, 4> tx{}, rx{};
};

struct FabricInterval {
    long double begin_us, end_us;
    std::array<Count, 3> tx_flows{}, rx_flows{};             // PoD, SuperPoD, cluster
    std::array<long double, 3> tx_GBps{}, rx_GBps{};         // decimal GB/s
    std::array<bool, 12> saturated{};                       // TX/RX per directional resource
};

struct MeshRelease {
    long double ready_us, drain_us;                         // drain if no further blocks arrive
    Count blocks_per_peer, peers;
};

struct AllGatherResult {
    unsigned ranks{}, view_rank{}, active_blades{}, active_pods{}, active_superpods{};
    bool cluster_topology{};
    unsigned rank_roles{}, blade_roles{}, pod_shapes{}, fabric_routes{};
    Count input_bytes{}, p2p_messages{};
    Traffic card, blade, pod, superpod;                     // physical unit boundary crossings
    long double startup_us{}, elapsed_us{};
    std::array<long double, 4> last_arrival_us{};
    std::array<std::vector<unsigned>, 4> initial_peers;     // physical destinations for view_rank, with timeline
    std::vector<FabricInterval> fabric_timeline;
    std::vector<MeshRelease> mesh_releases;
    // elapsed_us and p2p_messages refer to the group containing view_rank.
    // Each physical unit boundary includes traffic from every concurrent group on that unit.
    unsigned world_size{}, group_count{}, group_first_rank{};
    Count world_p2p_messages{};
    long double round_elapsed_us{};
    std::optional<unsigned> member_mask;  // for bit-axis tiling, rank & ~mask identifies a group
};

// Atlas SuperPoD and Atlas cluster. Rates and delays come from the input topology.
AllGatherResult atlas_allgather(const Topology& topology, const RankDomain& domain, Count input_bytes,
                                unsigned view_rank, bool timeline = false);

// Simultaneous equal-size AllGathers on physical ranks [0, world_size).
// Infer a partition from a seed group, or supply the complete partition explicitly.
AllGatherResult atlas_allgather_world(const Topology& topology, unsigned world_size, const RankDomain& seed,
                                      Count input_bytes, unsigned view_rank, bool timeline = false);
AllGatherResult atlas_allgather_world(const Topology& topology, unsigned world_size,
                                      const std::vector<RankDomain>& groups, Count input_bytes,
                                      unsigned view_rank, bool timeline = false);

// Reuse the immutable route/resource plan when evaluating different payloads.
class WorldAllGatherPlan {
public:
    WorldAllGatherPlan(const Topology& topology, unsigned world_size, const RankDomain& seed,
                       unsigned view_rank, bool timeline = false);
    WorldAllGatherPlan(const Topology& topology, unsigned world_size, const std::vector<RankDomain>& groups,
                       unsigned view_rank, bool timeline = false);
    AllGatherResult solve(Count input_bytes) const;
private:
    struct State;
    std::shared_ptr<const State> state_;
};

} // namespace comm
