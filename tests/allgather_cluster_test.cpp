#include "allgather.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace comm;

namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
void near(long double actual, long double expected) {
    if (std::abs(actual - expected) > 1e-11L * std::max(1.0L, std::abs(expected)))
        throw std::runtime_error("expected " + std::to_string(static_cast<double>(expected)) +
                                 ", got " + std::to_string(static_cast<double>(actual)));
}

RankDomain axes(unsigned c, unsigned b, unsigned d, unsigned s) {
    RankDomain seed;
    for (unsigned sp = 0; sp < s; ++sp)
        for (unsigned pod = 0; pod < d; ++pod)
            for (unsigned blade = 0; blade < b; ++blade) {
                unsigned r = sp*1024 + pod*64 + blade*8;
                seed.add_range(r, r+c-1);
            }
    return seed;
}

void native_cluster(const Topology& topo) {
    const auto& h = topo.hierarchy();
    check(topo.xpu_count() == 131072 && h.size() == 4 && h[0].instances == 16384 &&
          h[1].instances == 2048 && h[2].instances == 128, "cluster hierarchy");
    check(h[0].connections[2].links == 8 && h[3].connections[0].links == 16384 &&
          h[3].connections[1].links == 16384 && h[3].connections[2].links == 65536, "cluster wiring counts");
    const auto cross = axes(1,1,1,128);
    const auto stride = RankDomain::parse("0-130048:1024");
    check(stride.ranges() == cross.ranges() && stride.size() == 128 && stride.varying_bits() == 130048,
          "high-rank stride parsing");
    const auto joined = RankDomain::parse("131070-131071,130048,130050-130052,130049");
    check(joined.ranges().size() == 2 && joined.first_rank() == 130048 && joined.last_rank() == 131071 &&
          joined.blade_mask(130048/8) == 31 && joined.size() == 7, "sparse range union");
    for (Count bytes : {Count{1}, Count{1048576}, Count{1} << 40}) {
        const auto solo = atlas_allgather(topo, cross, bytes, 0, true);
        const auto full = atlas_allgather_world(topo, 131072, cross, bytes, 131071, true);
        near(solo.elapsed_us, 1 + 127*static_cast<long double>(bytes)/224000);
        near(full.elapsed_us, 1 + 127*static_cast<long double>(bytes)/28000);
        near(full.round_elapsed_us, full.elapsed_us);
        near(solo.fabric_timeline.front().tx_GBps[2], 224);
        near(full.fabric_timeline.front().rx_GBps[2], 28);
        check(full.initial_peers[cluster_fabric].size() == 127 && full.initial_peers[cluster_fabric][0] == 1023 &&
              full.world_p2p_messages == 16646144 && full.p2p_messages == 16256 &&
              full.superpod.tx[cluster_fabric] == 1024*127 && full.pod.rx[cluster_fabric] == 64*127,
              "group/physical scope accounting");
    }
    const auto contiguous = RankDomain::prefix(128);
    near(atlas_allgather_world(topo, 131072, contiguous, 1048576, 131071).elapsed_us, 323.99885714285714L);
    unsigned shapes = 0;
    for (unsigned c : {1u,2u,4u,8u}) for (unsigned b : {1u,2u,4u,8u}) {
        for (unsigned d : {1u,2u,4u,8u,16u}) {
            if (c*b*d > 128) continue;
            const unsigned s = 128/(c*b*d);
            const auto seed = axes(c,b,d,s);
            const WorldAllGatherPlan plan(topo, 131072, seed, 98205);
            auto r = plan.solve(1048576);
            check(r.group_count == 1024 && r.active_superpods == s && r.rank_roles == 1 &&
                  r.fabric_routes == unsigned(b>1)+unsigned(d>1)+unsigned(s>1), "unfolded regular world");
            const std::array<Count,4> traffic{(c-1)*b*d*s, (b-1)*d*s, (d-1)*s, s-1};
            check(r.card.tx == traffic && r.card.rx == traffic && r.world_p2p_messages == 16646144,
                  "incomplete four-level dissemination");
            ++shapes;
        }
    }
    check(shapes == 70, "expected all 128P shapes");
    auto huge = atlas_allgather_world(topo, 131072, RankDomain::prefix(131072), 1, 0);
    check(huge.world_p2p_messages == Count{131072}*131071, "world traffic overflow");
}

void physical_limits(const Topology& topo) {
    const auto mixed = RankDomain::parse("0,8,1024,1032");
    const auto r = atlas_allgather(topo, mixed, 448000, 0, true);
    near(r.fabric_timeline.front().tx_GBps[0], 448.0L/3);
    near(r.fabric_timeline.front().tx_GBps[2], 448.0L/3);
    near(r.elapsed_us, 6); // equal first sends take 3 us; global arrival releases another PoD send
    near(atlas_allgather_world(topo, 131072, mixed, 448000, 0).elapsed_us, 20);
    const auto pair = RankDomain::parse("0,1024");
    auto cfg = topo.config();
    cfg.units.at("node").connections[2].port_gigabytes_per_second = 1;
    near(atlas_allgather(Topology(cfg), pair, 56000, 0).elapsed_us, 8);
    cfg = topo.config();
    cfg.units.at("cluster").connections[0].port_gigabytes_per_second = 28;
    for (auto& link : cfg.units.at("cluster").connections) link.latency_us = 7;
    cfg.communication.overheads_us["allgather"] = 3;
    near(atlas_allgather(Topology(cfg), pair, 56000, 0).elapsed_us, 11);
    cfg = topo.config();
    cfg.units.at("cluster").connections[2].port_gigabytes_per_second = 0.125;
    const Topology narrow_spine(cfg); // each pair of Leaves now has 32 GB/s to the Spines
    for (unsigned pod_step : {64,512}) {
        RankDomain g = RankDomain::parse("0,1024");
        g.add_range(pod_step, pod_step);
        g.add_range(1024+pod_step, 1024+pod_step);
        auto trace = atlas_allgather(narrow_spine, g, 1048576, 0, true).fabric_timeline.front();
        near(trace.tx_GBps[2], pod_step == 64 ? 16 : 32);
        check(trace.saturated[10], "Leaf-Spine TX bottleneck hidden");
    }
    cfg.units.at("cluster").connections[0].full_duplex = false;
    try { atlas_allgather(Topology(cfg), pair, 1, 0); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("unsupported wiring silently accepted");
}

void concurrent_cross_and_local(const Topology& topo) {
    // The eight cards of each of two blades form cross-SuperPoD pairs.
    // The remaining cards gather only with their immediate mesh neighbor.
    std::vector<RankDomain> groups;
    for (unsigned r = 0; r < 8; ++r) {
        auto& pair = groups.emplace_back();
        pair.add_range(r, r);
        pair.add_range(1024+r, 1024+r);
    }
    for (unsigned r = 8; r < 2048; r += 2)
        if (r < 1024 || r >= 1032) groups.emplace_back().add_range(r, r+1);
    const auto cross = atlas_allgather_world(topo, 2048, groups, 1048576, 0);
    const auto local = atlas_allgather_world(topo, 2048, groups, 1048576, 8);
    near(cross.elapsed_us, 1 + 1048576.0L/28000);
    near(local.elapsed_us, 1 + 1048576.0L/56000);
    near(local.round_elapsed_us, cross.elapsed_us);
    check(local.group_count == 1024 && local.world_p2p_messages == 2048, "concurrent group accounting");
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected native cluster topology");
        const auto topology = Topology::load(argv[1]);
        native_cluster(topology);
        physical_limits(topology);
        concurrent_cross_and_local(topology);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
