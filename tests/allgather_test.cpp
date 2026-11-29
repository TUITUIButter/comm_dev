#include "allgather.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace comm;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void near(long double actual, long double expected) {
    if (std::abs(actual - expected) > 1e-11L * std::max(1.0L, std::abs(expected)))
        throw std::runtime_error("expected " + std::to_string(static_cast<double>(expected)) +
                                 ", got " + std::to_string(static_cast<double>(actual)));
}
template<class Action> void rejects(Action action) {
    try { action(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected an invalid input to be rejected");
}

// Independent critical-path calculations for the five packed placements, with
// one us propagation delay. x is S on a direct 56 GB/s link, u is S at 224 GB/s.
long double packed_time(unsigned p, Count bytes) {
    const long double x = bytes / 56000.0L, u = x / 4;
    if (p == 8) return x + 1;
    if (p == 32 || p == 64) {
        unsigned other_blades = p / 8 - 1;
        return std::max(x, other_blades * u + 1) + other_blades * x + 1;
    }
    if (p == 128) {
        const auto foreign = u + 1;
        // Two equal seven-message batches use the same 224 GB/s PoD cut.
        const auto batch1_end = foreign < 7*u ? 14*u - foreign : 7*u;
        const auto batch2_end = std::max(foreign, 7*u) + 7*u;
        auto drain = std::max(x, foreign) + x;
        drain = std::max(drain, batch1_end + 1) + 7*x;
        return std::max(drain, batch2_end + 1) + 7*x + 1;
    }
    // 1024P: the first seven PoD messages finish before the fifteen global
    // messages. Their arrivals and the final 105 PoD arrivals feed direct links.
    auto drain = std::max(x, 7*u + 1) + 7*x;
    drain = std::max(drain, 15*u + 1) + 15*x;
    return std::max(drain, 120*u + 2) + 105*x + 1;
}

void regular(const Topology& topo) {
    for (unsigned n : {8, 32, 64, 128, 1024}) {
        unsigned blades = std::min(8u, n / 8), pods = std::max(1u, n / 64);
        std::array<Count, 4> card{7u * blades * pods, (blades - 1) * pods, pods - 1};
        for (Count bytes : {Count{1}, Count{56000}, Count{1048576}, Count{1} << 40}) {
            auto r = atlas_allgather(topo, RankDomain::prefix(n), bytes, n-1, true);
            check(r.rank_roles == 1 && r.blade_roles == 1 && r.pod_shapes == 1, "symmetric ranks were expanded");
            check(r.fabric_routes == static_cast<unsigned>(blades > 1) + static_cast<unsigned>(pods > 1),
                  "too many fabric routes");
            check(r.p2p_messages == Count(n) * (n-1), "wrong logical message count");
            check(r.card.tx == card && r.card.rx == card, "wrong per-rank traffic");
            check(r.blade.tx == std::array<Count, 4>{0, 8*card[1], 8*card[2]} && r.blade.rx == r.blade.tx,
                  "wrong blade boundary");
            check(r.pod.tx == std::array<Count, 4>{0, 0, 8*blades*card[2]} && r.pod.rx == r.pod.tx, "wrong PoD boundary");
            near(r.elapsed_us, packed_time(n, bytes));
        }
    }
}

void placements(const Topology& topo) {
    auto sparse = RankDomain::parse("1,66,131,196,261,326,391,456"); // one card in each of 8 PoDs
    auto r = atlas_allgather(topo, sparse, 56000, 131, true);
    check(r.rank_roles == 1 && r.active_pods == 8 && r.card.tx[global_fabric] == 7, "wrong sparse 8P group");
    near(r.elapsed_us, 1 + 7 * 56000.0L / 448000);
    auto uneven = RankDomain::parse("0-1,8,64");
    auto leaf = atlas_allgather(topo, uneven, 56000, 8);
    check(leaf.card.tx == std::array<Count, 4>{0,1,1} && leaf.card.rx == std::array<Count, 4>{0,3,0},
          "ragged landing role was averaged away");
    check(leaf.pod.tx[2] == 3 && leaf.pod.rx[2] == 1, "ragged PoD boundary");
    near(leaf.elapsed_us, 4.25L);
    auto remote = atlas_allgather(topo, uneven, 56000, 64);
    near(remote.elapsed_us, leaf.elapsed_us);
    check(remote.pod.tx[2] == 1 && remote.pod.rx[2] == 3, "wrong opposite PoD boundary");
    for (unsigned p : {3,9,57,65,127,401,1023}) {
        auto x = atlas_allgather(topo, RankDomain::prefix(p), 1, p-1);
        check(x.p2p_messages == Count(p)*(p-1) && x.elapsed_us > 0, "non-power-of-two domain");
    }
    rejects([] { RankDomain::prefix(0); });
    rejects([] { RankDomain::prefix(131073); });
    rejects([] { RankDomain::parse("1,2-5,3"); });
    rejects([] { RankDomain::parse("4-3"); });
    rejects([] { RankDomain::parse("1,"); });
    rejects([] { RankDomain::parse("131072"); });
    rejects([] { RankDomain::parse("0-7:0"); });
    rejects([] { RankDomain::parse("0-20:4,8"); });
    rejects([&] { atlas_allgather(topo, RankDomain::parse("1024"), 1, 1024); });
    rejects([&] { atlas_allgather(topo, sparse, 1, 0); });
}

void bandwidth_and_latency(const Topology& topo) {
    auto cfg = topo.config();
    cfg.communication.overheads_us["allgather"] = 3.5;
    const auto start = 3.5L;
    const auto domain = RankDomain::prefix(1024);
    auto r = atlas_allgather(Topology(cfg), domain, 1048576, 0, true);
    near(r.elapsed_us, packed_time(1024, 1048576) + start);
    check(r.initial_peers[mesh] == std::vector<unsigned>{1,2,3,4,5,6,7} &&
          r.initial_peers[pod_fabric] == std::vector<unsigned>{8,16,24,32,40,48,56} &&
          r.initial_peers[global_fabric].size() == 15 && r.initial_peers[global_fabric].back() == 960,
          "wrong initial P2P destinations for rank 0");
    auto initial = r.fabric_timeline.front();
    near(initial.begin_us, start);
    check(initial.tx_flows == std::array<Count, 3>{7,15,0} && initial.rx_flows == initial.tx_flows,
          "initial concurrent fabric P2Ps");
    near(initial.tx_GBps[0], 224);
    near(initial.tx_GBps[1], 224);
    check(r.mesh_releases.size() == 4 && r.mesh_releases[0].ready_us == start &&
          r.mesh_releases[0].peers == 7 && r.mesh_releases[1].blocks_per_peer == 7 &&
          r.mesh_releases[2].blocks_per_peer == 15 && r.mesh_releases[3].blocks_per_peer == 105,
          "wrong mesh dependency releases");
    // Shared card access alone binds: 22 simultaneous equal-fairness transfers divide 224 GB/s.
    cfg.units.at("node").connections.at(1).utilization = 0.5;
    initial = atlas_allgather(Topology(cfg), domain, 56000, 0, true).fabric_timeline.front();
    near(initial.tx_GBps[0], 224.0L * 7 / 22);
    near(initial.tx_GBps[1], 224.0L * 15 / 22);
    check(initial.saturated[0] && initial.saturated[1] && !initial.saturated[2] && !initial.saturated[4],
          "failed to identify shared card access");

    // Fix the global branch at 112 GB/s per rank, then redistribute the remaining card capacity to PoD.
    cfg.units.at("node").connections.at(1).utilization.reset();
    cfg.units.at("pod").connections.front().port_gigabytes_per_second = 112;
    cfg.units.at("network").connections.front().utilization = 0.5;
    initial = atlas_allgather(Topology(cfg), domain, 56000, 0, true).fabric_timeline.front();
    near(initial.tx_GBps[0], 336);
    near(initial.tx_GBps[1], 112);
    // Across two PoDs the message pays the network latency once. H2D and the lower-level latencies are unrelated.
    cfg.units.at("network").connections.front().latency_us = 9;
    auto pair = atlas_allgather(Topology(cfg), RankDomain::parse("0,64"), 448000, 64);
    near(pair.elapsed_us, start + 1 + 9);
    auto zero = atlas_allgather(Topology(cfg), domain, 0, 0);
    check(zero.p2p_messages == 0 && zero.elapsed_us == start, "zero-byte participation");
    auto solo = atlas_allgather(Topology(cfg), RankDomain::parse("1000"), 56000, 1000);
    check(solo.p2p_messages == 0 && solo.elapsed_us == start, "single-rank participation");
    cfg.units.at("network").connections.front().full_duplex = false;
    rejects([&] { atlas_allgather(Topology(cfg), domain, 1, 0); });
}

void simultaneous_groups(const Topology& topo) {
    auto odd = RankDomain::parse("15,13,11,9,7,5,3,1");
    auto r = atlas_allgather_world(topo, 512, odd, 65536, 16, true);
    check(r.group_count == 64 && r.ranks == 8 && r.member_mask == 14 && r.group_first_rank == 16,
          "wrong inferred group outside the seed");
    check(r.rank_roles == 1 && r.blade_roles == 1 && r.fabric_routes == 1, "regular world expanded");
    check(r.initial_peers[mesh] == std::vector<unsigned>{18,20,22} &&
          r.initial_peers[pod_fabric] == std::vector<unsigned>{24}, "trace crosses groups");
    check(r.card.tx[pod_fabric] == 1 && r.blade.tx[pod_fabric] == 8 && r.blade.tx == r.blade.rx,
          "shared physical blade traffic");
    near(r.fabric_timeline.front().tx_GBps[0], 224);
    near(r.elapsed_us, 2 + 65536 / 224000.0L + 65536 / 56000.0L);
    near(r.round_elapsed_us, r.elapsed_us);
    auto cross = RankDomain::parse("0,64,128,192,256,320,384,448");
    r = atlas_allgather_world(topo, 512, cross, 1048576, 511, true);
    near(r.elapsed_us, 33.768L);
    check(r.p2p_messages == 56 && r.world_p2p_messages == 3584 && r.group_first_rank == 63 &&
          r.pod.tx[global_fabric] == 448 && r.blade.rx[global_fabric] == 56, "wrong global fanout/traffic");
    near(r.fabric_timeline.front().rx_GBps[1], 224);
    const WorldAllGatherPlan prepared(topo, 512, cross, 511, true);
    near(prepared.solve(1048576).elapsed_us, r.elapsed_us);
    const auto zero = prepared.solve(0);
    check(zero.initial_peers[global_fabric].empty() && zero.fabric_timeline.empty() &&
          zero.world_p2p_messages == 0, "zero payload on a reusable plan");
    near(prepared.solve(224000).round_elapsed_us, 8);
    check(prepared.solve(1).world_p2p_messages == 3584, "payloads must have independent event state");

    for (unsigned c : {1u, 2u, 4u, 8u}) for (unsigned b : {1u, 2u, 4u, 8u}) {
        for (unsigned d : {1u, 2u, 4u, 8u}) {
            const unsigned mask = (c-1) + 8*(b-1) + 64*(d-1), size = c*b*d;
            RankDomain seed;
            for (unsigned i = 0; i <= mask; ++i) if ((i & mask) == i) seed.add_range(i, i);
            r = atlas_allgather_world(topo, 512, seed, 1048576, 243);
            check(r.member_mask == mask && r.ranks == size && r.group_count * size == 512 &&
                  r.world_p2p_messages == 512u*(size-1), "wrong bit-axis partition");
            check(r.rank_roles == 1 && r.fabric_routes == unsigned(b > 1) + unsigned(d > 1),
                  "repeated routes were expanded");
            const std::array<Count,4> traffic{(c-1)*b*d, (b-1)*d, d-1};
            check(r.card.tx == traffic && r.card.rx == traffic && r.blade.tx[1] == 8*traffic[1] &&
                  r.pod.rx[2] == 64*traffic[2], "group/world accounting");
        }
    }

    auto cfg = topo.config();
    cfg.communication.overheads_us["allgather"] = 2.5;
    cfg.units.at("node").connections[1].utilization = 0.25;
    const Topology limited(cfg);
    r = atlas_allgather_world(limited, 512, RankDomain::parse("0,8,64,72"), 112000, 0, true);
    const auto& interval = r.fabric_timeline.front();
    near(interval.tx_GBps[0], 56);
    near(interval.tx_GBps[1], 56);
    check(interval.saturated[0] && interval.saturated[1] && !interval.saturated[2] && !interval.saturated[4],
          "PoD and global sends must share one card access port");
    near(r.elapsed_us, 7.5L); // two initial sends finish at 2, global arrives at 3, forwarded PoD arrives at 5
    for (auto no_work : {atlas_allgather_world(limited, 512, cross, 0, 0),
                         atlas_allgather_world(limited, 71, RankDomain::parse("68"), 1, 22)}) {
        near(no_work.round_elapsed_us, 2.5L);
        near(no_work.elapsed_us, 2.5L);
        check(no_work.world_p2p_messages == 0, "zero-work world traffic");
    }
    auto partial = atlas_allgather_world(topo, 12, RankDomain::parse("4-7"), 56000, 11);
    near(partial.elapsed_us, 2);
    check(partial.group_first_rank == 8, "aligned partial blade");

    std::vector<RankDomain> mixed{RankDomain::parse("0-3"), RankDomain::parse("4-5,8-9"),
                                  RankDomain::parse("6-7,10-11"), RankDomain::parse("12-15")};
    r = atlas_allgather_world(topo, 16, mixed, 56000, 0);
    near(r.elapsed_us, 2);
    near(r.round_elapsed_us, 3.125L);
    check(r.rank_roles == 2 && r.fabric_routes == 1 && r.blade.tx[1] == 4 && r.card.tx[1] == 0,
          "mixed groups must share physical blade capacity and keep separate dependencies");
    near(atlas_allgather_world(topo, 16, mixed, 56000, 4).elapsed_us, r.round_elapsed_us);
    const WorldAllGatherPlan mixed_plan(topo, 16, mixed, 0);
    near(mixed_plan.solve(56000).round_elapsed_us, r.round_elapsed_us);
    auto translated = atlas_allgather_world(topo, 24, RankDomain::parse("3-5"), 56000, 6);
    check(translated.group_first_rank == 6 && !translated.member_mask && translated.world_p2p_messages == 48,
          "non-power-of-two group translations");
    rejects([&] { atlas_allgather_world(topo, 0, odd, 1, 0); });
    rejects([&] { atlas_allgather_world(topo, 1025, odd, 1, 0); });
    rejects([&] { atlas_allgather_world(topo, 16, odd, 1, 16); });
    rejects([&] { atlas_allgather_world(topo, 8, odd, 1, 0); });
    rejects([&] { atlas_allgather_world(topo, 18, odd, 1, 0); });
    rejects([&] { atlas_allgather_world(topo, 16, RankDomain::parse("0-2,4"), 1, 0); });
    rejects([&] { atlas_allgather_world(topo, 4, RankDomain::parse("1,2"), 1, 0); });
    rejects([&] { atlas_allgather_world(topo, 8, RankDomain{}, 1, 0); });
    rejects([&] { atlas_allgather_world(topo, 16, std::vector<RankDomain>{}, 1, 0); });
    mixed.back() = mixed.front();
    rejects([&] { atlas_allgather_world(topo, 16, mixed, 1, 0); });
    mixed.back() = RankDomain::parse("24-27");
    rejects([&] { atlas_allgather_world(topo, 16, mixed, 1, 0); });
}

} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected Atlas fixture");
        const auto topo = Topology::load(argv[1]);
        regular(topo);
        placements(topo);
        bandwidth_and_latency(topo);
        simultaneous_groups(topo);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
