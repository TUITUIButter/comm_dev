#include "allgather.hpp"
#include "collective.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace comm;

namespace {

using Real = long double;
using Blocks = std::array<Count, 4>;

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

void near(Real actual, Real expected, const std::string& what) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-11L * std::max(1.0L, std::abs(expected)))
        throw std::runtime_error(what + " expected " + std::to_string(double(expected)) +
                                 ", got " + std::to_string(double(actual)));
}

void report(const std::string& label, Real expected, Real actual) {
    std::cout << label << '\t' << std::fixed << std::setprecision(9) << expected << '\t' << actual << '\n';
}

// The hand calculation supplies per-rank transmitted blocks per tier and the
// absolute output times. Count each logical hop once, irrespective of plane count.
CollectiveResult verify(const std::string& layout, const Topology& topo, unsigned world,
                        const std::vector<unsigned>& ranks, CollectiveRequest req,
                        const std::vector<Real>& ready, Blocks hops, std::optional<Real> barrier = {}) {
    const std::string label = layout + " " + std::string(name(req.op));
    const Count p = ranks.size(), groups = world ? world / p : 1;
    const Real q = static_cast<Real>(req.input_bytes) / p;
    const bool reduce = req.op == Collective::reduce_scatter || req.op == Collective::allreduce;
    const Count additions = reduce ? (p - 1) * (req.input_bytes / 4) : 0; // FP32 in these cases
    const Count premul = req.premul_elements_per_us ? p * (req.input_bytes / 4) : 0;
    const Real copy = reduce || req.same_buffer ? 0 : p * q;
    req.timeline = true;
    CollectivePlan plan(topo, world, ranks, req);
    auto r = plan.solve();
    const Real expected = *std::max_element(ready.begin(), ready.end());
    near(r.group_elapsed_us, expected, label + " group completion");
    near(r.round_elapsed_us, expected, label + " round completion");
    check(r.groups == groups && r.group_size == p && r.output_ready_us.size() == p, label + " group size");
    for (unsigned i = 0; i < p; ++i)
        near(r.output_ready_us[i], ready.at(i), label + " output ordinal " + std::to_string(i));
    check(r.group_barrier_us.has_value() == barrier.has_value(), label + " barrier presence");
    if (barrier) near(*r.group_barrier_us, *barrier, label + " RS/AG barrier");

    Real network = 0;
    for (unsigned h = 0; h < hops.size(); ++h) {
        Count group_hops = p * hops[h];
        Real card_bytes = q * hops[h], group_bytes = q * group_hops;
        network += group_bytes;
        check(r.card_tx_bytes[h] == card_bytes && r.card_rx_bytes[h] == card_bytes, label + " card TX/RX");
        check(r.group.messages[h] == group_hops && r.world.messages[h] == group_hops * groups,
              label + " message counts");
        check(r.group.network_bytes[h] == group_bytes && r.world.network_bytes[h] == group_bytes * groups,
              label + " network byte counts");
    }
    const Real hbm = 2 * network + 2 * copy + 3 * 4 * additions + 2 * 4 * premul;
    check(r.group.copy_bytes == copy && r.world.copy_bytes == groups * copy, label + " local copies");
    check(r.group.sum_additions == additions && r.world.sum_additions == groups * additions, label + " SUMs");
    check(r.group.premul_elements == premul && r.world.premul_elements == groups * premul, label + " premultiply");
    check(r.group.hbm_bytes == hbm && r.world.hbm_bytes == groups * hbm, label + " HBM bytes");
    near(plan.solve().round_elapsed_us, expected, label + " repeated solve");
    report(label, expected, r.round_elapsed_us);
    return r;
}

// Compare a whole hand-derived service window, allowing extra event boundaries
// on unrelated resources. A propagation-only tail must carry zero wire bytes.
void service(const CollectiveResult& r, unsigned tier, Real begin, Real end,
             Count messages, Real total_GBps) {
    Real covered = 0;
    for (const auto& interval : r.timeline) {
        Real dt = std::min(end, interval.end_us) - std::max(begin, interval.begin_us);
        if (dt <= 1e-12L) continue;
        check(interval.world_messages_in_service[tier] == messages, "active messages in service interval");
        near(interval.world_network_GBps[tier], total_GBps, "throughput in service interval");
        covered += dt;
    }
    near(covered, end - begin, "service window coverage");
}

void four_rank_groups(const Topology& topo, unsigned groups, const std::vector<unsigned>& ranks) {
    const auto world = 4 * groups;
    const std::string label = groups == 1 ? "4P" : "8 cards / two 4P groups";
    constexpr Real start = 2, q = 96, access = 32, uplink = 16, sum = 48;
    constexpr Real inner = start + 2*q/access + 1;  // two shares on every directed access port
    constexpr Real merge = q/sum;
    const Real first_rate = uplink/(2*groups), cross = q/first_rate + 2;
    const Real early = inner + merge + cross + merge;
    const Real late = inner + 2*merge + cross + 2*merge;
    CollectiveRequest req;
    req.input_bytes = 384;
    req.hbm_GBps = 0.256L;
    req.op = Collective::reduce_scatter;
    verify(label, topo, world, ranks, req, {early, early, late, late}, {2, 1, 0, 0});
    if (groups == 1) {
        auto scaled = req;
        scaled.premul_elements_per_us = 6;
        constexpr Real pre = std::max(96.0L/6, 2*384.0L/256);
        verify(label + " premul", topo, world, ranks, scaled, {early+pre, early+pre, late+pre, late+pre},
               {2, 1, 0, 0});
    }

    req.op = Collective::allreduce;
    const Real broadcast = std::max(q/(access-first_rate) + 1, cross + q/access + 1);
    verify(label, topo, world, ranks, req, std::vector<Real>(4, late+broadcast), {4, 2, 0, 0}, late);

    for (auto op : {Collective::all_to_all, Collective::moe_all_to_allv}) {
        req.op = op;
        // Five tokens x two routed copies x 39 B; the MoE model gives each pair 97.5 B.
        req.input_bytes = op == Collective::all_to_all ? 384 : 390;
        const Real cell = req.input_bytes/4.0L, shared_rate = first_rate/2;
        const Real relay = start + cell/((access-first_rate)/2) + 1;
        const Real initial_bytes = first_rate * (relay-start);
        const Real old_end = relay + (cell-initial_bytes)/shared_rate;
        const Real new_end = old_end + (cell-shared_rate*(old_end-relay))/first_rate;
        auto r = verify(label, topo, world, ranks, req, std::vector<Real>(4, new_end+2), {2, 2, 0, 0});
        // Both directions together carry 32 B/us even as per-flow rates change.
        service(r, 1, start, relay, 4*groups, 0.032L);
        service(r, 1, relay, old_end, 8*groups, 0.032L);
        service(r, 1, old_end, new_end, 4*groups, 0.032L);
        service(r, 1, new_end, new_end+2, 0, 0);
    }
}

// For Q < 24 B the initial cross-node sends finish before the local
// propagation releases the relays. This gap is visible even in a symmetric group.
void latency_limited_exchange(const Topology& topo) {
    const auto ranks = ordered_ranks("0-3");
    CollectiveRequest req;
    req.hbm_GBps = 0.256L;
    for (auto op : {Collective::all_to_all, Collective::moe_all_to_allv}) {
        req.op = op;
        req.input_bytes = op == Collective::all_to_all ? 4 : 1;
        const Real q = req.input_bytes/4.0L;
        const Real first_end = 2 + q/8, relay = 2 + q/12 + 1;
        const Real second_end = relay + q/8;
        auto r = verify("4P tiny payload", topo, 4, ranks, req, std::vector<Real>(4, second_end+2),
                        {2, 2, 0, 0});
        service(r, 1, 2, first_end, 4, 0.032L);
        service(r, 1, first_end, relay, 0, 0);
        service(r, 1, relay, second_end, 4, 0.032L);
        service(r, 1, second_end, second_end+2, 0, 0);
    }
}

void hbm_limited(const Topology& topo) {
    const auto pair = ordered_ranks("0,1");
    CollectiveRequest req;
    req.input_bytes = 192;
    req.hbm_GBps = 0.016L;
    // Two cards on the same switch. Every network phase costs 2Q/16 plus one tail.
    constexpr Real q = 96, net = 2*q/16 + 1, merge = 3*q/16;
    constexpr Real rs = 2 + net + merge;
    req.op = Collective::reduce_scatter;
    verify("2P HBM", topo, 2, pair, req, {rs, rs}, {1, 0, 0, 0});
    req.op = Collective::allreduce;
    verify("2P HBM", topo, 2, pair, req, {rs+net, rs+net}, {2, 0, 0, 0}, rs);
    req.op = Collective::all_to_all;
    const Real with_copy = 2 + 4*q/16 + 1;
    verify("2P HBM", topo, 2, pair, req, {with_copy, with_copy}, {1, 0, 0, 0});
    req.same_buffer = true;
    verify("2P HBM same buffer", topo, 2, pair, req, {2+net, 2+net}, {1, 0, 0, 0});
}

constexpr Count input = 1048576;
constexpr unsigned cluster_cards = 131072;

// AllGather takes one shard per rank. The four other entry points take P shards.
AllGatherResult atlas_case(const std::string& layout, const Topology& topo, unsigned world,
                          const std::string& seed, Blocks gather_hops, Blocks exchange_hops,
                          Real gather, Real reduce, Real exchange) {
    const auto ranks = ordered_ranks(seed);
    const auto domain = RankDomain::parse(seed);
    const Count p = ranks.size(), groups = world ? world/p : 1, q = input/p;
    auto ag = world ? atlas_allgather_world(topo, world, domain, q, ranks.front(), true)
                    : atlas_allgather(topo, domain, q, ranks.front(), true);
    near(ag.elapsed_us, gather, layout + " AG group");
    near(ag.round_elapsed_us, gather, layout + " AG round");
    check(ag.card.tx == gather_hops && ag.card.rx == gather_hops, layout + " AG card traffic");
    check(ag.group_count == groups && ag.p2p_messages == p*(p-1) &&
          ag.world_p2p_messages == groups*p*(p-1), layout + " AG message counts");
    report(layout + " allgather", gather, ag.round_elapsed_us);

    CollectiveRequest req;
    req.input_bytes = input;
    req.op = Collective::reduce_scatter;
    verify(layout, topo, world, ranks, req, std::vector<Real>(p, reduce), gather_hops);
    req.op = Collective::allreduce;
    auto both = gather_hops;
    for (auto& n : both) n *= 2;
    verify(layout, topo, world, ranks, req, std::vector<Real>(p, reduce+gather), both, reduce);
    for (auto op : {Collective::all_to_all, Collective::moe_all_to_allv}) {
        req.op = op;
        auto r = verify(layout, topo, world, ranks, req, std::vector<Real>(p, exchange), exchange_hops);
        if (exchange_hops == Blocks{0, 0, 0, p-1}) {
            const bool full = world != 0;
            Count active = full ? world : p;
            service(r, cluster_fabric, 0, exchange-1, active*(p-1), active*(full ? 28.0L : 224.0L));
            service(r, cluster_fabric, exchange-1, exchange, 0, 0);
            for (auto direction : {"_tx", "_rx"}) {
                const auto& peak = r.timeline.front().peak_utilization;
                near(peak.at(std::string("1825_leaf")+direction), 1, "blade to Leaf utilization");
                near(peak.at(std::string("leaf_spine")+direction), full ? 1 : 1/64.0L, "Leaf to Spine utilization");
            }
        }
    }
    return ag;
}

void atlas(const Topology& superpod, const Topology& cluster) {
    for (unsigned p : {8u, 16u, 32u}) {
        const unsigned b = p/8;                 // whole eight-card blades in one PoD
        const Real q = input/p, x = q/56000, u = q/224000;
        Real gather = x+1, reduce = x+1, exchange = x+1;
        if (b > 1) {
            const Real inner_arrival = b*x+1, outer_arrival = (b-1)*u+1;
            gather = std::max(x, outer_arrival) + (b-1)*x + 1;
            reduce = inner_arrival + outer_arrival;
            exchange = std::max(inner_arrival, (b-1)*u) + 7*(b-1)*u + 1;
        }
        atlas_case("512 / "+std::to_string(p)+"P", superpod, 512, "0-"+std::to_string(p-1),
                   {7*b, b-1, 0, 0}, {7*b, 8*(b-1), 0, 0}, gather, reduce, exchange);
    }

    constexpr Real q = input/128, x = q/56000, u = q/224000;
    const std::array<Real, 4> release{0, 1+u, 1+7*u, 2+8*u};
    const std::array<Count, 4> blocks{1, 1, 7, 7};
    std::array<Real, 4> drain{};
    for (unsigned i = 0; i < release.size(); ++i)
        drain[i] = std::max(i ? drain[i-1] : 0, release[i]) + blocks[i]*x;
    const Real gather = drain.back()+1;
    const Real reduce = (16*x+1) + (14*u+1) + (u+1);
    // Last A2A pair differs in all three coordinates. Its three batches are
    // the sixteen per direct pair, the 98 per sender at tier two, then 49 at tier three.
    const Real exchange = (16*x+1) + (98*u+1) + (49*u+1);
    const auto ag = atlas_case("131072 / contiguous 128P", cluster, cluster_cards, "0-127",
                               {112, 14, 1, 0}, {112, 112, 64, 0}, gather, reduce, exchange);
    check(ag.mesh_releases.size() == release.size(), "AG inner release batches");
    for (unsigned i = 0; i < release.size(); ++i) {
        near(ag.mesh_releases[i].ready_us, release[i], "AG inner release time");
        near(ag.mesh_releases[i].drain_us, drain[i], "AG inner queue drain");
        check(ag.mesh_releases[i].blocks_per_peer == blocks[i] && ag.mesh_releases[i].peers == 7,
              "AG inner fanout and multiplicity");
    }
    for (auto world : {0u, cluster_cards}) {
        const Real cap = world ? 28000 : 224000;
        const Real t = 127*q/cap + 1;
        atlas_case(world ? "131072 / strided 128P" : "isolated strided 128P", cluster, world, "0-130048:1024",
                   {0, 0, 0, 127}, {0, 0, 0, 127}, t, t, t);
    }

    // At one rank per SuperPoD every child is a leaf. All 127 contributions
    // arrive together, then one serial SUM chain per root runs on its own card.
    const Real t = 127*q/28000 + 1;
    const Real merge = std::max(127*q/4/65536, 3*127*q/1000000);
    const auto spread = ordered_ranks("0-130048:1024");
    const std::string label = "131072 / strided 128P finite HBM & SUM";
    CollectiveRequest req;
    req.input_bytes = input;
    req.hbm_GBps = 1000;
    req.sum_elements_per_us = 65536;
    req.op = Collective::reduce_scatter;
    verify(label, cluster, cluster_cards, spread, req, std::vector<Real>(128, t+merge), {0, 0, 0, 127});
    req.op = Collective::allreduce;
    verify(label, cluster, cluster_cards, spread, req, std::vector<Real>(128, 2*t+merge), {0, 0, 0, 254}, t+merge);
    req.sum_elements_per_us.reset();
    for (auto op : {Collective::all_to_all, Collective::moe_all_to_allv}) {
        req.op = op;
        verify("131072 / strided 128P finite HBM", cluster, cluster_cards, spread, req,
               std::vector<Real>(128, t), {0, 0, 0, 127});
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << "case / operation\thand_us\tcpp_us\n";
        if (argc == 2) {
            const auto topo = Topology::load(argv[1]);
            four_rank_groups(topo, 1, ordered_ranks("0-3"));
            auto cfg = topo.config();
            cfg.units.at("node").devices.at("NPU") = 4; // same per-card access, same physical 16 B/us uplink
            four_rank_groups(Topology(std::move(cfg)), 2, ordered_ranks("0,1,4,5"));
            latency_limited_exchange(topo);
            hbm_limited(topo);
        } else if (argc == 4 && std::string_view(argv[1]) == "--atlas") {
            atlas(Topology::load(argv[2]), Topology::load(argv[3]));
        } else {
            throw std::invalid_argument("expected four-card topology, or --atlas with the 1024- and 131072-card topologies");
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
