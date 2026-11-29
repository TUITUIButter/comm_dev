#include "allgather.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {

void usage(std::ostream& out) {
    out << "Usage: allgather TOPO.jsonc INPUT_BYTES [--world W] [--size P | --ranks RANGES | --groups 'G1|G2|...'] "
           "[--rank ID] [--timeline] [--repeat N]\n"
           "With --world, fill ranks [0,W) with simultaneous equal-size groups inferred from the seed.\n"
           "Rank selections accept single IDs, inclusive first-last ranges and first-last:step strides.\n"
           "--groups supplies every group explicitly. --rank selects the group and physical card to report.\n"
           "--repeat measures N in-process solves with topology and input rank lists already loaded.\n";
}

std::vector<comm::RankDomain> parse_groups(std::string_view text) {
    std::vector<comm::RankDomain> groups;
    for (;;) {
        auto end = text.find('|');
        groups.push_back(comm::RankDomain::parse(text.substr(0, end)));
        if (end == text.npos) return groups;
        text.remove_prefix(end + 1);
    }
}

template<class T>
T number(std::string_view s) {
    T value{};
    auto r = std::from_chars(s.data(), s.data() + s.size(), value);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size())
        throw std::invalid_argument("expected an unsigned integer: " + std::string(s));
    return value;
}

std::string byte_count(comm::Count blocks, comm::Count bytes) {
    if (!blocks || bytes <= std::numeric_limits<comm::Count>::max() / blocks)
        return std::to_string(blocks * bytes);
    // The block count is bounded by the Atlas domain. Multiply decimal digits
    // only when the exact byte total exceeds uint64_t.
    auto digits = std::to_string(bytes);
    comm::Count carry = 0;
    for (auto it = digits.rbegin(); it != digits.rend(); ++it) {
        carry += (*it - '0') * blocks;
        *it = static_cast<char>('0' + carry % 10);
        carry /= 10;
    }
    return carry ? std::to_string(carry) + digits : digits;
}

void volume(std::string_view scope, comm::Count tx, comm::Count rx, comm::Count block_bytes) {
    std::cout << scope << "  tx_blocks=" << tx << "  rx_blocks=" << rx
              << "  tx_bytes=" << byte_count(tx, block_bytes)
              << "  rx_bytes=" << byte_count(rx, block_bytes) << '\n';
}

void print_result(const comm::AllGatherResult& r, bool timeline) {
    std::cout << std::setprecision(12)
              << "participants=" << r.ranks << "  input_bytes_per_card=" << r.input_bytes
              << "  active_blades=" << r.active_blades << "  active_pods=" << r.active_pods;
    if (r.cluster_topology) std::cout << "  active_superpods=" << r.active_superpods;
    std::cout << "\nrank_roles=" << r.rank_roles << "  blade_roles=" << r.blade_roles << "  pod_shapes=" << r.pod_shapes
              << "  fabric_route_classes=" << r.fabric_routes << "  logical_p2ps=" << r.p2p_messages << '\n'
              << "rank=" << r.view_rank << "  blade=" << r.view_rank / 8 << "  pod=" << r.view_rank / 64 << '\n';
    auto total = [](const auto& v) { return std::accumulate(v.begin(), v.end(), comm::Count{}); };
    volume("card", total(r.card.tx), total(r.card.rx), r.input_bytes);
    volume("  mesh", r.card.tx[0], r.card.rx[0], r.input_bytes);
    volume("  via_SWITCH_L2", r.card.tx[1], r.card.rx[1], r.input_bytes);
    volume("  via_5808", r.card.tx[2], r.card.rx[2], r.input_bytes);
    if (r.cluster_topology) volume("  via_1825_Leaf_Spine", r.card.tx[3], r.card.rx[3], r.input_bytes);
    volume("blade_boundary", total(r.blade.tx), total(r.blade.rx), r.input_bytes);
    volume("  via_SWITCH_L2", r.blade.tx[1], r.blade.rx[1], r.input_bytes);
    volume("  via_5808", r.blade.tx[2], r.blade.rx[2], r.input_bytes);
    if (r.cluster_topology) volume("  via_1825_Leaf_Spine", r.blade.tx[3], r.blade.rx[3], r.input_bytes);
    volume("pod_boundary", total(r.pod.tx), total(r.pod.rx), r.input_bytes);
    if (r.cluster_topology) volume("superpod_boundary", r.superpod.tx[3], r.superpod.rx[3], r.input_bytes);
    long double useful = (r.ranks - 1) * static_cast<long double>(r.input_bytes);
    std::cout << "startup_us=" << r.startup_us << "  elapsed_us=" << r.elapsed_us
              << "  useful_rx_GB/s_per_card=" << (r.elapsed_us > 0 ? useful / (1000 * r.elapsed_us) : 0)
              << "\nlast_arrival_us  mesh=" << r.last_arrival_us[0] << "  pod=" << r.last_arrival_us[1]
              << "  global=" << r.last_arrival_us[2];
    if (r.cluster_topology) std::cout << "  cluster=" << r.last_arrival_us[3];
    std::cout << '\n';
    if (!timeline) return;
    constexpr std::array<const char*, 4> paths{"mesh", "via_SWITCH_L2", "via_5808", "via_1825_Leaf_Spine"};
    std::cout << "Initial P2P destinations for rank " << r.view_rank << '\n';
    for (unsigned h = 0; h < (r.cluster_topology ? 4u : 3u); ++h) {
        std::cout << "  " << paths[h];
        for (auto rank : r.initial_peers[h]) std::cout << ' ' << rank;
        std::cout << '\n';
    }
    std::cout << "Fabric intervals (times in us, rates in GB/s on the selected card; PoD,5808"
              << (r.cluster_topology ? ",cluster)\n" : ")\n");
    const std::array<const char*, 12> ports{r.cluster_topology ? "access-L1[0:4].tx" : "access.tx",
        r.cluster_topology ? "access-L1[0:4].rx" : "access.rx", "blade-L2.tx", "blade-L2.rx", "blade-5808.tx",
        "blade-5808.rx", "L1-1825.tx", "L1-1825.rx", "1825-Leaf.tx", "1825-Leaf.rx", "Leaf-Spine.tx", "Leaf-Spine.rx"};
    auto columns = [&](const auto& v) {
        std::cout << v[0] << ',' << v[1];
        if (r.cluster_topology) std::cout << ',' << v[2];
    };
    for (const auto& i : r.fabric_timeline) {
        std::cout << "  [" << i.begin_us << ", " << i.end_us << ")  tx_flows=";
        columns(i.tx_flows);
        std::cout << "  rx_flows="; columns(i.rx_flows);
        std::cout << "  tx_GB/s="; columns(i.tx_GBps);
        std::cout << "  rx_GB/s="; columns(i.rx_GBps);
        std::cout << "  saturated=";
        for (unsigned k = 0; k < ports.size(); ++k)
            if (i.saturated[k]) std::cout << ' ' << ports[k];
        std::cout << '\n';
    }
    std::cout << "Direct mesh releases on the selected card (one independent directed link per peer)\n";
    for (const auto& m : r.mesh_releases)
        std::cout << "  ready_us=" << m.ready_us << "  peers=" << m.peers << "  new_blocks/peer=" << m.blocks_per_peer
                  << "  link_drain_us_if_no_new_blocks=" << m.drain_us << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") { usage(std::cout); return 0; }
    if (argc < 3) { usage(std::cerr); return 2; }
    try {
        auto bytes = number<comm::Count>(argv[2]);
        std::optional<comm::RankDomain> domain;
        std::optional<std::vector<comm::RankDomain>> groups;
        std::optional<unsigned> view, world;
        unsigned repeats = 1;
        bool timeline = false;
        for (int i = 3; i < argc; ++i) {
            std::string_view opt(argv[i]);
            if (opt == "--timeline") { timeline = true; continue; }
            if (i + 1 == argc) throw std::invalid_argument("missing argument for " + std::string(opt));
            std::string_view value(argv[++i]);
            if (opt == "--rank") view = number<unsigned>(value);
            else if (opt == "--world") {
                if (world) throw std::invalid_argument("specify one world size");
                world = number<unsigned>(value);
            } else if (opt == "--repeat") {
                repeats = number<unsigned>(value);
                if (!repeats) throw std::invalid_argument("repeat count must be positive");
            } else if (opt == "--size" || opt == "--ranks" || opt == "--groups") {
                if (domain || groups) throw std::invalid_argument("specify one seed group or one partition");
                if (opt == "--groups") groups = parse_groups(value);
                else domain = opt == "--size" ? comm::RankDomain::prefix(number<unsigned>(value)) : comm::RankDomain::parse(value);
            } else throw std::invalid_argument("unknown option: " + std::string(opt));
        }
        if (groups && !world) throw std::invalid_argument("--groups requires --world");
        using Clock = std::chrono::steady_clock;
        const auto load_start = Clock::now();
        const auto topology = comm::Topology::load(argv[1]);
        const double load_us = std::chrono::duration<double, std::micro>(Clock::now() - load_start).count();
        if (!domain && !groups) domain = comm::RankDomain::prefix(world.value_or(topology.xpu_count()));
        const unsigned rank = view.value_or(groups ? groups->front().first_rank() : domain->first_rank());
        auto solve = [&] {
            if (groups) return comm::atlas_allgather_world(topology, *world, *groups, bytes, rank, timeline);
            if (world) return comm::atlas_allgather_world(topology, *world, *domain, bytes, rank, timeline);
            return comm::atlas_allgather(topology, *domain, bytes, rank, timeline);
        };
        if (repeats > 1) solve();  // warm up before collecting samples
        std::vector<double> times;
        times.reserve(repeats);
        comm::AllGatherResult result;
        for (unsigned i = 0; i < repeats; ++i) {
            const auto start = Clock::now();
            auto answer = solve();
            const auto end = Clock::now();
            times.push_back(std::chrono::duration<double, std::micro>(end - start).count());
            result = std::move(answer);
        }
        print_result(result, timeline);
        if (world) {
            std::cout << "world_size=" << result.world_size << "  group_count=" << result.group_count
                      << "  group_size=" << result.ranks << "  group_first_rank=" << result.group_first_rank;
            if (result.member_mask) std::cout << "  member_mask=" << *result.member_mask;
            std::cout << "\nworld_logical_p2ps=" << result.world_p2p_messages
                      << "  group_elapsed_us=" << result.elapsed_us << "  round_elapsed_us=" << result.round_elapsed_us << '\n';
        }
        if (world || repeats > 1 || result.cluster_topology) {
            std::sort(times.begin(), times.end());
            const double median = (times[(repeats - 1) / 2] + times[repeats / 2]) / 2;
            const auto p95 = times[repeats - 1 - repeats / 20];
            std::cout << "topology_load_us=" << load_us << "  solve_samples=" << repeats
                      << "  solve_us_p50=" << median << "  solve_us_p95=" << p95 << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
