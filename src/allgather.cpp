#include "allgather_plan.hpp"
#include "fair_rates.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>

namespace comm {
namespace detail {

constexpr Real infinity = std::numeric_limits<Real>::infinity();

unsigned rank_number(std::string_view text) {
    const auto first = text.find_first_not_of(" \t");
    if (first == text.npos) throw std::invalid_argument("empty rank selection");
    text = text.substr(first, text.find_last_not_of(" \t") - first + 1);
    unsigned value{};
    auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("expected a physical rank or inclusive rank range");
    return value;
}

// Partition at most eight slot numbers. Members of a class have identical occupancy,
// map to the same destination class, and have equally many preimages from each class.
// This last property lets an arrival release the same number of blocks per receiver.
struct Slots {
    Row label, first, copies;
};

Slots classify_slots(const std::vector<Row>& shapes) {
    unsigned width = 0;
    std::set<unsigned> widths;
    for (const auto& row : shapes) {
        widths.insert(row.size());
        width = std::max(width, static_cast<unsigned>(row.size()));
    }
    std::vector<Row> signatures(width);
    for (unsigned i = 0; i < width; ++i)
        for (const auto& row : shapes) signatures[i].push_back(i < row.size() ? row[i] : 0);
    Slots slots;
    for (;;) {
        std::map<Row, unsigned> ids;
        Row labels;
        for (const auto& signature : signatures)
            labels.push_back(ids.emplace(signature, ids.size()).first->second);
        if (slots.label == labels) break;
        slots.label = labels;
        for (unsigned i = 0; i < width; ++i) {
            Row next{labels[i]};
            for (unsigned n : widths) {
                next.push_back(labels[i % n]);
                Row incoming(ids.size());
                if (i < n)
                    for (unsigned j = i; j < width; j += n) ++incoming[labels[j]];
                next.insert(next.end(), incoming.begin(), incoming.end());
            }
            signatures[i] = std::move(next);
        }
    }
    for (unsigned i = 0; i < width; ++i) {
        unsigned c = slots.label[i];
        if (c == slots.first.size()) {
            slots.first.push_back(i);
            slots.copies.push_back(0);
        }
        ++slots.copies[c];
    }
    return slots;
}

struct PodShape {
    Row occupancy;                          // active cards per active blade
    unsigned copies{};
    Row blade_by_class;
};

struct BladeRole {
    unsigned pod_shape, slot, copies, cards_per_blade;
    Row rank_by_class;
};

void Plan::init_ports(const Fabric& fabric) {
    for (const auto& r : ranks) capacity.insert(capacity.end(), 2, r.copies * fabric.access);
    auto add_blade_ports = [&](Real bandwidth) {
        for (unsigned copies : blade_copies) capacity.insert(capacity.end(), 2, copies * bandwidth);
    };
    add_blade_ports(fabric.pod);
    add_blade_ports(fabric.global);
    if (fabric.cluster) {
        add_blade_ports(fabric.cluster->l1_bridge);
        add_blade_ports(fabric.cluster->bridge_leaf);
        for (unsigned copies : leaf_copies) capacity.insert(capacity.end(), 2, copies * fabric.cluster->leaf_spine);
    }
    routes_using_port.resize(capacity.size());
    forward.resize(ranks.size());
}

void Plan::add_route(unsigned src, unsigned dst, Hop hop, unsigned fanout) {
    if (!fanout) return;
    const unsigned index = routes.size();
    const auto a = ranks[src].blade_role, b = ranks[dst].blade_role;
    // A cluster byte uses four card planes. A PoD/5808 byte uses all eight.
    // In units of half-bytes, load on the first four is local + 2*cluster,
    // with capacity equal to the full eight-plane byte rate.
    const unsigned access_units = hop == cluster_fabric ? 2 : 1;
    Route r{src, dst, hop, fanout, {{2 * src, access_units}, {2 * dst + 1, access_units},
                                   {branch_port(a, hop), 1}, {branch_port(b, hop) + 1, 1}}};
    if (hop == cluster_fabric) {
        r.ports.insert(r.ports.end(), {{bridge_leaf_port(a), 1}, {bridge_leaf_port(b) + 1, 1},
                                      {leaf_spine_port(a), 1}, {leaf_spine_port(b) + 1, 1}});
    } else {
        forward[src][hop - pod_fabric].push_back(index);
    }
    for (auto port : r.ports) routes_using_port[port.id].push_back(index);
    routes.push_back(std::move(r));
}

Row ordered_blades(const RankDomain& group, unsigned pod) {
    Row result;
    for (unsigned b = pod * blades; b < (pod + 1) * blades; ++b)
        if (group.blade_mask(b)) result.push_back(b);
    std::stable_sort(result.begin(), result.end(), [&](unsigned a, unsigned b) {
        return popcount(group.blade_mask(a)) > popcount(group.blade_mask(b));
    });
    return result;
}

Peers initial_peers(const RankDomain& group, const PodBlades& occupied, unsigned rank,
                    unsigned blade_slot, unsigned card_slot) {
    Peers peers;
    auto landing_card = [&](unsigned blade) {
        unsigned mask = group.blade_mask(blade);
        unsigned ordinal = card_slot % popcount(mask);
        for (unsigned c = 0; c < cards; ++c) {
            if (!(mask & (1u << c))) continue;
            if (ordinal == 0) return blade * cards + c;
            --ordinal;
        }
        throw std::logic_error("no landing card");
    };
    for (unsigned c = 0; c < cards; ++c) {
        unsigned dst = rank / cards * cards + c;
        if (dst != rank && group.contains(dst)) peers[mesh].push_back(dst);
    }
    for (unsigned pod = 0; pod < pods; ++pod) {
        const auto& active = occupied[pod];
        if (active.empty()) continue;
        if (pod == rank / 64) {
            for (auto blade : active)
                if (blade != rank / cards) peers[pod_fabric].push_back(landing_card(blade));
        } else {
            peers[global_fabric].push_back(landing_card(active[blade_slot % active.size()]));
        }
    }
    return peers;
}

Plan make_plan(const RankDomain& domain, unsigned view, const Fabric& fabric, Peers* peers) {
    Plan p;
    std::vector<PodShape> shapes;
    std::vector<BladeRole> blade_roles;
    std::map<Row, unsigned> shape_ids;
    std::set<unsigned> card_counts;
    PodBlades physical_blades;
    unsigned view_shape = 0, view_blade = 0, view_card = 0;
    for (unsigned pod = 0; pod < pods; ++pod) {
        auto occupied = ordered_blades(domain, pod);
        if (occupied.empty()) continue;
        Row sizes;
        for (auto b : occupied) {
            unsigned n = popcount(domain.blade_mask(b));
            if (b == view / cards) {
                view_blade = sizes.size();
                view_card = popcount(domain.blade_mask(view / 8) & ((1u << (view % 8)) - 1));
            }
            sizes.push_back(n);
            card_counts.insert(n);
        }
        if (peers) physical_blades[pod] = std::move(occupied);
        auto [it, fresh] = shape_ids.emplace(sizes, shapes.size());
        if (fresh) shapes.push_back({sizes, 0, {}});
        ++shapes[it->second].copies;
        if (pod == view / 64) view_shape = it->second;
        p.active_blades += sizes.size();
        ++p.active_pods;
    }

    if (peers) *peers = initial_peers(domain, physical_blades, view, view_blade, view_card);

    std::vector<Row> blade_shapes, card_shapes;
    for (const auto& shape : shapes) blade_shapes.push_back(shape.occupancy);
    for (auto n : card_counts) card_shapes.emplace_back(n, 1);
    const auto bs = classify_slots(blade_shapes), cs = classify_slots(card_shapes);
    for (unsigned s = 0; s < shapes.size(); ++s) {
        auto& shape = shapes[s];
        shape.blade_by_class.resize(bs.first.size());
        for (unsigned b = 0; b < bs.first.size(); ++b) {
            if (bs.first[b] >= shape.occupancy.size()) continue;
            unsigned blade_id = blade_roles.size();
            shape.blade_by_class[b] = blade_id;
            BladeRole blade{s, bs.first[b], shape.copies * bs.copies[b], shape.occupancy[bs.first[b]], {}};
            blade.rank_by_class.resize(cs.first.size());
            for (unsigned c = 0; c < cs.first.size(); ++c) {
                if (cs.first[c] >= blade.cards_per_blade) continue;
                blade.rank_by_class[c] = p.ranks.size();
                p.ranks.push_back({blade_id, cs.first[c], blade.copies * cs.copies[c]});
            }
            p.blade_copies.push_back(blade.copies);
            blade_roles.push_back(std::move(blade));
        }
    }
    unsigned view_blade_id = shapes[view_shape].blade_by_class[bs.label[view_blade]];
    p.view = blade_roles[view_blade_id].rank_by_class[cs.label[view_card]];
    p.pod_shapes = shapes.size();
    p.group_blades.resize(blade_roles.size());
    p.init_ports(fabric);

    for (unsigned src = 0; src < p.ranks.size(); ++src) {
        auto& rank = p.ranks[src];
        const auto& blade = blade_roles[rank.blade_role];
        const auto& local_pod = shapes[blade.pod_shape];
        const unsigned per_blade = rank.copies / blade.copies;
        rank.mesh_peers = blade.cards_per_blade - 1;
        rank.in_group = rank.copies;
        if (rank.blade_role == view_blade_id) rank.on_blade = per_blade;
        if (blade.pod_shape == view_shape) rank.in_pod = rank.copies / local_pod.copies;
        auto& members = p.group_blades[rank.blade_role];
        members.insert(members.end(), per_blade, src);
        auto target_rank = [&](unsigned blade_id) {
            const auto& landing = blade_roles[blade_id];
            return landing.rank_by_class[cs.label[rank.slot % landing.cards_per_blade]];
        };
        for (unsigned b = 0; b < bs.first.size(); ++b) {
            if (bs.first[b] >= local_pod.occupancy.size()) continue;
            unsigned other_blades = bs.copies[b] - (b == bs.label[blade.slot]);
            p.add_route(src, target_rank(local_pod.blade_by_class[b]), pod_fabric, other_blades);
        }
        for (unsigned s = 0; s < shapes.size(); ++s) {
            const auto& remote = shapes[s];
            unsigned b = bs.label[blade.slot % remote.occupancy.size()];
            p.add_route(src, target_rank(remote.blade_by_class[b]), global_fabric,
                        remote.copies - (s == blade.pod_shape));
        }
    }
    return p;
}

} // namespace detail

using namespace detail;

void RankDomain::add_range(unsigned first, unsigned last) {
    if (last >= max_ranks || first > last) throw std::invalid_argument("rank range outside [0,131071]");
    auto next = std::lower_bound(ranges_.begin(), ranges_.end(), first,
                                 [](auto range, unsigned r) { return range.second < r; });
    if (next != ranges_.end() && next->first <= last) throw std::invalid_argument("overlapping rank selections");
    const unsigned anchor = ranges_.empty() ? first : ranges_.front().first;
    if (next != ranges_.begin() && std::prev(next)->second + 1 == first) {
        auto prev = std::prev(next);
        prev->second = last;
        if (next != ranges_.end() && last + 1 == next->first) {
            prev->second = next->second;
            ranges_.erase(next);
        }
    } else if (next != ranges_.end() && next->first == last + 1) {
        next->first = first;
    } else {
        ranges_.emplace(next, first, last);
    }
    unsigned low_bits = 0;
    for (unsigned difference = first ^ last; difference; difference >>= 1) low_bits = (low_bits << 1) | 1u;
    varying_ |= (anchor ^ first) | low_bits;
    size_ += last - first + 1;
}

RankDomain RankDomain::prefix(unsigned size) {
    if (!size || size > max_ranks) throw std::invalid_argument("domain size must lie in [1,131072]");
    RankDomain domain;
    domain.add_range(0, size - 1);
    return domain;
}

RankDomain RankDomain::parse(std::string_view ranges) {
    RankDomain domain;
    for (;;) {
        auto comma = ranges.find(',');
        auto entry = ranges.substr(0, comma);
        const auto colon = entry.find(':');
        const auto stride = colon == entry.npos ? 1u : rank_number(entry.substr(colon + 1));
        entry = entry.substr(0, colon);
        auto dash = entry.find('-');
        unsigned first = rank_number(entry.substr(0, dash));
        const auto last = dash == entry.npos ? first : rank_number(entry.substr(dash + 1));
        if (!stride || (colon != entry.npos && dash == entry.npos))
            throw std::invalid_argument("a strided rank selection requires first-last:positive_step");
        if (stride == 1) domain.add_range(first, last);
        else {
            if (first > last || last >= max_ranks) throw std::invalid_argument("invalid strided rank range");
            for (auto r = first; ; r += stride) {
                domain.add_range(r, r);
                if (stride > last - r) break;
            }
        }
        if (comma == ranges.npos) return domain;
        ranges.remove_prefix(comma + 1);
    }
}

bool RankDomain::contains(unsigned rank) const {
    auto it = std::lower_bound(ranges_.begin(), ranges_.end(), rank, [](auto range, unsigned r) { return range.second < r; });
    return it != ranges_.end() && it->first <= rank;
}

unsigned RankDomain::blade_mask(unsigned blade) const {
    if (blade >= max_ranks / cards) throw std::out_of_range("blade outside supported rank range");
    const auto start = blade * cards;
    auto it = std::lower_bound(ranges_.begin(), ranges_.end(), start, [](auto range, unsigned r) { return range.second < r; });
    unsigned mask = 0;
    for (; it != ranges_.end() && it->first < start + cards; ++it) {
        const auto lo = std::max(start, it->first) - start;
        const auto hi = std::min(start + cards, it->second + 1) - start;
        mask |= (1u << hi) - (1u << lo);
    }
    return mask;
}

unsigned RankDomain::first_rank() const {
    if (ranges_.empty()) throw std::invalid_argument("empty AllGather domain");
    return ranges_.front().first;
}

unsigned RankDomain::last_rank() const {
    if (ranges_.empty()) throw std::invalid_argument("empty AllGather domain");
    return ranges_.back().second;
}

namespace {

struct Batch {
    Real target;                            // service per message when this batch finishes
    Count messages;
};

struct InFlight {
    Count messages{};
    Real service{};
    std::deque<Batch> batches;              // only distinct releases on this route
};

class Timeline {
public:
    Timeline(const Plan& plan, const Fabric& fabric, AllGatherResult& result, bool trace)
        : p(plan), f(fabric), out(result), trace(trace), flows(p.routes.size()), traffic(p.ranks.size()),
          mesh_ready(p.ranks.size()), mesh_drain(p.ranks.size()) {}

    void run() {
        for (unsigned r = 0; r < p.ranks.size(); ++r) release_mesh(r, 1, 0);
        for (unsigned i = 0; i < p.routes.size(); ++i) send(i, 1);  // each owner has its own block at launch

        std::vector<Real> deadlines(flows.size());
        for (;;) {
            const auto rates = fair_rates(p, flows);
            Real next = arrivals.empty() ? infinity : std::get<0>(arrivals.top());
            for (unsigned i = 0; i < flows.size(); ++i) {
                const auto& w = flows[i];
                deadlines[i] = infinity;
                if (w.messages) {
                    if (!(rates[i] > 0)) throw std::logic_error("active P2P has no bandwidth");
                    deadlines[i] = now + std::max(Real{0}, w.batches.front().target - w.service) / rates[i];
                    next = std::min(next, deadlines[i]);
                }
            }
            if (!std::isfinite(next)) break;
            if (trace && next > now) trace_fabric(next, rates);
            const Real dt = next - now;
            now = next;
            for (unsigned i = 0; i < flows.size(); ++i) {
                auto& w = flows[i];
                if (!w.messages) continue;
                w.service += rates[i] * dt;
                if (due(deadlines[i], now)) finish_batch(i);
            }
            receive();
            drain_mesh_events(now);
        }
        drain_mesh_events(infinity);
        summarize();
    }

private:
    const Plan& p;
    const Fabric& f;
    AllGatherResult& out;
    bool trace;
    Real now{};
    std::vector<InFlight> flows;
    std::vector<Traffic> traffic;
    std::vector<Count> mesh_ready;
    std::vector<Real> mesh_drain;
    using Arrival = std::tuple<Real, unsigned, Count>; // time, destination role, blocks per receiver
    using ForwardArrival = std::tuple<Real, unsigned, Hop, Count>;
    std::priority_queue<ForwardArrival, std::vector<ForwardArrival>, std::greater<ForwardArrival>> arrivals;
    std::priority_queue<Arrival, std::vector<Arrival>, std::greater<Arrival>> mesh_arrivals;

    void arrival_time(unsigned role, Hop hop, Real time) {
        out.round_elapsed_us = std::max(out.round_elapsed_us, time);
        if (p.ranks[role].in_group)
            out.last_arrival_us[hop] = std::max(out.last_arrival_us[hop], time);
    }

    void send(unsigned i, Count blocks_per_sender) {
        const auto& r = p.routes[i];
        const Count copies = blocks_per_sender * r.targets_per_sender;
        const Count messages = p.ranks[r.src].copies * copies;
        const auto receivers = p.ranks[r.dst].copies;
        if (messages % receivers) throw std::logic_error("unequal arrivals in one rank role");
        traffic[r.src].tx[r.hop] += copies;
        traffic[r.dst].rx[r.hop] += messages / receivers;
        auto& w = flows[i];
        w.messages += messages;
        const Real target = w.service + out.input_bytes;
        if (!w.batches.empty() && w.batches.back().target == target)
            w.batches.back().messages += messages;
        else
            w.batches.push_back({target, messages});
    }

    void finish_batch(unsigned i) {
        auto& w = flows[i];
        const auto& route = p.routes[i];
        Count completed = 0;
        do {
            const auto batch = w.batches.front();
            w.service = std::max(w.service, batch.target);
            completed += batch.messages;
            w.batches.pop_front();
        } while (!w.batches.empty() && due(w.batches.front().target, w.service));
        w.messages -= completed;
        if (!w.messages) w.service = 0;
        const Real arrive = now + f.latency[route.hop];
        arrival_time(route.dst, route.hop, arrive + f.launch);
        const Count copies = completed / p.ranks[route.dst].copies;
        mesh_arrivals.emplace(arrive, route.dst, copies);
        const auto& lower = p.forward[route.dst];
        if ((route.hop > pod_fabric && !lower[0].empty()) || (route.hop > global_fabric && !lower[1].empty()))
            arrivals.emplace(arrive, route.dst, route.hop, copies);
    }

    void receive() {
        while (!arrivals.empty() && due(std::get<0>(arrivals.top()), now)) {
            auto [arrival, dst, hop, copies] = arrivals.top();
            arrivals.pop();
            for (unsigned h = pod_fabric; h < hop; ++h)
                for (auto i : p.forward[dst][h - pod_fabric]) send(i, copies);
        }
    }

    void drain_mesh_events(Real until) {
        while (!mesh_arrivals.empty() && std::get<0>(mesh_arrivals.top()) <= until) {
            auto [ready, dst, copies] = mesh_arrivals.top();
            mesh_arrivals.pop();
            release_mesh(dst, copies, ready);
        }
    }

    void release_mesh(unsigned r, Count blocks, Real ready) {
        mesh_ready[r] += blocks;
        const unsigned peers = p.ranks[r].mesh_peers;
        if (!peers) return;
        // Every peer has a separate, equally loaded directed link. These transfers
        // are terminal: the last arrival only depends on the work on one such link.
        auto& drain = mesh_drain[r];
        drain = std::max(ready, drain) + blocks * static_cast<Real>(out.input_bytes) / f.direct;
        arrival_time(r, mesh, f.launch + drain + f.latency[mesh]);
        if (trace && r == p.view) {
            auto& logs = out.mesh_releases;
            if (!logs.empty() && logs.back().ready_us == ready + f.launch) {
                logs.back().blocks_per_peer += blocks;
                logs.back().drain_us = drain + f.launch;
            } else {
                logs.push_back({ready + f.launch, drain + f.launch, blocks, peers});
            }
        }
    }

    void trace_fabric(Real next, const std::vector<Real>& rates) {
        FabricInterval interval{now + f.launch, next + f.launch};
        std::vector<Real> used(p.capacity.size());
        bool active = false;
        const auto copies = p.ranks[p.view].copies;
        for (unsigned i = 0; i < flows.size(); ++i) {
            const auto& r = p.routes[i];
            Count n = flows[i].messages;
            if (!n) continue;
            active = true;
            Real total = rates[i] * n;
            for (auto k : r.ports) used[k.id] += total * k.units;
            unsigned column = r.hop - pod_fabric;
            if (r.src == p.view) {
                interval.tx_flows[column] += n / copies;
                interval.tx_GBps[column] += total / copies / 1000;
            }
            if (r.dst == p.view) {
                interval.rx_flows[column] += n / copies;
                interval.rx_GBps[column] += total / copies / 1000;
            }
        }
        if (!active) return;
        const auto b = p.ranks[p.view].blade_role;
        Row ports{2 * p.view, p.branch_port(b, pod_fabric), p.branch_port(b, global_fabric)};
        if (f.cluster) ports.insert(ports.end(), {p.branch_port(b, cluster_fabric), p.bridge_leaf_port(b), p.leaf_spine_port(b)});
        for (unsigned k = 0; k < ports.size(); ++k)
            for (unsigned dir = 0; dir < 2; ++dir) {
                unsigned id = ports[k] + dir;
                interval.saturated[2*k + dir] = used[id] >= p.capacity[id] * (1 - 1e-12L);
            }
        out.fabric_timeline.push_back(interval);
    }

    void summarize() {
        for (const auto& members : p.group_blades) {
            Count landed = 0;
            for (auto i : members) landed += mesh_ready[i];
            if (landed != out.ranks) throw std::logic_error("group did not obtain every block at its blade");
        }
        for (unsigned i = 0; i < p.ranks.size(); ++i) {
            const auto& r = p.ranks[i];
            auto& t = traffic[i];
            t.tx[mesh] = r.mesh_peers * mesh_ready[i];
            t.rx[mesh] = out.ranks - mesh_ready[i];
            if (1 + std::accumulate(t.rx.begin(), t.rx.end(), Count{}) != out.ranks)
                throw std::logic_error("incomplete AllGather");
            Count sends = std::accumulate(t.tx.begin(), t.tx.end(), Count{});
            out.p2p_messages += r.in_group * sends;
            out.world_p2p_messages += r.copies * sends;
            for (Hop hop : {pod_fabric, global_fabric, cluster_fabric}) {
                out.blade.tx[hop] += r.on_blade * t.tx[hop];
                out.blade.rx[hop] += r.on_blade * t.rx[hop];
            }
            for (Hop hop : {global_fabric, cluster_fabric}) {
                out.pod.tx[hop] += r.in_pod * t.tx[hop];
                out.pod.rx[hop] += r.in_pod * t.rx[hop];
            }
            out.superpod.tx[cluster_fabric] += r.in_superpod * t.tx[cluster_fabric];
            out.superpod.rx[cluster_fabric] += r.in_superpod * t.rx[cluster_fabric];
        }
        if (out.world_p2p_messages != Count(out.world_size) * (out.ranks - 1) ||
            out.p2p_messages != Count(out.ranks) * (out.ranks - 1))
            throw std::logic_error("wrong number of AllGather messages");
        out.card = traffic[p.view];
        out.elapsed_us = *std::max_element(out.last_arrival_us.begin(), out.last_arrival_us.end());
    }
};

} // namespace

void detail::solve_plan(const Plan& plan, const Fabric& fabric, AllGatherResult& out, bool timeline) {
    out.active_blades = plan.active_blades;
    out.active_pods = plan.active_pods;
    out.active_superpods = plan.active_superpods;
    out.cluster_topology = fabric.cluster.has_value();
    out.rank_roles = plan.ranks.size();
    out.blade_roles = plan.blade_copies.size();
    out.pod_shapes = plan.pod_shapes;
    out.fabric_routes = plan.routes.size();
    out.startup_us = out.elapsed_us = out.round_elapsed_us = fabric.launch;
    if (out.ranks > 1 && out.input_bytes > 0) Timeline(plan, fabric, out, timeline).run();
}

AllGatherResult atlas_allgather(const Topology& topology, const RankDomain& domain, Count input_bytes,
                                unsigned view_rank, bool timeline) {
    if (!domain.contains(view_rank)) throw std::invalid_argument("view rank is outside the communication domain");
    if (domain.last_rank() >= topology.xpu_count()) throw std::invalid_argument("rank is outside the physical topology");
    const auto fabric = read_fabric(topology);
    AllGatherResult out;
    out.view_rank = view_rank;
    out.input_bytes = input_bytes;
    out.ranks = out.world_size = domain.size();
    out.group_count = 1;
    out.group_first_rank = domain.first_rank();
    const auto plan = isolated_plan(domain, fabric, out, timeline && input_bytes);
    solve_plan(plan, fabric, out, timeline);
    return out;
}

} // namespace comm
