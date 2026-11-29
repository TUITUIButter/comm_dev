#include "allgather_plan.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>

namespace comm::detail {
namespace {

struct Blade { unsigned id; Row members; };
struct Pod { unsigned id, size; std::vector<Blade> blades; };
struct Superpod { unsigned id; std::vector<Pod> pods; };

std::vector<Superpod> placement(const RankDomain& group) {
    std::vector<Superpod> result;
    for (auto [first, last] : group.ranges()) {
        for (unsigned r = first; r <= last; ++r) {
            if (result.empty() || result.back().id != r / 1024) result.push_back({r / 1024, {}});
            auto& pods = result.back().pods;
            if (pods.empty() || pods.back().id != r / 64) pods.push_back({r / 64, 0, {}});
            auto& pod = pods.back();
            if (pod.blades.empty() || pod.blades.back().id != r / 8) pod.blades.push_back({r / 8, {}});
            pod.blades.back().members.push_back(r);
            ++pod.size;
        }
    }
    for (auto& sp : result) {
        std::stable_sort(sp.pods.begin(), sp.pods.end(), [](const Pod& a, const Pod& b) { return a.size > b.size; });
        for (auto& pod : sp.pods)
            std::stable_sort(pod.blades.begin(), pod.blades.end(), [](const Blade& a, const Blade& b) {
                return a.members.size() > b.members.size();
            });
    }
    return result;
}

// A sparse isolated domain indexes only its participating cards and physical units.
// A dense world uses the physical rank as its index.
Row physical_ranks(const RankDomain& domain) {
    Row result;
    result.reserve(domain.size());
    for (auto [first, last] : domain.ranges())
        for (unsigned r = first; r <= last; ++r) result.push_back(r);
    return result;
}

struct Units {
    Row physical, parent;
    std::vector<Row> children;
    Units(const Row& lower_units, unsigned width) {
        for (unsigned i = 0; i < lower_units.size(); ++i) {
            unsigned id = lower_units[i] / width;
            if (physical.empty() || physical.back() != id) {
                physical.push_back(id);
                children.emplace_back();
            }
            parent.push_back(physical.size() - 1);
            children.back().push_back(i);
        }
    }
};

struct Neighbors {
    unsigned mesh_peers{};
    std::array<Row, 3> send, receive; // one initial fanout, reused on release of a higher-level batch
};

struct Graph {
    Row physical;
    Units blades, leaves;
    std::vector<Neighbors> edges;
    std::vector<Row> group_blades;
    explicit Graph(const RankDomain& active, unsigned blades_per_leaf)
        : physical(physical_ranks(active)), blades(physical, cards), leaves(blades.physical, blades_per_leaf),
          edges(physical.size()) {}

    unsigned index(unsigned r) const {
        if (r < physical.size() && physical[r] == r) return r;
        auto it = std::lower_bound(physical.begin(), physical.end(), r);
        if (it == physical.end() || *it != r) throw std::invalid_argument("out-of-world rank in partition");
        return it - physical.begin();
    }

    void add_group(const RankDomain& group, Plan& plan, AllGatherResult& out, bool trace, std::vector<bool>& used) {
        const bool observed = group.contains(out.view_rank);
        const auto superpods = placement(group);
        if (observed) {
            out.group_first_rank = group.first_rank();
            plan.active_superpods = superpods.size();
        }
        for (const auto& sp : superpods) {
            if (observed) plan.active_pods += sp.pods.size();
            for (unsigned ps = 0; ps < sp.pods.size(); ++ps) {
                const auto& pod = sp.pods[ps];
                if (observed) plan.active_blades += pod.blades.size();
                for (unsigned bs = 0; bs < pod.blades.size(); ++bs) {
                    const auto& blade = pod.blades[bs];
                    auto& slice = group_blades.emplace_back();
                    for (unsigned cs = 0; cs < blade.members.size(); ++cs) {
                        const unsigned r = blade.members[cs], src = index(r);
                        if (used[src]) throw std::invalid_argument("overlapping groups in partition");
                        used[src] = true;
                        slice.push_back(src);
                        edges[src].mesh_peers = blade.members.size() - 1;
                        const bool tracing = trace && r == out.view_rank;
                        if (tracing) {
                            auto& local = out.initial_peers[mesh];
                            for (auto peer : blade.members) if (peer != r) local.push_back(peer);
                        }
                        auto send_to = [&](Hop hop, const Blade& target) {
                            const auto dst_rank = target.members[cs % target.members.size()];
                            const auto dst = index(dst_rank);
                            edges[src].send[hop - pod_fabric].push_back(dst);
                            edges[dst].receive[hop - pod_fabric].push_back(src);
                            if (tracing) out.initial_peers[hop].push_back(dst_rank);
                        };
                        for (const auto& other : pod.blades)
                            if (other.id != blade.id) send_to(pod_fabric, other);
                        for (const auto& other : sp.pods)
                            if (other.id != pod.id) send_to(global_fabric, other.blades[bs % other.blades.size()]);
                        for (const auto& other : superpods) {
                            if (other.id == sp.id) continue;
                            const auto& landing = other.pods[ps % other.pods.size()];
                            send_to(cluster_fabric, landing.blades[bs % landing.blades.size()]);
                        }
                    }
                }
            }
        }
    }
};

Row classify_units(const Units& units, const Row& lower) {
    Row labels;
    std::map<Row, unsigned> ids;
    for (const auto& members : units.children) {
        Row key;
        for (auto m : members) key.push_back(lower[m]);
        std::sort(key.begin(), key.end());
        labels.push_back(ids.emplace(std::move(key), ids.size()).first->second);
    }
    return labels;
}

struct Classes { Row rank, blade, leaf; };

Classes refine(const Graph& graph, bool cluster) {
    Classes c;
    for (const auto& e : graph.edges) c.rank.push_back(e.mesh_peers);
    for (;;) {
        c.blade = classify_units(graph.blades, c.rank);
        if (cluster) {
            c.leaf = classify_units(graph.leaves, c.blade);
            std::map<std::pair<unsigned, unsigned>, unsigned> ids;
            for (unsigned b = 0; b < c.blade.size(); ++b) {
                const auto signature = std::make_pair(c.blade[b], c.leaf[graph.leaves.parent[b]]);
                c.blade[b] = ids.emplace(signature, ids.size()).first->second;
            }
        }
        std::map<Row, unsigned> ids;
        Row next;
        for (unsigned r = 0; r < c.rank.size(); ++r) {
            Row key{c.rank[r], c.blade[graph.blades.parent[r]]};
            auto append = [&](const Row& peers) {
                key.push_back(peers.size());
                const auto start = key.size();
                for (auto peer : peers) key.push_back(c.rank[peer]);
                std::sort(key.begin() + start, key.end());
            };
            for (const auto& peers : graph.edges[r].send) append(peers);
            for (const auto& peers : graph.edges[r].receive) append(peers);
            next.push_back(ids.emplace(std::move(key), ids.size()).first->second);
        }
        if (next == c.rank) return c;
        c.rank = std::move(next);
    }
}

Row multiplicities(const Row& labels) {
    if (labels.empty()) return {};
    Row counts(*std::max_element(labels.begin(), labels.end()) + 1);
    for (auto id : labels) ++counts[id];
    return counts;
}

} // namespace

Plan partition_plan(const RankDomain& active, const std::vector<RankDomain>& groups, const Fabric& fabric,
                    AllGatherResult& out, bool trace) {
    if (groups.empty()) throw std::invalid_argument("empty partition");
    out.ranks = groups.front().size();
    if (!out.ranks || out.world_size % out.ranks || groups.size() != out.world_size / out.ranks)
        throw std::invalid_argument("partition must cover the world with equal-size groups");
    out.group_count = groups.size();
    Graph graph(active, fabric.cluster ? fabric.cluster->blades_per_leaf : 64);
    Plan p;
    std::vector<bool> used(active.size());
    const RankDomain* selected = nullptr;
    for (const auto& group : groups) {
        if (group.size() != out.ranks) throw std::invalid_argument("all groups must have the same size");
        if (group.contains(out.view_rank)) selected = &group;
        graph.add_group(group, p, out, trace, used);
    }
    if (!selected) throw std::invalid_argument("view rank missing from partition");
    const auto cls = refine(graph, fabric.cluster.has_value());
    p.view = cls.rank[graph.index(out.view_rank)];
    p.blade_copies = multiplicities(cls.blade);
    if (fabric.cluster) {
        p.leaf_copies = multiplicities(cls.leaf);
        p.blade_leaf.resize(p.blade_copies.size());
        for (unsigned b = 0; b < cls.blade.size(); ++b) p.blade_leaf[cls.blade[b]] = cls.leaf[graph.leaves.parent[b]];
    }
    p.pod_shapes = multiplicities(classify_units(Units(graph.blades.physical, blades), cls.blade)).size();
    Row representative;
    for (unsigned i = 0; i < graph.physical.size(); ++i) {
        const auto id = cls.rank[i], r = graph.physical[i];
        if (id == p.ranks.size()) {
            p.ranks.push_back({cls.blade[graph.blades.parent[i]], 0, 0, graph.edges[i].mesh_peers});
            representative.push_back(i);
        }
        auto& role = p.ranks[id];
        ++role.copies;
        role.in_group += selected->contains(r);
        role.on_blade += r / 8 == out.view_rank / 8;
        role.in_pod += r / 64 == out.view_rank / 64;
        role.in_superpod += r / 1024 == out.view_rank / 1024;
    }
    std::set<Row> unique_slices;
    for (auto& slice : graph.group_blades) {
        for (auto& r : slice) r = cls.rank[r];
        std::sort(slice.begin(), slice.end());
        unique_slices.insert(std::move(slice));
    }
    p.group_blades.assign(unique_slices.begin(), unique_slices.end());
    p.init_ports(fabric);
    for (unsigned src = 0; src < representative.size(); ++src) {
        for (Hop h : {pod_fabric, global_fabric, cluster_fabric}) {
            std::map<unsigned, unsigned> fanout;
            for (auto dst : graph.edges[representative[src]].send[h - pod_fabric]) ++fanout[cls.rank[dst]];
            for (auto [dst, n] : fanout) p.add_route(src, dst, h, n);
        }
    }
    return p;
}

} // namespace comm::detail
