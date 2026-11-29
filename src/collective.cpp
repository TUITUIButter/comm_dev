#include "collective_graph.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace comm {

using namespace detail;

std::string_view name(Collective op) {
    switch (op) {
    case Collective::reduce_scatter: return "reduce_scatter";
    case Collective::allreduce: return "allreduce";
    case Collective::all_to_all: return "all_to_all";
    case Collective::moe_all_to_allv: return "moe_all_to_allv";
    }
    throw std::invalid_argument("unknown collective");
}

Row ordered_ranks(std::string_view spec) {
    Row ranks;
    for (;;) {
        auto end = spec.find(',');
        auto section = RankDomain::parse(spec.substr(0, end));
        for (auto [first,last] : section.ranges())
            for (auto r = first; r <= last; ++r) ranks.push_back(r);
        if (end == spec.npos) return ranks;
        spec.remove_prefix(end + 1);
    }
}

namespace {

bool is_exchange(Collective op) {
    return op == Collective::all_to_all || op == Collective::moe_all_to_allv;
}

struct Tree {
    Row parent, order;
    std::vector<Row> children;
};

// Keep the group ordinal sequence at every physical unit, including irregular
// placements. A higher-level representative can re-root a lower-level subtree.
class Hierarchy {
public:
    Hierarchy(const Row& ranks, const Row& sizes) : ranks(ranks) {
        unsigned child_span = 1;
        for (auto span : sizes) {
            std::map<unsigned,Row> members;
            for (unsigned i = 0; i < ranks.size(); ++i) members[ranks[i]/span].push_back(i);
            for (auto& entry : members) {
                std::map<unsigned,Row> children;
                for (auto i : entry.second) children[ranks[i]/child_span].push_back(i);
                if (children.size() < 2) continue;
                auto& unit = units.emplace_back();
                unit.members = std::move(entry.second);
                unit.child_span = child_span;
                for (auto& child : children) unit.children.push_back(std::move(child.second));
            }
            child_span = span;
        }
    }
    Tree tree(unsigned k) const {
        unsigned n = ranks.size();
        std::vector<Row> neighbors(n);
        auto edge = [&](unsigned a, unsigned b) {
            neighbors[a].push_back(b);
            neighbors[b].push_back(a);
        };
        for (const auto& unit : units) {
            auto center = unit.members[k % unit.members.size()];
            auto own = ranks[center]/unit.child_span;
            for (const auto& child : unit.children)
                if (ranks[child.front()]/unit.child_span != own)
                    edge(center,child[k % child.size()]);
        }
        Tree t{Row(n,n), {k}, std::vector<Row>(n)};
        t.parent[k] = k;
        for (std::size_t idx = 0; idx < t.order.size(); ++idx) {
            auto v = t.order[idx];
            for (auto u : neighbors[v]) if (t.parent[u] == n) {
                t.parent[u] = v;
                t.children[v].push_back(u);
                t.order.push_back(u);
            }
            std::sort(t.children[v].begin(), t.children[v].end());
        }
        if (t.order.size() != n) throw std::logic_error("disconnected rotating tree");
        return t;
    }
private:
    const Row& ranks;
    struct Unit {
        Row members;
        unsigned child_span;
        std::vector<Row> children;
    };
    std::vector<Unit> units;
};

void account(CollectiveWork& w, ActionKind kind, Count q, Count n, unsigned h, unsigned elem) {
    const Count bytes = checked_product(q,n);
    unsigned hbm = 0;
    switch (kind) {
    case ActionKind::send:
        w.messages[h] = checked_add(w.messages[h],n);
        w.network_bytes[h] += bytes;
        hbm = 2;
        break;
    case ActionKind::copy:
        w.copy_bytes += bytes;
        hbm = 2;
        break;
    case ActionKind::sum:
        w.sum_additions = checked_add(w.sum_additions,bytes / elem);
        hbm = 3;
        break;
    case ActionKind::premul:
        w.premul_elements = checked_add(w.premul_elements,bytes / elem);
        hbm = 2;
        break;
    case ActionKind::fence: return;
    }
    w.hbm_bytes += static_cast<Real>(hbm) * bytes;
}

class GroupBuilder {
public:
    GroupBuilder(ActionGraph& graph, CollectivePorts& ports, const CollectiveFabric& fabric,
                 const CollectiveRequest& request, unsigned element, const Row& group,
                 Count repeats, bool observed, unsigned copies)
        : graph(graph), ports(ports), fabric(fabric), req(request), elem(element), ranks(group),
          n(group.size()), repeats(repeats), observed(observed), roles(copies) {
        if (observed) {
            unsigned view = req.view_rank.value_or(ranks.front());
            auto found = std::find(ranks.begin(),ranks.end(),view);
            if (found == ranks.end())
                throw std::invalid_argument("view rank must be a member of the observed group");
            graph.metadata.view_rank = view;
            view_unit = (found-ranks.begin())/roles;
            graph.outputs.resize(n/roles);
        }
    }

    void ordered_trees(unsigned inner_tier = 0) {
        if (!req.input_bytes) return;
        Row centers;
        for (unsigned r = 0; r < n; r += roles) centers.push_back(ranks[r]);
        const unsigned units = centers.size();
        Hierarchy hierarchy(centers, fabric.unit_sizes);
        if (is_exchange(req.op)) {
            for (unsigned k = 0; k < n; ++k) {
                auto tree = hierarchy.tree(k);
                for (unsigned i = 0; i < n; ++i) {
                    auto q = peer_work();
                    if (!q) continue;
                    auto last = ready;
                    if (i == k && !req.same_buffer) last = local(ActionKind::copy, i, q);
                    for (auto v = i; v != k; v = tree.parent[v])
                        last = send(v, tree.parent[v], q, {last});
                    output(k,last);
                }
            }
            return;
        }
        const Count q = peer_work();
        std::vector<ActionId> pre(units,ready), inner(units,ready), roots;
        for (unsigned v = 0; v < units; ++v) {
            if (req.premul_elements_per_us) pre[v] = local(ActionKind::premul,v,req.input_bytes);
            // Each leaf sends its own contribution at launch. All root chunks on
            // this directed inner pair see the same release, size and bandwidth.
            if (roles > 1) inner[v] = inner_send(v,inner_tier,q,Count(roles-1)*units,{pre[v]});
        }
        for (unsigned k = 0; k < units; ++k) {
            auto tree = hierarchy.tree(k);
            std::vector<ActionId> sent(units,ready);
            for (auto it = tree.order.rbegin(); it != tree.order.rend(); ++it) {
                unsigned v = *it;
                auto last = pre[v];
                const auto& children = tree.children[v];
                auto split = std::lower_bound(children.begin(),children.end(),v);
                for (auto c = children.begin(); c != split; ++c)
                    last = local(ActionKind::sum,v,q,{last,sent[*c]});
                // Local siblings form one contiguous run in group order. All
                // arrive together; its sequential SUMs keep exactly one fair
                // variable until the whole run finishes, including interruptions.
                if (roles > 1) last = local(ActionKind::sum,v,checked_product(q,roles-1),{last,inner[v]});
                for (auto c = split; c != children.end(); ++c)
                    last = local(ActionKind::sum,v,q,{last,sent[*c]});
                if (v != k) {
                    auto p = tree.parent[v];
                    sent[v] = send(v,p,q,{last,pre[p]});
                } else {
                    if (n == 1 && !req.same_buffer) last = local(ActionKind::copy,v,q,{last});
                    roots.push_back(last);
                    output(k,last);
                }
            }
        }
        if (req.op != Collective::allreduce) return;
        auto barrier = fence(roots);
        for (unsigned k = 0; k < units; ++k) {
            auto tree = hierarchy.tree(k);
            std::vector<ActionId> have(units,barrier);
            for (auto v : tree.order) {
                if (v != k) {
                    have[v] = send(tree.parent[v],v,q,{have[tree.parent[v]]});
                    output(v,have[v]);
                }
                if (roles > 1) output(v,inner_send(v,inner_tier,q,roles-1,{have[v]}));
            }
        }
    }

    void symmetric(const Row& sizes) {
        if (!req.input_bytes) return;
        auto pre = req.premul_elements_per_us ? local(ActionKind::premul,0,req.input_bytes) : ready;
        if (n == 1) {
            auto last = req.same_buffer ? pre : local(ActionKind::copy,0,peer_work(),{pre});
            output(0,last);
            if (req.op == Collective::allreduce) fence({last});
            return;
        }
        const Count q = peer_work();
        const unsigned subsets = 1u << sizes.size();
        // Each subset denotes the physical coordinates in which the endpoints
        // differ. All destinations in an orbit have identical dependencies.
        std::vector<Count> count(subsets,1);
        for (unsigned m = 1; m < subsets; ++m) {
            for (unsigned h = 0; h < sizes.size(); ++h)
                if (m & (1u << h)) count[m] *= sizes[h] - 1;
        }
        if (is_exchange(req.op)) {
            if (!req.same_buffer) output(0,local(ActionKind::copy,0,q));
            for (unsigned m = 1; m < subsets; ++m) {
                if (!count[m]) continue;
                auto last = ready;
                for (unsigned h = 0; h < sizes.size(); ++h) if (m & (1u << h))
                    last = inner_send(0,h,q,count[m],{last});
                output(0,last);
            }
            return;
        }
        auto last = pre;
        Count upper = n;
        for (unsigned h = 0; h < sizes.size(); ++h) {
            upper /= sizes[h];
            Count copies = upper * (sizes[h] - 1);
            if (!copies) continue;
            last = inner_send(0,h,q,copies,{last});
            // Multi-tier compression is used only when merges take zero time.
            // With one active tier all children arrive together. A rank then
            // executes one serial chain on private compute/HBM with no other work.
            if (req.sum_elements_per_us || req.hbm_GBps)
                last = local(ActionKind::sum,0,checked_product(q,copies),{last});
            else charge(ActionKind::sum,q,copies,0);
        }
        output(0,last);
        if (req.op != Collective::allreduce) return;
        std::vector<ActionId> broadcast(subsets,ready);
        broadcast[0] = fence({last});
        for (unsigned m = 1; m < subsets; ++m) {
            if (!count[m]) continue;
            unsigned h = 0;
            while (!(m & (1u << h))) ++h;
            broadcast[m] = inner_send(0,h,q,count[m],{broadcast[m ^ (1u << h)]});
            output(0,broadcast[m]);
        }
    }
private:
    ActionGraph& graph;
    CollectivePorts& ports;
    const CollectiveFabric& fabric;
    const CollectiveRequest& req;
    unsigned elem;
    const Row& ranks;
    unsigned n;
    Count repeats;
    bool observed;
    unsigned view_unit{};
    unsigned roles; // actual ranks represented by each action's multiplicity
    Count peer_work() const {
        return req.op == Collective::moe_all_to_allv ? 1 : req.input_bytes / n;
    }
    void charge(ActionKind k, Count q, Count copies, unsigned h) {
        Count group_copies = checked_product(copies,roles);
        if (observed) account(graph.metadata.group,k,q,group_copies,h,elem);
        account(graph.metadata.world,k,q,checked_product(group_copies,repeats),h,elem);
    }
    void output(unsigned ordinal, ActionId action) {
        if (observed && action != ready) graph.outputs[ordinal].push_back(action);
    }
    ActionId local(ActionKind k, unsigned v, Count q, const std::vector<ActionId>& after = {}) {
        charge(k,q,1,0);
        return graph.append(ports.route(k,ranks[v*roles]),q,1,after);
    }
    ActionId inner_send(unsigned v, unsigned h, Count q, Count count, const std::vector<ActionId>& deps) {
        charge(ActionKind::send,q,count,h);
        if (observed && view_unit == v) {
            graph.metadata.card_tx_bytes[h] += checked_product(q,count);
            graph.metadata.card_rx_bytes[h] += checked_product(q,count);
        }
        auto rank = ranks[v*roles];
        return graph.append(ports.route(ActionKind::send,rank,rank,h),q,count,deps);
    }
    ActionId send(unsigned src, unsigned dst, Count q, const std::vector<ActionId>& deps) {
        unsigned a = ranks[src*roles], b = ranks[dst*roles];
        unsigned h = fabric.tier(a,b);
        if (observed && view_unit == src) graph.metadata.card_tx_bytes[h] += q;
        if (observed && view_unit == dst) graph.metadata.card_rx_bytes[h] += q;
        charge(ActionKind::send,q,1,h);
        return graph.append(ports.route(ActionKind::send,a,b,h),q,1,deps);
    }
    ActionId fence(const std::vector<ActionId>& deps) {
        auto id = graph.append(ports.route(ActionKind::fence),0,1,deps);
        if (observed) graph.group_barrier = id;
        return id;
    }
};

unsigned validate_request(CollectiveRequest& req, const Topology& topo, unsigned n) {
    name(req.op);
    for (auto v : {req.hbm_GBps,req.sum_elements_per_us,req.premul_elements_per_us})
        if (v && (!std::isfinite(*v) || *v <= 0)) throw std::invalid_argument("capacities must be finite and positive");
    if (is_exchange(req.op)) {
        if (req.premul_elements_per_us || req.sum_elements_per_us) throw std::invalid_argument("AllToAll has no reduction");
        if (req.op == Collective::all_to_all && req.input_bytes % n) throw std::invalid_argument("equal AllToAll needs a whole byte count per peer");
        return 1;
    }
    if (req.premul_elements_per_us && (req.op != Collective::reduce_scatter || req.dtype == "int32"))
        throw std::invalid_argument("PREMUL_SUM is a floating-point ReduceScatter operation");
    const auto& rates = topo.config().communication.sum_elements_per_us;
    if (!req.sum_elements_per_us && rates && rates->count(req.dtype)) req.sum_elements_per_us = rates->at(req.dtype);
    unsigned elem = 0;
    if (req.dtype == "float32" || req.dtype == "int32") elem = 4;
    if (req.dtype == "float16" || req.dtype == "bfloat16") elem = 2;
    if (!elem || req.input_bytes % elem) throw std::invalid_argument("reduction needs a supported dtype and whole elements");
    if ((req.input_bytes / elem) % n)
        throw std::invalid_argument("per-rank reduction element count must be divisible by group size");
    return elem;
}

unsigned validate_seed(const Row& seed, unsigned limit) {
    if (seed.empty()) throw std::invalid_argument("empty rank group");
    auto sorted = seed;
    std::sort(sorted.begin(),sorted.end());
    if (sorted.back() >= limit || std::adjacent_find(sorted.begin(),sorted.end()) != sorted.end())
        throw std::invalid_argument("group ranks must be distinct and inside the active world");
    unsigned mask = 0;
    for (auto r : seed) mask |= r ^ seed.front();
    return mask;
}

bool power_of_two(unsigned x) { return x && !(x & (x-1)); }

std::vector<Row> translations(const Row& seed, unsigned world, unsigned& observed) {
    unsigned first = *std::min_element(seed.begin(),seed.end());
    std::vector<bool> seen(world);
    std::vector<Row> groups;
    observed = world;
    for (unsigned base = 0; base < world; ++base) {
        if (seen[base]) continue;
        if (base == first) observed = groups.size();
        auto& group = groups.emplace_back();
        for (auto r : seed) {
            unsigned v = base + (r-first);
            if (v >= world || seen[v]) return {};
            seen[v] = true;
            group.push_back(v);
        }
    }
    if (observed == world) return {};
    return groups;
}

} // namespace

struct CollectivePlan::State : ActionGraph {
    CollectiveRequest req;
    CollectiveFabric fabric;
    unsigned elem;
    State(const Topology& topo, unsigned world, unsigned n, const CollectiveRequest& request)
        : req(request), fabric(CollectiveFabric::read(topo)), elem(0) {
        if (!n || world > topo.xpu_count() || world % n) throw std::invalid_argument("group size must divide the active world");
        elem = validate_request(req,topo,n);
        trace = req.timeline;
        metadata.groups = world ? world/n : 1;
        metadata.group_size = n;
        if (req.op == Collective::moe_all_to_allv) bytes_per_work_unit = static_cast<Real>(req.input_bytes) / n;
        const auto& overheads = topo.config().communication.overheads_us;
        auto start = overheads.find(is_exchange(req.op) ? "all_to_all" : std::string(name(req.op)));
        metadata.startup_us = start == overheads.end() ? 0 : start->second;
        metadata.hbm_GBps = req.hbm_GBps;
        metadata.sum_elements_per_us = req.sum_elements_per_us;
        if (req.op == Collective::allreduce) metadata.group_barrier_us = 0;
    }
    void groups(const std::vector<Row>& gs, unsigned observed, unsigned repeats) {
        timeline_copies = repeats;
        metadata.compression = repeats == 1 ? "explicit_groups" : "repeated_tile";
        CollectivePorts ports(*this,fabric,req,elem,0,0,false,0);
        for (unsigned i = 0; i < gs.size(); ++i)
            GroupBuilder(*this,ports,fabric,req,elem,gs[i],repeats,i==observed,1).ordered_trees();
    }
    void infer(const Row& seed, unsigned mask, unsigned world) {
        const unsigned n = seed.size();
        bool aligned = std::all_of(fabric.unit_sizes.begin(),fabric.unit_sizes.end()-1,power_of_two);
        unsigned tile = 1;
        while (tile <= mask) tile *= 2;
        if (aligned && n == (1u << popcount(mask)) && (!world || world % tile == 0)) {
            Row widths;
            unsigned prev = 1;
            for (auto span : fabric.unit_sizes) {
                unsigned cumulative = widths.size()+1 == fabric.unit_sizes.size()
                                      ? n : 1u << popcount(mask & (span-1));
                widths.push_back(cumulative/prev);
                prev = cumulative;
            }
            const auto tiers = std::count_if(widths.begin(),widths.end(),[](unsigned x){ return x > 1; });
            bool one = std::is_sorted(seed.begin(),seed.end()) &&
                       (is_exchange(req.op) || tiers <= 1 || (!req.hbm_GBps && !req.sum_elements_per_us));
            unsigned copies = 1, folded = 0, inner_tier = 0;
            if (one) {
                copies = n;
                folded = mask;
                metadata.compression = "rank_orbits";
            } else if (std::is_sorted(seed.begin(),seed.end()) && tiers > 1) {
                while (widths[inner_tier] == 1) ++inner_tier;
                copies = widths[inner_tier];
                folded = mask & (fabric.unit_sizes[inner_tier]-1);
                metadata.compression = "ordered_subtrees";
            } else metadata.compression = "representative_group";
            timeline_copies = metadata.groups * copies;
            CollectivePorts ports(*this,fabric,req,elem,mask,world,true,folded);
            GroupBuilder builder(*this,ports,fabric,req,elem,seed,metadata.groups,true,copies);
            if (one) builder.symmetric(widths);
            else builder.ordered_trees(inner_tier);
            return;
        }
        if (!world) { groups({seed},0,1); return; }
        // Identical aligned tiles are independent: their ranks never send outside
        // the tile. Blade and Leaf cuts used by inter-unit sends lie inside it.
        unsigned observed;
        if (aligned && world % tile == 0 && tile % n == 0 && tile < world) {
            Row local;
            for (auto r : seed) local.push_back(r % tile);
            auto tiled = translations(local,tile,observed);
            if (!tiled.empty()) {
                unsigned offset = seed.front() - seed.front() % tile;
                if (req.view_rank) {
                    if (*req.view_rank < offset) throw std::invalid_argument("view rank is outside the seed group");
                    *req.view_rank -= offset;
                }
                groups(tiled,observed,world/tile);
                metadata.view_rank += offset;
                return;
            }
        }
        auto tiled = translations(seed,world,observed);
        if (tiled.empty()) throw std::invalid_argument("seed translations cannot tile the world; supply explicit groups");
        groups(tiled,observed,1);
    }
};

CollectivePlan::CollectivePlan(const Topology& topo, unsigned world, const Row& seed, const CollectiveRequest& req) {
    auto mask = validate_seed(seed,world ? world : static_cast<unsigned>(topo.xpu_count()));
    auto state = std::make_shared<State>(topo,world,seed.size(),req);
    state->infer(seed,mask,world);
    state_ = std::move(state);
}

CollectivePlan::CollectivePlan(const Topology& topo, unsigned world, const std::vector<Row>& gs,
                               unsigned observed, const CollectiveRequest& req) {
    if (!world || world > topo.xpu_count() || gs.empty() || observed >= gs.size() || gs.front().empty() ||
        gs.size() != world / gs.front().size() || world % gs.front().size())
        throw std::invalid_argument("explicit groups must cover the world, with a valid observed group");
    std::vector<bool> seen(world);
    for (const auto& group : gs) {
        if (group.size() != gs.front().size()) throw std::invalid_argument("unequal explicit group sizes");
        for (auto r : group) {
            if (r >= world || seen[r]) throw std::invalid_argument("overlap or out-of-range rank in explicit partition");
            seen[r] = true;
        }
    }
    auto state = std::make_shared<State>(topo,world,gs.front().size(),req);
    state->groups(gs,observed,1);
    state_ = std::move(state);
}

CollectiveResult CollectivePlan::solve() const { return state_->run(); }

} // namespace comm
