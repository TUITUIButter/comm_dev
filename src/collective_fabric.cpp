#include "collective_graph.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace comm::detail {

CollectiveFabric CollectiveFabric::read(const Topology& topo) {
    const auto& levels = topo.hierarchy();
    if (levels.size() != 2) {
        auto f = read_fabric(topo);
        unsigned leaf = f.cluster ? cards * f.cluster->blades_per_leaf : 0;
        Row sizes;
        for (const auto& level : levels) sizes.push_back(static_cast<unsigned>(level.xpus_per_unit));
        return {f, cards, leaf, sizes, false};
    }
    // One switch per node and one common spine. Both intra- and inter-node
    // sends touch exactly the same directional card access ports.
    const auto& cfg = topo.config();
    const auto blade = levels[0].xpus_per_unit;
    if (topo.xpu_count() > RankDomain::max_ranks || !cfg.resource_pools.empty())
        throw std::invalid_argument("unsupported two-level Clos deployment or extra resource pools");
    auto capacity = [&](unsigned level, Count sources) -> Real {
        const auto& l = levels[level];
        const auto& u = cfg.units.at(l.name);
        if (l.connections.size() != 1) throw std::invalid_argument("expected one Clos connection per level");
        const auto& c = u.connections.front();
        const auto& e = l.connections.front();
        if (c.type != Wiring::clos || !c.full_duplex || c.pairing != Pairing::all || c.plane_num != 1 ||
            !c.src.indices.empty() || !c.tar.indices.empty() || e.src.count != sources || e.tar.count != 1 ||
            e.tar.kind != DeviceKind::forwarder || e.tar.declaring_unit != l.name ||
            e.src.declaring_unit != levels[0].name ||
            (level == 0 ? e.src.kind != DeviceKind::npu : e.src.component != levels[0].connections[0].tar.component))
            throw std::invalid_argument("expected a full-duplex, single-switch-per-node Clos with one common spine");
        return static_cast<Real>(c.port_gigabytes_per_second) * c.port_num * 1000 *
               c.utilization.value_or(cfg.communication.bandwidth_utilization);
    };
    Fabric f{};
    f.access = capacity(0, blade);
    f.pod = capacity(1, levels[0].instances);
    f.latency = {levels[0].p2p_latency_us, levels[1].p2p_latency_us, 0, 0};
    return {f, static_cast<unsigned>(blade), 0, {static_cast<unsigned>(blade), static_cast<unsigned>(topo.xpu_count())}, true};
}

unsigned CollectiveFabric::tier(unsigned src, unsigned dst) const {
    for (unsigned h = 0; h < unit_sizes.size(); ++h)
        if (src / unit_sizes[h] == dst / unit_sizes[h]) return h;
    throw std::logic_error("rank outside hierarchy");
}

CollectivePorts::CollectivePorts(ActionGraph& graph, const CollectiveFabric& fabric, const CollectiveRequest& req,
                                 unsigned element, unsigned m, unsigned w, bool a, unsigned folded)
    : g(graph), f(fabric), request(req), elem(element), mask(m), world(w), axis(a), folded_mask(folded) {}

Real CollectivePorts::divisor(unsigned span) const {
    if (!axis) return 1;
    // Groups are isomorphic at each physical cut, even when individual rank
    // ordinals are not interchangeable (ordered SUM or a permuted rank list).
    const unsigned local = 1u << popcount(mask & (span - 1));
    unsigned active = world ? std::min(span, world) : local;
    unsigned slots = 1u << popcount(folded_mask & (span - 1));
    return static_cast<Real>(active) / local * slots;
}

unsigned CollectivePorts::port(Port kind, unsigned unit, unsigned direction, Real capacity) {
    auto [it, added] = ids.try_emplace({kind, unit, direction}, g.capacity.size());
    if (added) {
        if (!(capacity > 0) || !std::isfinite(capacity)) throw std::invalid_argument("invalid resource capacity");
        if (g.trace) {
            static constexpr const char* families[] = {"direct", "access", "pod", "superpod",
                "l1_1825", "1825_leaf", "leaf_spine", "hbm", "sum", "premul"};
            std::string label = families[static_cast<unsigned>(kind)];
            if (kind >= Port::access && kind <= Port::leaf_spine) label += direction ? "_rx" : "_tx";
            g.port_families.push_back(std::move(label));
        }
        g.capacity.push_back(capacity);
        g.routes_using_port.emplace_back();
    }
    return it->second;
}

unsigned CollectivePorts::route(ActionKind kind, unsigned src, unsigned dst, unsigned h) {
    auto [it, added] = cache.try_emplace({kind,src,dst,h}, g.routes.size());
    if (!added) return it->second;
    const unsigned id = it->second;
    auto& r = g.routes.emplace_back();
    auto use = [&](Port type, unsigned key, unsigned direction, Real capacity, unsigned amount = 1) {
        const auto p = port(type, key, direction, capacity);
        for (auto& u : r.ports) if (u.id == p) { u.units += amount; return; }
        r.ports.push_back({p, amount});
        g.routes_using_port[p].push_back(id);
    };
    if (kind == ActionKind::send) {
        r.latency = f.atlas.latency[h];
        r.network_tier = h;
        if (h == mesh && !f.switched_local) {
            // One orbit of equally occupied directed pairs in the single-rank plan.
            unsigned peers = src == dst ? (1u << popcount(folded_mask & (f.blade_size - 1))) - 1 : 1;
            use(Port::mesh_link, src, dst, f.atlas.direct * peers);
        } else {
            for (unsigned dir = 0; dir < 2; ++dir) {
                unsigned card = dir ? dst : src, blade = card / f.blade_size;
                use(Port::access, card, dir, f.atlas.access, h == cluster_fabric ? 2 : 1);
                const Real div = divisor(f.blade_size);
                if (h == pod_fabric) use(Port::pod, blade, dir, f.atlas.pod / div);
                if (h == global_fabric) use(Port::global, blade, dir, f.atlas.global / div);
                if (h == cluster_fabric) {
                    const auto& c = f.atlas.cluster.value();
                    use(Port::bridge, blade, dir, c.l1_bridge / div);
                    use(Port::bridge_leaf, blade, dir, c.bridge_leaf / div);
                    use(Port::leaf_spine, card / f.leaf_span, dir, c.leaf_spine / divisor(f.leaf_span));
                }
            }
        }
    }
    if (kind != ActionKind::fence && request.hbm_GBps) {
        Real bw = *request.hbm_GBps * 1000;
        if (kind == ActionKind::send) {
            use(Port::hbm, src, 0, bw);
            use(Port::hbm, dst, 0, bw);
        } else use(Port::hbm, src, 0, bw, kind == ActionKind::sum ? 3 : 2);
    }
    if (kind == ActionKind::sum && request.sum_elements_per_us)
        use(Port::sum, src, 0, *request.sum_elements_per_us * elem);
    if (kind == ActionKind::premul)
        use(Port::premul, src, 0, *request.premul_elements_per_us * elem);
    return id;
}

} // namespace comm::detail
