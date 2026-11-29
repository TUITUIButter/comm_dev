"""Project Atlas wiring onto the directed capacities used by the fluid solver."""

from dataclasses import dataclass, field
from decimal import Context, Decimal, localcontext
from sys import float_info

from .domain import MAX_RANKS
from .topology import Topology, require

Real = float | Decimal
EXTENDED = Context(prec=32)
_MAX_PORT_RATE = float_info.max / (2 * MAX_RANKS)


@dataclass(frozen=True, slots=True)
class Fabric:
    direct: Real                 # bytes/us per directed mesh link
    access: Real                 # per card
    pod: Real                    # per blade
    superpod: Real               # per blade
    cluster: tuple[Real, Real, Real] | None  # L1-1825, 1825-Leaf per blade, Spine per Leaf pair
    latency: tuple
    launch: Real
    source: Topology = field(repr=False, compare=False)

    @classmethod
    def from_topology(cls, topo: Topology, extended: bool = False):
        levels = topo.hierarchy
        cluster = len(levels) == 4
        names = tuple(g.name for g in levels)
        require(names in (("node", "pod", "network"), ("node", "pod", "superpod", "cluster"))
                and tuple(g.xpus_per_unit for g in levels[:3]) == (8, 64, 1024)
                and tuple(len(g.connections) for g in levels) == ((3, 1, 1, 3) if cluster else (2, 1, 1))
                and topo.xpu_count <= MAX_RANKS, "expected Atlas SuperPoD or Atlas Leaf-Spine cluster")
        require(not topo.has_resource_pools, "extra resource pools are unsupported by this Atlas model")

        def bandwidth(level, owner, source, first, nsrc, target, start, ndst, kind, replicas):
            group = levels[level]
            for wire in group.connections:
                src, dst = wire.src, wire.tar
                if (src.owner, src.component, src.devices.start, dst.owner, dst.component, dst.devices.start) != (
                        owner, source, first, group.name, target, start):
                    continue
                require(wire.kind == kind and wire.duplex == "full" and wire.pattern == "all"
                        and (src.count, dst.count) == (nsrc, ndst) and wire.links and wire.links % replicas == 0
                        and not (cluster and (src.indices or dst.indices))
                        and not (cluster and kind == "CLOS" and wire.planes != 8)
                        and (kind != "GROUPED" or (len(src.devices) == 1 and wire.group_size == (64, 1))),
                        f"unexpected Atlas wiring in {group.name}: {source} -> {target}")
                util = topo.utilization if wire.utilization is None else wire.utilization
                if extended:
                    return (wire.links // replicas) * Decimal.from_float(wire.bandwidth) * 1000 * Decimal.from_float(util)
                return (wire.links // replicas) * wire.bandwidth * 1000 * util
            raise ValueError(f"missing Atlas wiring {source} -> {target}")

        node = topo.units["node"].devices
        l1 = node.get("SWITCH_L1", 0)
        direct = bandwidth(0, "node", "NPU", 0, 8, "NPU", 0, 8, "FULLMESH", 28)
        access = bandwidth(0, "node", "NPU", 0, 8, "SWITCH_L1", 0, l1, "CLOS", 8)
        pod = bandwidth(1, "node", "SWITCH_L1", 0, 8*l1, "SWITCH_L2", 0,
                        topo.units["pod"].devices.get("SWITCH_L2", 0), "CLOS", 8)
        sp = bandwidth(2, "node", "SWITCH_L1", 0, 128*l1, "5808", 0,
                       topo.units[names[2]].devices.get("5808", 0), "CLOS", 128)
        external = None
        if cluster:
            nodes = levels[0].instances
            pairs = nodes // 64
            devices = topo.units["cluster"].devices
            require(l1 == 8 and node.get("1825") == 2 and devices.get("Leaf") == 2*pairs,
                    "expected four of eight L1 planes and two 1825/Leaf banks")
            down = bandwidth(0, "node", "SWITCH_L1", 0, 4, "1825", 0, 2, "FULLMESH", 1)
            a = bandwidth(3, "node", "1825", 1, nodes, "Leaf", 0, pairs, "GROUPED", nodes)
            b = bandwidth(3, "node", "1825", 0, nodes, "Leaf", pairs, pairs, "GROUPED", nodes)
            up = bandwidth(3, "cluster", "Leaf", 0, 2*pairs, "Spine", 0, devices.get("Spine", 0),
                           "FULLMESH", pairs)
            external = (down, 2*min(a, b), up)
        speeds = (direct, access, pod, sp) + (external or ())
        if not extended and any(not float_info.min <= rate <= _MAX_PORT_RATE for rate in speeds):
            with localcontext(EXTENDED):
                return cls.from_topology(topo, extended=True)
        delays = tuple(g.latency for g in levels) + (() if cluster else (0.0,))
        launch = topo.overheads.get("allgather", 0.0)
        if extended:
            delays = tuple(map(Decimal.from_float, delays))
            launch = Decimal.from_float(launch)
        return cls(direct, access, pod, sp, external, delays, launch, topo)
