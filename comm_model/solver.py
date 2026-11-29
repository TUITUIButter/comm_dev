"""Discrete-event AllGather on rotating trees with max-min shared directional ports."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal, localcontext
from heapq import heapify, heappop, heappush
from math import inf
from sys import float_info

from .domain import RankDomain
from .fabric import EXTENDED, Fabric, Real
from .plan import CLUSTER, MESH, POD, SUPERPOD, Plan, prepare
from .topology import Topology, uint


@dataclass(slots=True)
class Traffic:
    tx: list[int] = field(default_factory=lambda: [0]*4)
    rx: list[int] = field(default_factory=lambda: [0]*4)


@dataclass(slots=True)
class FabricInterval:
    begin_us: Real
    end_us: Real
    tx_flows: list[int]
    rx_flows: list[int]
    tx_gbps: list[Real]
    rx_gbps: list[Real]
    saturated: list[bool]


@dataclass(slots=True)
class MeshRelease:
    ready_us: Real
    drain_us: Real
    blocks_per_peer: int
    peers: int


@dataclass(slots=True)
class AllGatherResult:
    ranks: int
    view_rank: int
    active_blades: int
    active_pods: int
    active_superpods: int
    cluster_topology: bool
    rank_roles: int
    blade_roles: int
    pod_shapes: int
    fabric_routes: int
    input_bytes: int
    world_size: int
    group_count: int
    group_first_rank: int
    member_mask: int | None
    startup_us: Real
    elapsed_us: Real
    round_elapsed_us: Real
    initial_peers: list
    p2p_messages: int = 0
    world_p2p_messages: int = 0
    card: Traffic = field(default_factory=Traffic)
    blade: Traffic = field(default_factory=Traffic)
    pod: Traffic = field(default_factory=Traffic)
    superpod: Traffic = field(default_factory=Traffic)
    last_arrival_us: list[Real] = field(default_factory=lambda: [0]*4)
    fabric_timeline: list[FabricInterval] = field(default_factory=list)
    mesh_releases: list[MeshRelease] = field(default_factory=list)

    @property
    def useful_rx_gbps_per_card(self):
        return (self.ranks-1)*self.input_bytes/(1000*self.elapsed_us) if self.elapsed_us else 0.0


@dataclass(slots=True)
class InFlight:
    count: int = 0
    service: Real = 0
    batches: deque = field(default_factory=deque)


def _fair_rates(plan, flows):
    """Progressive filling. Each queued message consumes its own share on every port."""
    spare = plan.capacity.copy()
    weights = [0]*len(spare)
    rates = [0]*len(flows)
    for route, flow in zip(plan.routes, flows):
        if flow.count:
            for port, units in route.ports:
                weights[port] += flow.count * units
    limits = [(spare[i]/n, i) for i, n in enumerate(weights) if n]
    heapify(limits)
    while limits:
        bound, port = heappop(limits)
        if not weights[port]:
            continue
        # Freezing routes on another port can increase this lower bound.
        rate = max(bound, spare[port] / weights[port])
        if limits and rate > limits[0][0]:
            heappush(limits, (rate, port))
            continue
        for i in plan.routes_using[port]:
            count = flows[i].count
            if not count or rates[i]:
                continue
            rates[i] = rate
            for k, units in plan.routes[i].ports:
                load = count * units
                spare[k] -= rate * load
                weights[k] -= load
    return rates


def _due(deadline, now, tolerance):
    return deadline <= now or deadline-now <= tolerance * abs(now)


class _Timeline:
    def __init__(self, plan, result):
        self.plan = plan
        self.out = result
        self.flows = [InFlight() for _ in plan.routes]
        self.traffic = [Traffic() for _ in plan.roles]
        self.mesh_ready = [0]*len(plan.roles)
        self.mesh_drain = [0]*len(plan.roles)
        self.arrivals = []
        self.mesh_arrivals = []
        self.now = 0
        self.tolerance = (Decimal(8) / (1 << 63) if isinstance(plan.fabric.direct, Decimal)
                          else 8 * float_info.epsilon)

    def run(self):
        p = self.plan
        for role in range(len(p.roles)):
            self.release_mesh(role, 1, 0)
        for i in range(len(p.routes)):
            self.send(i, 1)
        while True:
            rates = _fair_rates(p, self.flows)
            when = self.arrivals[0][0] if self.arrivals else inf
            active = []
            for i, f in enumerate(self.flows):
                if f.count:
                    if rates[i] <= 0:
                        raise ArithmeticError("active P2P has no bandwidth")
                    end = self.now + max(0, f.batches[0][0] - f.service)/rates[i]
                    active.append((i, end))
                    when = min(when, end)
            if when == inf:
                break
            if p.trace and when > self.now and active:
                self.trace(when, rates, active)
            dt = when - self.now
            self.now = when
            for i, end in active:
                self.flows[i].service += rates[i]*dt
                if _due(end, when, self.tolerance):
                    self.finish(i)
            while self.arrivals and _due(self.arrivals[0][0], when, self.tolerance):
                _, dst, hop, copies = heappop(self.arrivals)
                for h in range(POD, hop):
                    for route in p.forward[dst][h-1]:
                        self.send(route, copies)
            self.drain_mesh(when)
        self.drain_mesh(inf)
        self.summarize()

    def send(self, i, blocks):
        p, out = self.plan, self.out
        r = p.routes[i]
        copies = blocks*r.fanout
        messages = p.roles[r.src].copies * copies
        incoming, remainder = divmod(messages, p.roles[r.dst].copies)
        if remainder:
            raise ArithmeticError("unequal arrivals in one rank role")
        self.traffic[r.src].tx[r.hop] += copies
        self.traffic[r.dst].rx[r.hop] += incoming
        f = self.flows[i]
        f.count += messages
        target = f.service + out.input_bytes
        if f.batches and f.batches[-1][0] == target:
            f.batches[-1][1] += messages
        else:
            f.batches.append([target, messages])

    def arrival(self, role, hop, time):
        out = self.out
        out.round_elapsed_us = max(out.round_elapsed_us, time)
        if self.plan.roles[role].in_group:
            out.last_arrival_us[hop] = max(out.last_arrival_us[hop], time)

    def finish(self, i):
        p, flow = self.plan, self.flows[i]
        route = p.routes[i]
        completed = 0
        while True:
            target, count = flow.batches.popleft()
            flow.service = max(flow.service, target)
            completed += count
            if not flow.batches or not _due(flow.batches[0][0], flow.service, self.tolerance):
                break
        flow.count -= completed
        if not flow.count:
            flow.service = 0
        time = self.now + p.fabric.latency[route.hop]
        dst = route.dst
        self.arrival(dst, route.hop, time + p.fabric.launch)
        copies = completed // p.roles[dst].copies
        heappush(self.mesh_arrivals, (time, dst, copies))
        if ((route.hop > POD and p.forward[dst][0]) or (route.hop > SUPERPOD and p.forward[dst][1])):
            heappush(self.arrivals, (time, dst, route.hop, copies))

    def drain_mesh(self, until):
        while self.mesh_arrivals and self.mesh_arrivals[0][0] <= until:
            time, role, count = heappop(self.mesh_arrivals)
            self.release_mesh(role, count, time)

    def release_mesh(self, role, blocks, ready):
        p, out = self.plan, self.out
        self.mesh_ready[role] += blocks
        peers = p.roles[role].mesh_peers
        if not peers:
            return
        # Each peer has a separate directed link. Mesh messages are terminal.
        drain = max(ready, self.mesh_drain[role]) + blocks*out.input_bytes/p.fabric.direct
        self.mesh_drain[role] = drain
        self.arrival(role, MESH, p.fabric.launch + drain + p.fabric.latency[MESH])
        if p.trace and role == p.view:
            at, end = ready + p.fabric.launch, drain + p.fabric.launch
            logs = out.mesh_releases
            if logs and logs[-1].ready_us == at:
                logs[-1].blocks_per_peer += blocks
                logs[-1].drain_us = end
            else:
                logs.append(MeshRelease(at, end, blocks, peers))

    def trace(self, when, rates, active):
        p, view = self.plan, self.plan.view
        used = [0]*len(p.capacity)
        copies = p.roles[view].copies
        interval = FabricInterval(self.now + p.fabric.launch, when + p.fabric.launch,
                                  [0]*3, [0]*3, [0]*3, [0]*3, [False]*12)
        for i, _ in active:
            route, n = p.routes[i], self.flows[i].count
            total = rates[i]*n
            for port, units in route.ports:
                used[port] += total * units
            h = route.hop - 1
            if route.src == view:
                interval.tx_flows[h] += n//copies
                interval.tx_gbps[h] += total/copies/1000
            if route.dst == view:
                interval.rx_flows[h] += n//copies
                interval.rx_gbps[h] += total/copies/1000
        blade = p.roles[view].blade
        ports = [2*view, p.branch(blade, POD), p.branch(blade, SUPERPOD)]
        if p.fabric.cluster:
            ports.extend((p.branch(blade, CLUSTER), p.branch(blade, 4), p.leaf_port(blade)))
        for k, port in enumerate(ports):
            for direction in (0, 1):
                i = port + direction
                interval.saturated[2*k+direction] = used[i]/p.capacity[i] >= 1-1e-12
        self.out.fabric_timeline.append(interval)

    def summarize(self):
        p, out = self.plan, self.out
        for members in p.slices:
            if sum(self.mesh_ready[i] for i in members) != out.ranks:
                raise ArithmeticError("incomplete dissemination at blade")
        for i, (r, traffic) in enumerate(zip(p.roles, self.traffic)):
            traffic.tx[MESH] = r.mesh_peers*self.mesh_ready[i]
            traffic.rx[MESH] = out.ranks - self.mesh_ready[i]
            if sum(traffic.rx) + 1 != out.ranks:
                raise ArithmeticError("incomplete AllGather")
            sends = sum(traffic.tx)
            out.p2p_messages += r.in_group*sends
            out.world_p2p_messages += r.copies*sends
            for cut, copies, first in ((out.blade, r.on_blade, POD), (out.pod, r.in_pod, SUPERPOD),
                                       (out.superpod, r.in_superpod, CLUSTER)):
                for hop in range(first, CLUSTER+1):
                    cut.tx[hop] += copies * traffic.tx[hop]
                    cut.rx[hop] += copies * traffic.rx[hop]
        if (out.p2p_messages != out.ranks*(out.ranks-1)
                or out.world_p2p_messages != out.world_size*(out.ranks-1)):
            raise ArithmeticError("wrong number of AllGather messages")
        out.card = self.traffic[p.view]
        out.elapsed_us = max(out.last_arrival_us)


def _evaluate(plan: Plan, input_bytes: int) -> AllGatherResult:
    launch = plan.fabric.launch
    result = AllGatherResult(plan.group_size, plan.view_rank, plan.active_blades, plan.active_pods,
                             plan.active_superpods, bool(plan.fabric.cluster), len(plan.roles),
                             len(plan.blade_copies), plan.pod_shapes, len(plan.routes), input_bytes,
                             plan.world, plan.groups, plan.group_first, plan.mask, launch, launch, launch,
                             [list(peers) if input_bytes else [] for peers in plan.peers])
    if plan.group_size > 1 and input_bytes:
        _Timeline(plan, result).run()
    return result


def _needs_extended(plan, size):
    f = plan.fabric
    if isinstance(f.direct, Decimal) or size.bit_length() > 53:
        return True
    if not size or plan.group_size == 1:
        return False
    rates = (f.direct, f.access, f.pod, f.superpod) + (f.cluster or ())
    # A serial upper bound compares the timeline's floating-point resolution to
    # the shortest propagation or block service interval that it must distinguish.
    work_us = 2 * size * plan.world * (plan.group_size-1) / min(rates)
    horizon = f.launch + 4*max(f.latency) + work_us
    tick = min((t for t in f.latency if t > 0), default=inf)
    return 8*float_info.epsilon*horizon >= min(tick, size/max(rates))


def _solve(plan: Plan, input_bytes: int) -> AllGatherResult:
    uint(input_bytes)
    if not _needs_extended(plan, input_bytes):
        return _evaluate(plan, input_bytes)
    with localcontext(EXTENDED):
        fabric = Fabric.from_topology(plan.fabric.source, extended=True)
        precise = replace(plan, fabric=fabric, capacity=plan.port_capacities(fabric))
        return _evaluate(precise, input_bytes)


class WorldAllGatherPlan:
    """Prepare a concurrent partition once; each solve starts a fresh timeline."""

    def __init__(self, topology: Topology, world_size: int, seed: RankDomain | Sequence[RankDomain],
                 view_rank: int, timeline: bool = False):
        self._plan = prepare(topology, seed, view_rank, world_size, timeline)

    def solve(self, input_bytes: int) -> AllGatherResult:
        return _solve(self._plan, input_bytes)


def atlas_allgather(topology: Topology, domain: RankDomain, input_bytes: int,
                   view_rank: int, timeline: bool = False) -> AllGatherResult:
    return _solve(prepare(topology, domain, view_rank, None, timeline and bool(input_bytes)), input_bytes)


def atlas_allgather_world(topology: Topology, world_size: int, seed: RankDomain | Sequence[RankDomain],
                         input_bytes: int, view_rank: int, timeline: bool = False) -> AllGatherResult:
    return WorldAllGatherPlan(topology, world_size, seed, view_rank, timeline and bool(input_bytes)).solve(input_bytes)
