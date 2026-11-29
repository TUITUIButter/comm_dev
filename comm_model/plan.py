"""Build a rotating broadcast tree for each input block and fold equivalent routes."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .domain import MAX_RANKS, RankDomain
from .fabric import Fabric, Real
from .topology import Topology, require

MESH, POD, SUPERPOD, CLUSTER = range(4)


@dataclass(slots=True)
class Role:
    blade: int
    copies: int
    mesh_peers: int
    in_group: int = 0
    on_blade: int = 0
    in_pod: int = 0
    in_superpod: int = 0


@dataclass(frozen=True, slots=True)
class Route:
    src: int
    dst: int
    hop: int
    fanout: int
    ports: tuple


@dataclass(slots=True)
class Plan:
    fabric: Fabric
    world: int
    view_rank: int
    group_size: int
    groups: int
    trace: bool
    group_first: int = 0
    mask: int | None = None
    view: int = 0
    active_blades: int = 0
    active_pods: int = 0
    active_superpods: int = 1
    pod_shapes: int = 0
    roles: list[Role] = field(default_factory=list)
    blade_copies: list[int] = field(default_factory=list)
    leaf_copies: list[int] = field(default_factory=list)
    blade_leaf: list[int] = field(default_factory=list)
    slices: list = field(default_factory=list)
    peers: list = field(default_factory=lambda: [[], [], [], []])
    routes: list[Route] = field(default_factory=list)
    capacity: list[Real] = field(default_factory=list)
    routes_using: list = field(default_factory=list)
    forward: list = field(default_factory=list)

    def port_capacities(self, f):
        capacity = [r.copies * f.access for r in self.roles for _ in range(2)]
        branch_rates = (f.pod, f.superpod) + (f.cluster[:2] if f.cluster else ())
        for bandwidth in branch_rates:
            capacity.extend(n * bandwidth for n in self.blade_copies for _ in range(2))
        if f.cluster:
            capacity.extend(n * f.cluster[2] for n in self.leaf_copies for _ in range(2))
        return capacity

    def init_ports(self):
        self.capacity = self.port_capacities(self.fabric)
        self.routes_using = [[] for _ in self.capacity]
        self.forward = [([], []) for _ in self.roles]

    def branch(self, blade, hop):
        return 2 * (len(self.roles) + (hop - 1) * len(self.blade_copies) + blade)

    def leaf_port(self, blade):
        return 2 * (len(self.roles) + 4 * len(self.blade_copies) + self.blade_leaf[blade])

    def add_route(self, src, dst, hop, fanout):
        if not fanout:
            return
        a, b = self.roles[src].blade, self.roles[dst].blade
        # A cluster byte uses four of the eight access planes at twice the per-plane load.
        units = 2 if hop == CLUSTER else 1
        ports = ((2*src, units), (2*dst+1, units), (self.branch(a, hop), 1), (self.branch(b, hop)+1, 1))
        index = len(self.routes)
        if hop == CLUSTER:
            ports += ((self.branch(a, 4), 1), (self.branch(b, 4)+1, 1),
                      (self.leaf_port(a), 1), (self.leaf_port(b)+1, 1))
        else:
            self.forward[src][hop-1].append(index)
        for port, _ in ports:
            self.routes_using[port].append(index)
        self.routes.append(Route(src, dst, hop, fanout, ports))


def _axis(plan, mask, isolated):
    fields = (mask & 7, mask & 56, mask & 960, mask & ~1023)
    c, b, d, s = (1 << part.bit_count() for part in fields)
    view, world = plan.view_rank, plan.world
    plan.mask = mask
    plan.group_first = view & ~mask
    plan.active_blades, plan.active_pods, plan.active_superpods = b*d*s, d*s, s
    plan.pod_shapes = 1
    plan.blade_copies = [b*d*s if isolated else (world+7)//8]

    def local(width, count):
        return count if isolated else min(width, world - view//width*width)

    plan.roles = [Role(0, world, c-1, plan.group_size, local(8, c), local(64, c*b), local(1024, c*b*d))]
    if plan.fabric.cluster:
        plan.leaf_copies = [1 << (mask & ~511).bit_count() if isolated else (world+511)//512]
        plan.blade_leaf = [0]
    plan.slices = [(0,)*c]
    plan.init_ports()
    for hop, count in ((POD, b), (SUPERPOD, d), (CLUSTER, s)):
        plan.add_route(0, 0, hop, count-1)
    if plan.trace:
        for hop, part in enumerate(fields):
            bits = part
            while bits:
                plan.peers[hop].append(view ^ bits)
                bits = (bits-1) & part
            plan.peers[hop].sort()


def _placement(domain, sort_pods=True):
    """Return physical cards in ordered blades, PoDs and SuperPoDs; stable ties use physical ID."""
    blades = defaultdict(list)
    for rank in domain:
        blades[rank//8].append(rank)
    pods = defaultdict(list)
    for blade, members in blades.items():
        pods[blade//8].append(members)
    superpods = defaultdict(list)
    for pod, members in pods.items():
        members.sort(key=len, reverse=True)
        superpods[pod//16].append(members)
    if sort_pods:
        for members in superpods.values():
            members.sort(key=lambda pod: -sum(map(len, pod)))
    return list(superpods.values())


def _labels(keys):
    ids = {}
    return [ids.setdefault(key, len(ids)) for key in keys]


def _slots(shapes):
    """Slot classes preserve both the rotating landing slot and its number of preimages."""
    widths = sorted(set(map(len, shapes)))
    width = widths[-1]
    labels = _labels(tuple(row[i] if i < len(row) else 0 for row in shapes) for i in range(width))
    while True:
        keys = []
        for i in range(width):
            key = [labels[i]]
            for n in widths:
                key.append(labels[i % n])
                key.append(tuple(sorted(Counter(labels[i::n] if i < n else ()).items())))
            keys.append(tuple(key))
        new = _labels(keys)
        if new == labels:
            break
        labels = new
    counts = Counter(labels)
    return labels, [labels.index(k) for k in counts], counts


def _single_superpod(plan, domain):
    pods = _placement(domain, sort_pods=False)[0]
    shapes = [tuple(map(len, pod)) for pod in pods]
    copies = Counter(shapes)
    blade_class, blade_first, n_blades = _slots(copies)
    counts = sorted({n for shape in copies for n in shape})
    card_class, card_first, n_cards = _slots([(1,)*n for n in counts])
    plan.pod_shapes = len(copies)
    plan.active_pods = len(pods)
    plan.active_blades = sum(map(len, pods))
    view = plan.view_rank
    for pod_idx, pod in enumerate(pods):
        for blade_idx, blade in enumerate(pod):
            if view in blade:
                view_pod, view_blade, view_card = pod_idx, blade_idx, blade.index(view)
    selected = shapes[view_pod]
    blade_ids, role_ids = {}, {}
    positions = []
    for shape, multiplicity in copies.items():
        for bc, bs in enumerate(blade_first):
            if bs >= len(shape):
                continue
            blade_id = len(plan.blade_copies)
            blade_ids[shape, bc] = blade_id
            physical_blades = multiplicity * n_blades[bc]
            plan.blade_copies.append(physical_blades)
            members = []
            for cc, cs in enumerate(card_first):
                if cs >= shape[bs]:
                    continue
                i = len(plan.roles)
                role_ids[blade_id, cc] = i
                members.extend([i]*n_cards[cc])
                instances = physical_blades * n_cards[cc]
                on_blade = n_cards[cc] if (shape, bc) == (selected, blade_class[view_blade]) else 0
                in_pod = instances//multiplicity if shape == selected else 0
                plan.roles.append(Role(blade_id, instances, shape[bs]-1, instances, on_blade, in_pod))
                positions.append((shape, bs, cs))
            plan.slices.append(members)
    plan.view = role_ids[blade_ids[selected, blade_class[view_blade]], card_class[view_card]]
    plan.init_ports()
    for src, (shape, bs, cs) in enumerate(positions):
        def landing(remote, slot):
            blade = blade_ids[remote, blade_class[slot]]
            return role_ids[blade, card_class[cs % remote[slot]]]

        for bc, slot in enumerate(blade_first):
            if slot < len(shape):
                plan.add_route(src, landing(shape, slot), POD, n_blades[bc] - (bc == blade_class[bs]))
        for remote, multiplicity in copies.items():
            plan.add_route(src, landing(remote, bs % len(remote)), SUPERPOD, multiplicity - (shape == remote))
    if plan.trace:
        for i, pod in enumerate(pods):
            if i == view_pod:
                for j, blade in enumerate(pod):
                    if j == view_blade:
                        plan.peers[MESH] = [r for r in blade if r != view]
                    else:
                        plan.peers[POD].append(blade[view_card % len(blade)])
            else:
                blade = pod[view_blade % len(pod)]
                plan.peers[SUPERPOD].append(blade[view_card % len(blade)])


def _units(physical, width):
    children = defaultdict(list)
    for i, r in enumerate(physical):
        children[r//width].append(i)
    parent = [key for key, group in enumerate(children.values()) for _ in group]
    return list(children), list(children.values()), parent


def _unit_classes(children, labels):
    return _labels(tuple(sorted(labels[i] for i in group)) for group in children)


def _partition(plan, active, groups):
    require(plan.groups == len(groups) and all(len(g) == plan.group_size for g in groups),
            "partition must cover the active world with equal-size groups")
    physical = list(active)
    index = {rank: i for i, rank in enumerate(physical)}
    blades, on_blade, blade_of = _units(physical, 8)
    _, on_leaf, leaf_of = _units(blades, 64)
    _, in_pods, _ = _units(blades, 8)
    send = [[[], [], []] for _ in physical]
    recv = [[[], [], []] for _ in physical]
    mesh = [-1] * len(physical)
    slices = []
    selected = None
    for group in groups:
        superpods = _placement(group)
        observed = plan.view_rank in group
        if observed:
            selected = group
            plan.group_first = group.first
            plan.active_superpods = len(superpods)
            plan.active_pods = sum(map(len, superpods))
            plan.active_blades = sum(len(p) for sp in superpods for p in sp)
        for sp in superpods:
            for ps, pod in enumerate(sp):
                for bs, blade in enumerate(pod):
                    members = []
                    for cs, rank in enumerate(blade):
                        require(rank in index, "out-of-world rank in partition")
                        src = index[rank]
                        require(mesh[src] == -1, "overlapping groups in partition")
                        members.append(src)
                        mesh[src] = len(blade) - 1
                        tracing = plan.trace and rank == plan.view_rank
                        if tracing:
                            plan.peers[MESH] = [r for r in blade if r != rank]

                        def connect(hop, dst_blade):
                            dst_rank = dst_blade[cs % len(dst_blade)]
                            dst = index.get(dst_rank)
                            require(dst is not None, "out-of-world rank in partition")
                            send[src][hop-1].append(dst)
                            recv[dst][hop-1].append(src)
                            if tracing:
                                plan.peers[hop].append(dst_rank)

                        for other in pod:
                            if other is not blade:
                                connect(POD, other)
                        for other in sp:
                            if other is not pod:
                                connect(SUPERPOD, other[bs % len(other)])
                        for other in superpods:
                            if other is not sp:
                                landing = other[ps % len(other)]
                                connect(CLUSTER, landing[bs % len(landing)])
                    slices.append(members)
    require(selected is not None and -1 not in mesh, "partition leaves uncovered cards")
    # Equitable refinement uses directional neighbor multisets and physical port occupancy.
    ranks = mesh
    while True:
        bc = _unit_classes(on_blade, ranks)
        if plan.fabric.cluster:
            lc = _unit_classes(on_leaf, bc)
            bc = _labels((b, lc[leaf_of[i]]) for i, b in enumerate(bc))
        keys = ((r, bc[blade_of[i]], *(tuple(sorted(ranks[p] for p in peers))
                                     for peers in (*send[i], *recv[i]))) for i, r in enumerate(ranks))
        new = _labels(keys)
        if new == ranks:
            break
        ranks = new
    plan.blade_copies = list(Counter(bc).values())
    if plan.fabric.cluster:
        plan.leaf_copies = list(Counter(lc).values())
        plan.blade_leaf = [0]*len(plan.blade_copies)
        for i, b in enumerate(bc):
            plan.blade_leaf[b] = lc[leaf_of[i]]
    plan.pod_shapes = len(set(_unit_classes(in_pods, bc)))
    plan.view = ranks[index[plan.view_rank]]
    representatives = []
    for i, (rank, label) in enumerate(zip(physical, ranks)):
        if label == len(plan.roles):
            plan.roles.append(Role(bc[blade_of[i]], 0, mesh[i]))
            representatives.append(i)
        role = plan.roles[label]
        role.copies += 1
        role.in_group += rank in selected
        role.on_blade += rank//8 == plan.view_rank//8
        role.in_pod += rank//64 == plan.view_rank//64
        role.in_superpod += rank//1024 == plan.view_rank//1024
    plan.slices = sorted({tuple(sorted(ranks[i] for i in members)) for members in slices})
    plan.init_ports()
    for src, idx in enumerate(representatives):
        for hop, peers in enumerate(send[idx], POD):
            for dst, fanout in sorted(Counter(ranks[i] for i in peers).items()):
                plan.add_route(src, dst, hop, fanout)


def _translated(seed, world):
    offsets = [r - seed.first for r in seed]
    used = bytearray(world)
    groups = []
    for base in range(world):
        if used[base]:
            continue
        group = RankDomain()
        for offset in offsets:
            rank = base + offset
            require(rank < world and not used[rank], "seed translations cannot cover world; use explicit groups")
            used[rank] = 1
            group.add_range(rank, rank)
        groups.append(group)
    require(any(g.first == seed.first for g in groups), "seed missing from inferred partition")
    return groups


def prepare(topo: Topology, selection, view: int, world: int | None, trace: bool) -> Plan:
    require(type(view) is int, "view rank must be an integer")
    isolated = world is None
    is_seed = isinstance(selection, RankDomain)
    require(is_seed or (not isolated and bool(selection)), "expected a seed domain or a full partition")
    seed = selection if is_seed else selection[0]
    n = len(seed)
    if isolated:
        require(view in seed and seed.last < topo.xpu_count, "rank outside domain or physical topology")
        world = n
    else:
        require(type(world) is int and 0 < world <= min(topo.xpu_count, MAX_RANKS)
                and 0 <= view < world, "world or view rank outside physical topology")
        require(n and world % n == 0 and seed.last < world, "invalid group size or seed rank")
    plan = Plan(Fabric.from_topology(topo), world, view, n, world//n, trace, seed.first)
    if not is_seed:
        _partition(plan, RankDomain.prefix(world), selection)
        return plan
    mask = seed.varying_bits
    axis = len(seed) == 1 << mask.bit_count()
    aligned = (world & -world) - 1
    if axis and (isolated or (mask & ~aligned) == 0):
        _axis(plan, mask, isolated)
    elif isolated or plan.groups == 1:
        if axis:
            _axis(plan, mask, True)
        elif plan.fabric.cluster:
            _partition(plan, seed, [seed])
        else:
            _single_superpod(plan, seed)
    else:
        _partition(plan, RankDomain.prefix(world), _translated(seed, world))
    return plan
