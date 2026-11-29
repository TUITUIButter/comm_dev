"""Symbolic topology loader for the native JSON/JSONC unit and connection format."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from types import MappingProxyType


UINT64_MAX = (1 << 64) - 1
_SWITCHES = {"SWITCH", "SWITCH_L1", "SWITCH_L2", "5808", "1825", "Leaf", "Spine"}
_PRIMITIVES = {"allreduce", "allgather", "reduce_scatter", "all_to_all", "dispatch",
               "combine", "quantized_reduce_scatter", "p2p"}
_JSON_STRING = r'"(?:\\.|[^"\\])*"'
_COMMENTS = re.compile(_JSON_STRING + r"|//[^\r\n]*|/\*[\s\S]*?\*/")
_TRAILING = re.compile(_JSON_STRING + r"|,\s*(?=[]}])")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _parse(source: bytes) -> dict:
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON key")
        return result

    def trailing(match):
        if match[0][0] == '"':
            return match[0]
        # A trailing comma must follow an element, including in a nested array.
        pos = match.start() - 1
        while pos >= 0 and stripped[pos].isspace():
            pos -= 1
        return match[0] if pos < 0 or stripped[pos] in "[{,:" else ""

    stripped = _COMMENTS.sub(lambda m: m[0] if m[0][0] == '"' else " ", source.decode("utf-8-sig"))
    return json.loads(_TRAILING.sub(trailing, stripped), object_pairs_hook=unique)


def _object(value, where: str, allowed: str | None = None, needed: str = "") -> dict:
    require(isinstance(value, dict), f"{where} must be an object")
    if allowed is not None:
        extra = value.keys() - allowed.split()
        require(not extra, f"{where}: unknown fields {extra}")
    missing = set(needed.split()) - value.keys()
    require(not missing, f"{where}: missing fields {missing}")
    return value


def _array(value) -> list:
    require(isinstance(value, list), "expected an array")
    return value


def _string(value) -> str:
    require(isinstance(value, str) and bool(value), "expected a nonempty string")
    return value


def _id(value) -> str:
    _string(value)
    require(not any(c in value for c in ".[]{}:/"), f"invalid identifier {value!r}")
    return value


def uint(value, minimum=0) -> int:
    require(type(value) is int and minimum <= value <= UINT64_MAX, "unsigned integer outside range")
    return value


def _number(value, *, positive=False, ratio=False) -> float:
    require(type(value) in (int, float), "expected a numeric value")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("expected a finite number") from exc
    require(math.isfinite(value), "expected a finite number")
    require(value > 0 if positive or ratio else value >= 0, "invalid bandwidth, latency or utilization")
    require(not ratio or value <= 1, "utilization must lie in (0,1]")
    return value


@dataclass(frozen=True, slots=True)
class Selector:
    path: str
    indices: tuple[int, ...] = ()

    @classmethod
    def parse(cls, value):
        if isinstance(value, str):
            return cls(_string(value))
        _object(value, "selector", "component indices", "component indices")
        indices = tuple(uint(i) for i in _array(value["indices"]))
        require(bool(indices), "empty endpoint selection")
        return cls(_string(value["component"]), indices)


@dataclass(frozen=True, slots=True)
class Endpoint:
    owner: str
    component: str
    kind: str
    children: tuple[range, ...]
    devices: range
    indices: tuple[int, ...]
    count: int

    def local(self, i):
        return self.devices.start + (self.indices[i] if self.indices else i) % _width(self.devices)

    def location(self, i):
        ordinal = self.indices[i] if self.indices else i
        coords = []
        for part in (self.devices, *reversed(self.children)):
            ordinal, slot = divmod(ordinal, _width(part))
            coords.append(part.start + slot)
        return coords

    def same(self, other):
        if (self.owner, self.component, self.count) != (other.owner, other.component, other.count):
            return False
        if (self.devices, self.children, self.indices) == (other.devices, other.children, other.indices):
            return True
        return bool(self.indices or other.indices) and all(
            self.location(i) == other.location(i) for i in range(self.count))

    def plane_runs(self, width):
        """Half-open plane intervals with the same endpoint multiplicity."""
        if self.indices:
            counts = Counter(self.local(i) // width for i in range(self.count))
            return [(p, p + 1, n) for p, n in sorted(counts.items())]
        first, last = self.devices.start // width, (self.devices.stop - 1) // width
        replicas = self.count // _width(self.devices)
        if first == last:
            return [(first, first + 1, self.count)]
        runs = []
        for lo, hi, n in ((first, first + 1, width - self.devices.start % width),
                          (first + 1, last, width),
                          (last, last + 1, (self.devices.stop - 1) % width + 1)):
            if lo < hi:
                if runs and runs[-1][2] == n * replicas:
                    runs[-1] = (runs[-1][0], hi, n * replicas)
                else:
                    runs.append((lo, hi, n * replicas))
        return runs


def _width(r):
    # range supports the whole uint64 space, while len(range) uses Py_ssize_t.
    return r.stop - r.start


def _selection(suffix: str, size: int, allow_slice: bool) -> range:
    if suffix in ("", "[*]"):
        return range(size)
    match = re.fullmatch(r"\[([0-9]+)(?::([0-9]+))?\]", suffix)
    require(match is not None, f"invalid index selector {suffix!r}")
    start = int(match[1])
    require(match[2] is None or allow_slice, "child selector requires a single index or *")
    end = start + 1 if match[2] is None else int(match[2])
    require(0 <= start < end <= size, f"index or slice outside selection: {suffix}")
    return range(start, end)


@dataclass(frozen=True, slots=True)
class Connection:
    src: Endpoint
    tar: Endpoint
    kind: str
    planes: int
    ports: int
    bandwidth: float
    latency: float
    duplex: str
    utilization: float | None
    pattern: str
    pairs: tuple
    group_size: tuple | None
    links: int


@dataclass(frozen=True, slots=True)
class Unit:
    name: str
    devices: MappingProxyType
    child: tuple[str, int] | None


@dataclass(frozen=True, slots=True)
class Population:
    name: str
    instances: int
    xpus_per_unit: int
    latency: float
    connections: tuple[Connection, ...]


def _bindings(root):
    bindings = _object(root.get("$bindings", {}), "$bindings",
                       "schema_version component_kinds provenance resource_pools")
    require(uint(bindings.get("schema_version", 1)) == 1, "unsupported bindings schema")
    kinds = _object(bindings.get("component_kinds", {}), "component_kinds")
    for component, kind in kinds.items():
        _id(component)
        require(kind in ("NPU", "FORWARDER"), "invalid component kind")
    if "provenance" in bindings:
        p = _object(bindings["provenance"], "provenance", "kind source calibrated", "kind source calibrated")
        require(p["kind"] in ("illustrative", "vendor_documented", "measured", "assumed")
                and type(p["calibrated"]) is bool, "invalid provenance")
        _string(p["source"])
    return kinds, _array(bindings.get("resource_pools", []))


class Topology:
    """Construct from a native configuration dict or load a JSONC file."""

    def __init__(self, config: dict):
        self._initialize(deepcopy(config), None)

    @classmethod
    def load(cls, file: str | Path) -> Topology:
        raw = Path(file).read_bytes()
        topo = cls.__new__(cls)
        topo._initialize(_parse(raw), raw)
        return topo

    @property
    def config(self) -> dict:
        """Return an editable copy for constructing a modified topology."""
        return deepcopy(self._config)

    def save(self, file: str | Path) -> None:
        path = Path(file)
        data = self._source
        if data is None:
            data = (json.dumps(self._config, indent=2, ensure_ascii=False) + "\n").encode()
        temp = NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with temp:
                temp.write(data)
            os.replace(temp.name, path)
        except BaseException:
            Path(temp.name).unlink(missing_ok=True)
            raise

    def _initialize(self, root, source):
        self._config = _object(root, "topology")
        self._source = source
        if "$description" in root:
            _string(root["$description"])
        if "$host_transfers" in root:
            keys = [direct + suffix for direct in ("h2d", "d2h") for suffix in
                    ("_bandwidth_gb_per_second", "_utilization", "_startup_latency_us")]
            host = _object(root["$host_transfers"], "$host_transfers", " ".join(keys),
                           "h2d_bandwidth_gb_per_second d2h_bandwidth_gb_per_second")
            for key, value in host.items():
                _number(value, positive="bandwidth" in key, ratio="utilization" in key)
        comm = _object(root.get("$communication", {}), "$communication",
                       "bandwidth_utilization communication_overheads_us sum_elements_per_us")
        self.utilization = _number(comm.get("bandwidth_utilization", 1), ratio=True)
        self.overheads = {}
        for op, value in _object(comm.get("communication_overheads_us", {}), "overheads").items():
            require(op in _PRIMITIVES, f"unknown primitive {op}")
            self.overheads[op] = _number(value)
        for dtype, value in _object(comm.get("sum_elements_per_us", {}), "SUM rates").items():
            require(dtype in ("float32", "float16", "bfloat16", "int32"), "invalid SUM dtype")
            _number(value, positive=True)
        self.overheads = MappingProxyType(self.overheads)
        kinds, self._pools = _bindings(root)
        self._kinds = kinds
        self.has_resource_pools = bool(self._pools)
        self.units = {}
        for name, raw in root.items():
            if name in ("$description", "$host_transfers", "$communication", "$bindings"):
                continue
            require(not _id(name).startswith("$"), f"unknown topology field {name}")
            _object(raw, name, "components connections p2p_latency_us", "components connections")
            devices, child = {}, None
            for key, count in _object(raw["components"], name + ".components").items():
                n = uint(count, 1)
                if key.startswith("{") and key.endswith("}"):
                    require(child is None, "expected one child unit type")
                    child = (_id(key[1:-1]), n)
                else:
                    devices[_id(key)] = n
            self.units[name] = Unit(name, MappingProxyType(devices), child)
        self.units = MappingProxyType(self.units)
        children = {unit.child[0] for unit in self.units.values() if unit.child}
        roots = self.units.keys() - children
        require(children <= self.units.keys() and len(roots) == 1, "invalid root or child unit")
        levels = {}
        name, instances = roots.pop(), 1
        while True:
            require(name not in levels, "cyclic hierarchy")
            levels[name] = instances
            child = self.units[name].child
            if not child:
                break
            name, count = child
            instances = uint(instances * count)
        require(len(levels) == len(self.units), "unreachable or cyclic hierarchy")
        planes = {}
        hierarchy = []
        xpus = 0
        for name, instances in reversed(levels.items()):
            unit, raw = self.units[name], root[name]
            xpus = uint(xpus * unit.child[1]) if unit.child else 0
            for dev, n in unit.devices.items():
                if self._kind(dev) == "NPU":
                    require(unit.child is None, "NPUs must be declared in leaf units")
                    xpus = uint(xpus + n)
            require(xpus > 0, "leaf unit must contain NPUs")
            latency = _number(raw["p2p_latency_us"]) if "p2p_latency_us" in raw else None
            links = []
            for value in _array(raw["connections"]):
                link = self._connection(name, value, planes)
                require(latency is None or latency == link.latency, "inconsistent unit latency")
                latency = link.latency
                for old in links:
                    if (link.links and (link.kind, link.pattern, link.pairs, link.group_size)
                            == (old.kind, old.pattern, old.pairs, old.group_size)
                            and link.src.same(old.src) and link.tar.same(old.tar)):
                        raise ValueError("repeated wiring declaration; use port_num for parallel links")
                links.append(link)
            require(latency is not None, "empty connections requires p2p_latency_us")
            hierarchy.append(Population(name, instances, xpus, latency, tuple(links)))
        self.hierarchy = tuple(hierarchy)
        self.xpu_count = xpus
        self._check_pools()

    def _kind(self, component):
        if component in self._kinds:
            return self._kinds[component]
        if component == "NPU":
            return "NPU"
        require(component in _SWITCHES, f"unknown component {component}")
        return "FORWARDER"

    def resolve(self, scope: str, selector: Selector | str | dict) -> Endpoint:
        if not isinstance(selector, Selector):
            selector = Selector.parse(selector)
        require(scope in self.units, f"unknown scope {scope}")
        unit = self.units[scope]
        path = selector.path
        children = []

        def descend(child, suffix):
            nonlocal unit
            require(unit.child is not None and unit.child[0] == child, f"unknown child {child}")
            children.append(_selection(suffix, unit.child[1], False))
            unit = self.units[child]

        if path.startswith("{"):
            child, sep, path = path[1:].partition("}")
            require(bool(sep and path), "invalid child reference")
            descend(child, "")
            _id(path)
            owners = []
            search = unit
            while True:
                if path in search.devices:
                    owners.append(search.name)
                if not search.child:
                    break
                search = self.units[search.child[0]]
            require(len(owners) == 1, f"ambiguous or unknown descendant {path}")
            while unit.name != owners[0]:
                descend(unit.child[0], "")
        else:
            *segments, path = path.split(".")
            for segment in segments:
                child, bracket, suffix = segment.partition("[")
                require(bool(bracket), "qualify child with [*] or [index]")
                descend(child, bracket + suffix)
        component, bracket, suffix = path.partition("[")
        require(component in unit.devices, f"unknown device {component}")
        devices = _selection(bracket + suffix, unit.devices[component], True)
        count = uint(_width(devices) * math.prod(map(_width, children)))
        indices = selector.indices
        if indices:
            require(len(set(indices)) == len(indices) and all(0 <= i < count for i in indices),
                    "duplicate or out-of-range endpoint index")
        return Endpoint(unit.name, component, self._kind(component), tuple(children), devices,
                        indices, len(indices) if indices else count)

    def _connection(self, scope, rule, plane_counts):
        _object(rule, "connection", "src tar type plane_num port_num port_bandwith_gbytesps latency_us "
                "duplex utilization pattern group_size pairs", "src tar type port_num port_bandwith_gbytesps latency_us")
        src, tar = (self.resolve(scope, rule[key]) for key in ("src", "tar"))
        kind = rule["type"]
        require(kind in ("CLOS", "FULLMESH", "GROUPED"), "unknown connection type")
        require(kind != "CLOS" or "plane_num" in rule, "CLOS requires plane_num")
        planes, ports = uint(rule.get("plane_num", 1), 1), uint(rule["port_num"], 1)
        bandwidth = _number(rule["port_bandwith_gbytesps"], positive=True)
        latency = _number(rule["latency_us"])
        duplex = rule.get("duplex", "full")
        require(duplex in ("full", "half"), "invalid duplex")
        util = _number(rule["utilization"], ratio=True) if "utilization" in rule else None
        pattern = "all"
        if "pattern" in rule:
            choices = {"CLOS": {"one_to_one": "one_to_one", "pairs": "pairs", "full_bipartite": "all"},
                       "FULLMESH": {"full_mesh": "all"}, "GROUPED": {}}
            specified = _string(rule["pattern"])
            require(specified in choices[kind], "unsupported connection pattern")
            pattern = choices[kind][specified]
        pairs = []
        for pair in _array(rule.get("pairs", [])):
            require(isinstance(pair, list) and len(pair) == 2, "expected a pair of indices")
            pairs.append(tuple(map(uint, pair)))
        pairs = tuple(pairs)
        require((pattern == "pairs") == bool(pairs), "explicit pairs require a nonempty list")
        require((kind == "GROUPED") == ("group_size" in rule), "GROUPED requires group_size")
        group_size = None
        same = src.same(tar)
        if kind == "CLOS":
            require(not same and tar.kind == "FORWARDER", "CLOS requires an upstream forwarder")
            count = self._clos_pairs(src, tar, planes, pattern, pairs, plane_counts)
        else:
            require(planes == 1, "plane selection requires CLOS")
            if same:
                require(kind == "FULLMESH" and src.kind == "NPU", "same-set FULLMESH requires NPUs")
                count = src.count * (src.count - 1) // 2
            else:
                require(src.kind == tar.kind == "FORWARDER", "distinct forwarder sets required")
                count = src.count * tar.count
            if kind == "GROUPED":
                sizes = _object(rule["group_size"], "group_size", "src tar", "src tar")
                ns, nt = group_size = uint(sizes["src"], 1), uint(sizes["tar"], 1)
                require(src.count % ns == tar.count % nt == 0 and src.count // ns == tar.count // nt,
                        "GROUPED requires equally many complete groups")
                count = src.count * nt
        return Connection(src, tar, kind, planes, ports, bandwidth, latency, duplex, util,
                          pattern, pairs, group_size, uint(count * ports))

    def _clos_pairs(self, src, tar, planes, pattern, pairs, plane_counts):
        def width(end):
            key = (end.owner, end.component)
            count = self.units[end.owner].devices[end.component]
            require(count % planes == 0, "forwarder count must be divisible by plane_num")
            require(plane_counts.setdefault(key, planes) == planes, "conflicting plane_num")
            return count // planes

        tw = width(tar)
        sw = width(src) if src.kind == "FORWARDER" else 0
        if pattern == "pairs":
            require(len(set(pairs)) == len(pairs), "duplicate explicit pair")
            for i, j in pairs:
                require(i < src.count and j < tar.count, "pair index outside selection")
                require(not sw or src.local(i) // sw == tar.local(j) // tw, "explicit pair crosses planes")
            return len(pairs)
        if pattern == "one_to_one":
            require(src.count == tar.count, "one_to_one requires equal sizes")
            if sw and planes > 1:
                if src.indices or tar.indices:
                    require(all(src.local(i) // sw == tar.local(i) // tw for i in range(src.count)),
                            "one_to_one crosses planes")
                else:
                    a, b = src.plane_runs(sw), tar.plane_runs(tw)
                    constant = len(a) == 1 and a[0][1] == a[0][0] + 1
                    require(a == b and (constant or _width(src.devices) == _width(tar.devices)),
                            "one_to_one crosses planes")
            return src.count
        if not sw or planes == 1:
            return src.count * tar.count
        a, b = src.plane_runs(sw), tar.plane_runs(tw)
        count = i = j = 0
        while i < len(a) and j < len(b):
            al, ah, n = a[i]
            bl, bh, m = b[j]
            count += max(0, min(ah, bh) - max(al, bl)) * n * m
            i += ah <= bh
            j += bh <= ah
        return count

    def _check_pools(self):
        seen = set()
        for pool in self._pools:
            keys = "id scope_unit capacity_gbytesps utilization incidences"
            _object(pool, "resource_pool", keys, keys)
            scope, name = _string(pool["scope_unit"]), _string(pool["id"])
            require(scope in self.units and (scope, name) not in seen, "invalid or duplicate resource pool")
            seen.add((scope, name))
            _number(pool["capacity_gbytesps"], positive=True)
            _number(pool["utilization"], ratio=True)
            incidences = _array(pool["incidences"])
            require(bool(incidences), "empty pool incidences")
            endpoint_pool = None
            for inc in incidences:
                _object(inc, "incidence", needed="kind amount_per_payload_byte")
                _number(inc["amount_per_payload_byte"], positive=True)
                kind = inc["kind"]
                port = kind in ("port_tx", "port_rx")
                require(endpoint_pool in (None, port), "mixed endpoint and network incidences")
                endpoint_pool = port
                if kind == "edge":
                    keys = "kind amount_per_payload_byte connection direction"
                    _object(inc, kind, keys, keys)
                    m = re.fullmatch(r"(.+)\.connections\[([0-9]+)\]", _string(inc["connection"]))
                    require(m and m[1] in self.units and int(m[2]) < len(self._config[m[1]]["connections"]),
                            "unknown connection in edge incidence")
                    require(inc["direction"] in ("src_to_tar", "tar_to_src"), "invalid edge direction")
                else:
                    require(port or kind == "forwarder_transit", "unknown incidence kind")
                    keys = "kind amount_per_payload_byte component" + (" ports" if port else "")
                    _object(inc, kind, keys, keys)
                    device = self.resolve(scope, inc["component"])
                    require(device.kind == ("NPU" if port else "FORWARDER"), "invalid incidence device")
                    if port:
                        names = list(map(_string, _array(inc["ports"])))
                        require(names and len(set(names)) == len(names), "invalid port names")
