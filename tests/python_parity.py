"""Compare native topology, plans, traffic, event traces and timing semantics across languages."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
from allgather_512 import regular_512
from allgather_131072 import random_128p, regular_128p
from comm_model import RankDomain, Topology, WorldAllGatherPlan, atlas_allgather, atlas_allgather_world
from comm_model.__main__ import _report
from allgather_cluster_reference import regular_time, sparse_time

TOKENS = re.compile(r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def compare_report(expected, actual, case):
    def lines(text):
        return [s for s in text.splitlines() if not s.startswith("topology_load_us=")]

    a, b = lines(expected), lines(actual)
    assert len(a) == len(b), (case, len(a), len(b))
    for left, right in zip(a, b):
        if left == right:
            continue
        x, y = TOKENS.split(left), TOKENS.split(right)
        assert x[::2] == y[::2], (case, left, right)
        for u, v in zip(x[1::2], y[1::2]):
            if u.isdecimal() and v.isdecimal():
                assert int(u) == int(v), (case, left, right)
            else:
                assert math.isclose(float(u), float(v), rel_tol=2e-10, abs_tol=1e-10), (case, left, right)


class Fixture:
    def __init__(self, cpp, path):
        self.cpp = cpp
        self.path = path
        self.topology = Topology.load(path)

    def compare(self, seed, size, world=None, view=None, *, explicit=False, timeline=True, cli=False):
        domain = [RankDomain.parse(g) for g in seed.split("|")] if explicit else RankDomain.parse(seed)
        if view is None:
            view = (domain[0] if explicit else domain).first
        options = [str(self.path), str(size), "--groups" if explicit else "--ranks", seed, "--rank", str(view)]
        if timeline:
            options.append("--timeline")
        if world is None:
            result = atlas_allgather(self.topology, domain, size, view, timeline)
        else:
            options += ["--world", str(world)]
            result = atlas_allgather_world(self.topology, world, domain, size, view, timeline)
        expected = subprocess.check_output([self.cpp, *options], text=True)
        with redirect_stdout(StringIO()) as out:
            _report(result, timeline, world is not None)
        compare_report(expected, out.getvalue(), options)
        if cli:
            actual = subprocess.check_output([sys.executable, "-B", "-m", "comm_model", "allgather", *options],
                                             cwd=ROOT, text=True)
            compare_report(expected, actual, options)
        return result


def rejects(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError("expected invalid input to be rejected")


def topology_cases(cpp, temp):
    def inspect(path):
        normal = subprocess.check_output([cpp, path])
        py = subprocess.check_output([sys.executable, "-B", "-m", "comm_model", "topo", path], cwd=ROOT)
        assert normal == py
        t = Topology.load(path)
        t.save(temp / "roundtrip.jsonc")
        assert path.read_bytes() == (temp / "roundtrip.jsonc").read_bytes()
        return t

    for path in ROOT.glob("topo*.jsonc"):
        inspect(path)
    sliced = temp / "custom.jsonc"
    sliced.write_text(r'''{
      "$description": "http://example.test/*literal*/,] escaped \" //",
      "$bindings": {"component_kinds": {"GPU":"NPU"}},
      "rack": {"components": {"{tray}":2,"SWITCH_L2":8},"connections":[
        {"src":"tray[*].SWITCH_L1[1:3]","tar":"SWITCH_L2[3:6]","type":"CLOS",
         "plane_num":2,"port_num":1,"port_bandwith_gbytesps":2.5,"latency_us":1,}]},
      "tray": {"components":{"GPU":2,"SWITCH_L1":4},"connections":[
        {"src":"GPU","tar":{"component":"GPU","indices":[0,1]},"type":"FULLMESH",
         "port_num":1,"port_bandwith_gbytesps":8,"latency_us":0.1},
        /* native comment */ {"src":"GPU","tar":"SWITCH_L1","type":"CLOS","plane_num":2,
         "port_num":1,"port_bandwith_gbytesps":9,"latency_us":0.1}]}}''')
    topo = inspect(sliced)
    assert topo.hierarchy[-1].connections[0].links == 6
    assert topo.resolve("rack", {"component": "tray[1].GPU", "indices": [1]}).count == 1
    cfg = topo.config
    rule = cfg["rack"]["connections"][0]
    rule.update(src="tray[0].SWITCH_L1", tar={"component": "SWITCH_L2", "indices":[1,2,5,7]},
                pattern="one_to_one")
    assert Topology(cfg).hierarchy[-1].connections[0].links == 4
    rule.update(pattern="pairs", pairs=[[0,1],[3,2]])
    Topology(cfg).save(sliced)
    assert inspect(sliced).hierarchy[-1].connections[0].links == 2
    rule["pairs"] = [[1,3]]
    rejects(lambda: Topology(cfg))
    for data in ('[]', '{"u":0,"u":1}', '{"foo":6}{}', '{"foo": [,]}'):
        sliced.write_text(data)
        rejects(lambda: Topology.load(sliced))
    base = Topology.load(ROOT / "topo-atlas950-1024.jsonc").config
    base["$bindings"] = {
        "schema_version": 1,
        "provenance": {"kind": "assumed", "source": "fixture", "calibrated": False},
        "resource_pools": [{"id": "shared", "scope_unit": "network", "capacity_gbytesps": 112,
                            "utilization": 0.9, "incidences": [
                                {"kind": "edge", "connection": "network.connections[0]", "direction": "src_to_tar",
                                 "amount_per_payload_byte": 1},
                                {"kind": "forwarder_transit", "component": "{pod}SWITCH_L1",
                                 "amount_per_payload_byte": 0.5}]}],
    }
    Topology(base).save(sliced)
    shared = inspect(sliced)
    rejects(lambda: atlas_allgather(shared, RankDomain.prefix(8), 1, 0))
    del base["$bindings"]
    base["network"]["components"]["{pod}"] = 1 << 32
    assert Topology(base).xpu_count == 64 * (1 << 32)
    base["network"]["components"]["{pod}"] = (1 << 64) - 1
    rejects(lambda: Topology(base))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpp", type=Path)
    parser.add_argument("topo", type=Path)
    args = parser.parse_args()
    binary = args.cpp.resolve()
    sp = Fixture(binary, ROOT / "topo-atlas950-1024.jsonc")
    cluster = Fixture(binary, ROOT / "topo-atlas950-131072.jsonc")
    for _, ranks in regular_512():
        for world in (None, 512):
            sp.compare(ranks, 1048576, world, None if world is None else 511)
    for _, ranks in regular_128p():
        for world in (None, 131072):
            cluster.compare(ranks, 1048576, world, None if world is None else 98205)
    for n in (3, 9, 57, 65, 127, 401, 1023, 1024):
        sp.compare(f"0-{n-1}", 17, view=n-1)
    for seed in ("0-1,8,64", "0,2,7,9,14,24,65,68,71,81,131,145"):
        for r in RankDomain.parse(seed):
            sp.compare(seed, 56000, view=r)
    for view in (0, 4, 12):
        sp.compare("0-3|4-5,8-9|6-7,10-11|12-15", 56000, 16, view, explicit=True, cli=view==4)
    rng = random.Random(3346)
    for group_size in (3, 4, 8):
        world = 9*group_size
        order = rng.sample(range(world), world)
        groups = "|".join(",".join(map(str, order[i:i+group_size])) for i in range(0, world, group_size))
        for view in (0, world-1):
            cluster.compare(groups, 1048576, world, view, explicit=True)
    sp.compare("3-5", 17, 24, 22)
    sp.compare("4-7", 56000, 12, 11)
    sp.compare("68", 1, 71, 22)
    cluster.compare("0,8,64,1024", 448000, cli=True)
    cluster.compare("0-130048:1024", 0, 131072, 131071)
    cluster.compare("0-131071", 1, 131072, 131071)
    cluster.compare("131071", (1 << 64)-1, view=131071)
    # A one-microsecond propagation gap occurs near t=8e14 us in this layout.
    # The maximum byte count must preserve both intervals around that arrival.
    cluster.compare("7411,14559,20617,21151,22258,30958,31077,34106,79414,79881,93647,123649",
                    (1 << 64)-1, view=123649)
    cluster.compare(random_128p(), 1048576, view=76399, cli=True)
    for size in (17, 1048576):
        seed = [7,8,65,512,1031,1038,1040,130119]
        result = cluster.compare(",".join(map(str, seed)), size, view=130119)
        assert math.isclose(result.elapsed_us, sparse_time(seed, size), rel_tol=1e-12)
        for full in (False, True):
            seed = "0-130048:1024"
            r = cluster.compare(seed, size, 131072 if full else None)
            assert math.isclose(r.elapsed_us, regular_time(1,1,1,128,full,size), rel_tol=1e-12)
    assert cluster.compare("0-127", 448000, 131072).elapsed_us == 139.0
    groups = [[r,1024+r] for r in range(8)]
    groups.extend([r,r+1] for r in range(8,2048,2) if r < 1024 or r >= 1032)
    explicit = "|".join(",".join(map(str,g)) for g in groups)
    for view in (0,8):
        cluster.compare(explicit, 1048576, 2048, view, explicit=True)
    plan = WorldAllGatherPlan(cluster.topology, 131072, RankDomain([0,8,1024,1032]), 0, timeline=True)
    original = plan.solve(448000)
    assert original.elapsed_us == 20 and not any(plan.solve(0).initial_peers)
    original.initial_peers[1].clear()
    assert plan.solve(448000).initial_peers[1] == [8]
    for sel in ("1,", "5-3", "0-7:0", "0-12:2,8", "131072"):
        rejects(lambda: RankDomain.parse(sel))
    for seed, world in (("0-2,4",16),("1,2",4),("0-7",18),("1024",512)):
        rejects(lambda: atlas_allgather_world(sp.topology, world, RankDomain.parse(seed), 1, 0))
    with tempfile.TemporaryDirectory(dir=binary.parent) as directory:
        temp = Path(directory)
        topology_cases(args.topo.resolve(), temp)
        cfg = cluster.topology.config
        cfg["$communication"].update(bandwidth_utilization=0.65, communication_overheads_us={"allgather":2.5})
        cfg["node"]["connections"][1]["utilization"] = 0.25
        cfg["cluster"]["connections"][2]["port_bandwith_gbytesps"] = 0.125
        for conn in cfg["cluster"]["connections"]:
            conn["latency_us"] = 7
        path = temp / "modified.jsonc"
        Topology(cfg).save(path)
        custom = Fixture(binary, path)
        for n in (0, 17, 448000, (1<<64)-1):
            custom.compare("0,64,1024,1088", n)
        cfg["cluster"]["connections"][0]["duplex"] = "half"
        rejects(lambda: atlas_allgather(Topology(cfg), RankDomain.prefix(8), 1, 0))
    print("Python and C++ agree on native topology, group layout, event traces, traffic and AG times.")


if __name__ == "__main__":
    main()
