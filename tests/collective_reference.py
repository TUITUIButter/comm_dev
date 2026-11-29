"""Independent per-message Fraction oracle for the two-tier Clos and full-world quotient checks."""
import json
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

EXE, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
FOUR = ROOT / "tests/collective-4.jsonc"
ATLAS = ROOT / "topo-atlas950-1024.jsonc"
CLUSTER = ROOT / "topo-atlas950-131072.jsonc"
OPS = ("reduce_scatter", "allreduce", "all_to_all", "moe_all_to_allv")


def call(topo, op, size, *args, error=False):
    r = subprocess.run([EXE, topo, op, "--bytes", str(size), *map(str, args)],
                       text=True, capture_output=True)
    if error:
        assert r.returncode != 0 and r.stderr
        return
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def compare(actual, expected):
    if isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            compare(a, e)
    elif isinstance(expected, dict):
        for key, value in expected.items():
            compare(actual[key], value)
    else:
        assert math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-11), (actual, expected)


def reference(groups, op, S, blade=2, premul=False):
    """Literal bytes on both directional access ports, optional uplinks, one HBM and ALU per card."""
    jobs, capacity, results, barriers = [], {}, [], []
    n = len(groups[0])
    q = F(S, n)

    def job(qty, resources, latency=0, after=()):
        uses = defaultdict(int)
        for port, cap, factor in resources:
            capacity[port] = F(cap)
            uses[port] += factor
        jobs.append((qty, dict(uses), latency, set(after) - {None}))
        return len(jobs)-1

    def tx(a, b, after=()):
        ports = [(('tx', a), 32, 1), (('rx', b), 32, 1),
                 (('mem', a), 256, 1), (('mem', b), 256, 1)]
        cross = a//blade != b//blade
        if cross:
            ports += [(('up', a//blade), 16, 1), (('down', b//blade), 16, 1)]
        return job(q, ports, 2 if cross else 1, after)

    for ranks in groups:
        ends = {r: [] for r in ranks}
        pre = {r: job(S, [(('mem', r), 256, 2), (('mul', r), 24, 1)]) if premul else None for r in ranks}
        trees, roots = [], []
        for k, owner in enumerate(ranks):
            # Build subtrees from each machine's ordered ranks, then attach the remote centers.
            adj = defaultdict(list)
            for node in {r//blade for r in ranks}:
                members = [r for r in ranks if r//blade == node]
                center = members[k % len(members)]
                edges = [(center, r) for r in members if r != center]
                if owner not in members:
                    edges.append((center, owner))
                for a, b in edges:
                    adj[a].append(b)
                    adj[b].append(a)
            trees.append(adj)
            if op in ("all_to_all", "moe_all_to_allv"):
                def deliver(v, path):
                    last = None
                    for a, b in zip(path, path[1:]):
                        last = tx(a, b, [last])
                    if last is None:
                        last = job(q, [(('mem', v), 256, 2)])
                    ends[owner].append(last)
                    for child in adj[v]:
                        if child not in path:
                            deliver(child, [child, *path])
                deliver(owner, [owner])
            else:
                def reduce(v, parent):
                    acc = pre[v]
                    for child in sorted((x for x in adj[v] if x != parent), key=ranks.index):
                        partial = reduce(child, v)
                        receipt = tx(child, v, [partial, pre[v]])
                        acc = job(q, [(('mem', v), 256, 3), (('sum', v), 48, 1)], after=[acc, receipt])
                    return acc
                root = reduce(owner, None)
                roots.append(root)
                ends[owner].append(root)
        if op == "allreduce":
            barrier = job(0, [], after=roots)
            barriers.append(barrier)
            for owner, graph in zip(ranks, trees):
                def broadcast(v, parent, after):
                    for child in graph[v]:
                        if child != parent:
                            receipt = tx(v, child, [after])
                            ends[child].append(receipt)
                            broadcast(child, v, receipt)
                broadcast(owner, None, barrier)
        results.append(ends)

    pending = set(range(len(jobs)))
    remaining, arrivals, done = {}, {}, {}
    t = F(2)
    while pending or remaining or arrivals:
        for j in list(arrivals):
            if arrivals[j] == t:
                done[j] = arrivals.pop(j)
        while True:
            new = [j for j in pending if jobs[j][3] <= done.keys()]
            if not new:
                break
            for j in new:
                pending.remove(j)
                if jobs[j][0]:
                    remaining[j] = F(jobs[j][0])
                else:
                    done[j] = t
        rates = dict.fromkeys(remaining, F(0))
        free = set(remaining)
        while free:
            slopes, used = defaultdict(int), defaultdict(F)
            for j, x in rates.items():
                for p, a in jobs[j][1].items():
                    used[p] += a*x
                    if j in free:
                        slopes[p] += a
            room = {p: (capacity[p]-used[p])/v for p, v in slopes.items()}
            step = min(room.values())
            tight = {p for p in room if room[p] == step}
            for j in free:
                rates[j] += step
            free = {j for j in free if tight.isdisjoint(jobs[j][1])}
        times = [t+left/rates[j] for j, left in remaining.items()] + list(arrivals.values())
        if not times:
            assert not pending
            break
        nxt = min(times)
        for j in list(remaining):
            remaining[j] -= (nxt-t)*rates[j]
            if not remaining[j]:
                del remaining[j]
                arrivals[j] = nxt + jobs[j][2]
        t = nxt
    outputs = [[max(done[j] for j in ends[r]) for r in ranks] for ranks, ends in zip(groups, results)]
    return outputs, [done[j] for j in barriers]


def seed_text(ranks):
    return ",".join(map(str, ranks))


def partition_text(groups):
    return "|".join(map(seed_text, groups))


def tiled(topo, world, seed, op, size, *opts):
    mask = 0
    for r in seed:
        mask |= r ^ seed[0]
    groups = [[(r & mask) | base for r in seed] for base in range(world) if base & mask == 0]
    group_id = next(i for i, g in enumerate(groups) if g == seed)
    fast = call(topo, op, size, "--world", world, "--ranks", seed_text(seed), *opts)
    full = call(topo, op, size, "--world", world, "--groups", partition_text(groups), "--observed-group", group_id, *opts)
    for key in ("group_work", "world_work", "card_tx_bytes", "card_rx_bytes", "output_ready_us", "round_elapsed_us", "group_elapsed_us"):
        compare(fast[key], full[key])
    if op == "allreduce":
        compare(fast["group_barrier_us"], full["group_barrier_us"])
    return fast


def main():
    # Irregular group order, independent barriers, shared cuts, fractional expected MoE bytes.
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        topology = json.loads(FOUR.read_text())
        topology["network"]["components"]["{node}"] = 4
        topo = Path(tmp) / "eight.json"
        topo.write_text(json.dumps(topology))
        groups = [[0,6,1,7], [2,4,5,3]]
        for op in OPS:
            size = 11 if op == "moe_all_to_allv" else 384
            opts = ["--hbm-gbps", "0.256"]
            if op == "reduce_scatter":
                opts += ["--premul-elements-per-us", 6]
            times, barriers = reference(groups, op, size, premul=op == "reduce_scatter")
            for i in range(2):
                d = call(topo, op, size, "--groups", partition_text(groups), "--observed-group", i, *opts)
                compare(d, dict(round_elapsed_us=max(map(max,times)), output_ready_us=times[i]))
                if barriers:
                    compare(d["group_barrier_us"], barriers[i])
        # Both groups use the same uplinks. The faster group's broadcast can
        # already occupy them while the slower group is finishing its reduction.
        shared = [[0,1,2,4], [3,5,6,7]]
        times, barriers = reference(shared,"allreduce",384)
        compare(barriers,[44,46])
        for idx in (0,1):
            d = call(topo,"allreduce",384,"--groups",partition_text(shared),"--observed-group",idx,"--hbm-gbps",0.256)
            compare(d["group_barrier_us"],barriers[idx])
            compare(d["output_ready_us"],times[idx])
        # A genuinely irregular group size/placement yields fractional byte totals on individual tiers.
        groups = [[0,2,1], [3,5,4]]
        times, _ = reference(groups, "moe_all_to_allv", 7)
        d = call(topo,"moe_all_to_allv",7,"--world",6,"--groups",partition_text(groups),"--hbm-gbps",0.256)
        compare(d["output_ready_us"],times[0])
        compare(d["group_work"]["network_bytes"][0], F(7,3)*d["group_work"]["messages"][0])

    for op in OPS:
        for seed in ([0,1,8,9], [2,3,10,11], [8,0,9,1], [0,2,4,6], [0,8,16,24]):
            for opts in ([], ["--hbm-gbps", 700]):
                tiled(ATLAS,32,list(seed),op,1024,*opts)
        tiled(ATLAS,24,[1,3],op,96)
        tiled(ATLAS,128,[0,1,8,9,64,65,72,73],op,4096)
        # Actual W=2048 expansion exercises the cluster plane and Leaf shares.
        tiled(CLUSTER,2048,[0,1024],op,8192)
        isolated = call(ATLAS,op,1048576,"--isolated","--ranks","0,8")
        joint = tiled(ATLAS,16,[0,8],op,1048576)
        assert joint["round_elapsed_us"] > isolated["round_elapsed_us"]
        factor = 2 if op == "allreduce" else 1
        compare(joint["round_elapsed_us"], factor*(1+524288/224000))
        compare(isolated["round_elapsed_us"], factor*(1+524288/448000))
        # This seed tiles twelve cards but its smallest enclosing aligned four-card unit cannot tile.
        translated = call(ATLAS,op,128,"--world",12,"--ranks","0,3")
        explicit = call(ATLAS,op,128,"--world",12,"--groups","0,3|1,4|2,5|6,9|7,10|8,11")
        compare(translated["round_elapsed_us"],explicit["round_elapsed_us"])
        compare(call(FOUR,op,0)["round_elapsed_us"],2)
        single = call(FOUR,op,384,"--size",1,"--hbm-gbps",0.256)
        compare(single["round_elapsed_us"],5)
        compare(call(FOUR,op,384,"--size",1,"--same-buffer")["round_elapsed_us"],2)
    # Exercise folded inner subtrees with finite SUM and memory, across three
    # levels, including groups whose innermost active tier is above the blade.
    for op in ("reduce_scatter", "allreduce"):
        for mask in (7|8|64, 8|16|64|128, 1|8|64|1024):
            seed = [r for r in range(mask+1) if not r & ~mask]
            world = 1 << mask.bit_length()
            options = ["--hbm-gbps", 190, "--sum-elements-per-us", 19100, "--rank", seed[-1]]
            if op == "reduce_scatter":
                options += ["--premul-elements-per-us", 74000]
            d = tiled(CLUSTER,world,seed,op,16384,*options)
            assert d["compression"] == "ordered_subtrees"
            assert d["planned_actions"] < len(seed)*(len(seed)-1)*2
    # In-flight world rates integrate to the physical payload; the four-card
    # example has 4, then 8, then 4 concurrent inter-node flows.
    d = call(FOUR,"all_to_all",384,"--hbm-gbps",0.256,"--timeline")
    for t, concurrent, per_flow in ((4,4,8),(12,8,4),(18,4,8)):
        interval = next(i for i in d["timeline"] if i["begin_us"] <= t < i["end_us"])
        assert interval["world_messages_in_service"][1] == concurrent
        compare(interval["world_network_GBps"][1]*1000/concurrent, per_flow)
        compare(interval["peak_utilization"]["pod_tx"],1)
    for h in range(4):
        compare(sum((i["end_us"]-i["begin_us"])*i["world_network_GBps"][h]*1000 for i in d["timeline"]),
                d["world_work"]["network_bytes"][h])
    d = call(ATLAS,"allreduce",4096,"--world",128,"--ranks","0,1,8,9,64,65,72,73",
             "--hbm-gbps",120,"--sum-elements-per-us",8192,"--timeline")
    for h in range(4):
        compare(sum((i["end_us"]-i["begin_us"])*i["world_network_GBps"][h]*1000 for i in d["timeline"]),
                d["world_work"]["network_bytes"][h])
    regular = call(FOUR,"all_to_all",384,"--hbm-gbps",0.256)
    moe = call(FOUR,"moe_all_to_allv",384,"--hbm-gbps",0.256)
    compare(moe["group_work"],regular["group_work"])
    call(FOUR,"allreduce",20,error=True)
    call(FOUR,"reduce_scatter",20,error=True)
    call(FOUR,"all_to_all",5,error=True)
    call(FOUR,"allreduce",64,"--ranks","0,0",error=True)
    call(FOUR,"all_to_all",64,"--groups","0,2|1,2",error=True)


if __name__ == "__main__":
    main()
