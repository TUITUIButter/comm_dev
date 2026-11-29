"""Rational, per-message checks of the 128-rank cluster benchmarks and sparse physical routing."""
from itertools import product
import math
from pathlib import Path
import re
import subprocess
import sys

from allgather_small_reference import simulate


def external_path(resources, hop, rank, direction, blade_load=1, leaf_load=1):
    # Each link carries a fixed fraction of each message. Scale its capacity
    # by the inverse fraction to use the reference solver's unit incidences.
    blade = rank // 8
    ports = []

    def use(key, capacity, weight=1):
        port = (direction, *key)
        resources[port] = capacity
        ports.extend([port] * weight)

    for plane in range(4 if hop == 3 else 8):
        use(("card-L1", rank, plane), 8*56000, 2 if hop == 3 else 1)
        if hop < 3:
            use(("blade fabric", hop, blade, plane), 1792000 // blade_load)
        else:
            for bridge in range(2):
                use(("L1-1825", blade, plane, bridge), 8*56000 // blade_load)
    if hop == 3:
        for bridge in range(2):
            leaf = blade // 64 + (256 if bridge == 0 else 0)
            use(("1825-Leaf", blade, bridge, leaf), 2*112000 // blade_load)
            # The 128 identically striped Spine links on this Leaf have equal loads.
            use(("Leaf-Spine", leaf, 0), 2*128*56000 // leaf_load)
    return ports


def regular_time(c, b, d, s, full, size):
    # Advance all 127 individual sends on a physical rank. Symmetry pairs each
    # completion with an incoming block that releases one new lower-level tree.
    messages, resources = [], {}
    fanout = (c-1, b-1, d-1, s-1)
    per_blade = 8 if full else c
    per_leaf = 512 if full else c*b*min(d, 8)

    def release(max_hop, parent):
        for hop in range(max_hop + 1):
            for peer in range(fanout[hop]):
                if hop:
                    path = external_path(resources, hop, 0, "tx", per_blade, per_leaf)
                else:
                    resources[("mesh", peer)] = 56000
                    path = [("mesh", peer)]
                index = len(messages)
                messages.append((0, peer, hop, parent, path))
                release(hop-1, index)

    release(3, None)
    assert len(messages) == 127
    return float(max(simulate(messages, resources, size).values()))


def sparse_time(ranks, size):
    # Fully expand group trees on physical ranks, including asymmetric landing
    # and both source and destination ports. No role or occupancy folding here.
    populations = [{r // width for r in ranks} for width in (1, 8, 64, 1024)]
    children = []
    for level, width in enumerate((8, 8, 16)):
        cells = {}
        for parent in populations[level+1]:
            below = [n for n in populations[level] if n // width == parent]
            subwidth = (1, 8, 64)[level]
            cells[parent] = sorted(below, key=lambda n: (-sum(r // subwidth == n for r in ranks), n))
        children.append(cells)
    messages, resources = [], {}

    def fanout(src, top, parent):
        ancestry = [src, src//8, src//64, src//1024]
        slot = [children[l][ancestry[l+1]].index(ancestry[l]) for l in range(3)]
        for hop in range(top+1):
            targets = children[hop][ancestry[hop+1]] if hop < 3 else populations[3]
            for target in targets:
                if target == ancestry[hop]:
                    continue
                dst = target
                for l in reversed(range(hop)):
                    options = children[l][dst]
                    dst = options[slot[l] % len(options)]
                if hop:
                    path = external_path(resources, hop, src, "tx") + external_path(resources, hop, dst, "rx")
                else:
                    path = [("mesh", src, dst)]
                    resources[path[0]] = 56000
                index = len(messages)
                messages.append((src, dst, hop, parent, path))
                fanout(dst, hop-1, index)

    for owner in ranks:
        start = len(messages)
        fanout(owner, 3, None)
        assert sorted(m[1] for m in messages[start:]) == sorted(set(ranks) - {owner})
    return float(max(simulate(messages, resources, size).values()))


def compare(exe, topo, ranks, full, size, expected):
    cmd = [exe, topo, str(size), "--ranks", ",".join(map(str, ranks))]
    if full:
        cmd.extend(["--world", "131072"])
    out = subprocess.check_output(cmd, text=True)
    actual = float(re.search(r"\belapsed_us=([\d.eE+-]+)", out)[1])
    assert math.isclose(actual, expected, rel_tol=1e-10), (cmd, actual, expected)


if __name__ == "__main__":
    exe, topo = map(Path, sys.argv[1:3])
    for shape in ((8,8,2,1), (4,4,4,2), (2,2,2,16), (1,1,1,128)):
        c,b,d,s = shape
        seed = [1024*k+64*j+8*i+n for k,j,i,n in product(range(s),range(d),range(b),range(c))]
        for full in (False, True):
            for size in (17, 1048576):
                compare(exe, topo, seed, full, size, regular_time(*shape, full, size))
    for seed in ([0,1,8,64,1024,131071], [7,8,65,512,1031,1038,1040,130119]):
        for size in (17,1048576):
            compare(exe, topo, seed, False, size, sparse_time(seed, size))
