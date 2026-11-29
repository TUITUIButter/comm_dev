"""Test oracle: advance explicit group trees on shared physical ports using rational rates."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import re
import subprocess
import sys


def append_group(ranks, messages, resources):
    blades = {r // 8: sorted(n for n in ranks if n // 8 == r // 8) for r in ranks}
    pods = {b // 8: sorted((i for i in blades if i // 8 == b // 8),
                           key=lambda i: (-len(blades[i]), i)) for b in blades}

    def emit(src, dst, hop, parent):
        def wire(name, capacity):
            resources[name] = capacity  # bytes/us, one direction
            return name
        if hop == 0:
            path = [wire(("direct", src, dst), 56000)]
        else:
            path = [wire(("access-tx", src), 448000), wire(("access-rx", dst), 448000),
                    wire(("up", hop, src // 8), 1792000), wire(("down", hop, dst // 8), 1792000)]
        messages.append((src, dst, hop, parent, path))
        return len(messages) - 1

    def fanout(src, max_hop, parent):
        blade, pod = src // 8, src // 64
        card_slot, blade_slot = blades[blade].index(src), pods[pod].index(blade)
        for dst in blades[blade]:
            if dst != src:
                emit(src, dst, 0, parent)
        if max_hop >= 1:
            for dst_blade in pods[pod]:
                if dst_blade != blade:
                    group = blades[dst_blade]
                    dst = group[card_slot % len(group)]
                    fanout(dst, 0, emit(src, dst, 1, parent))
        if max_hop == 2:
            for dst_pod, group in pods.items():
                if dst_pod != pod:
                    landing = blades[group[blade_slot % len(group)]]
                    dst = landing[card_slot % len(landing)]
                    fanout(dst, 1, emit(src, dst, 2, parent))

    for owner in ranks:
        first = len(messages)
        fanout(owner, 2, None)
        assert sorted(m[1] for m in messages[first:]) == sorted(set(ranks) - {owner})


def simulate(messages, resources, size):
    left = [Fraction(size)] * len(messages)
    arrived = {}
    t = Fraction(0)
    while len(arrived) < len(messages):
        ready, future = [], []
        for i, (_, _, _, parent, _) in enumerate(messages):
            if i in arrived or (parent is not None and parent not in arrived):
                continue
            release = 0 if parent is None else arrived[parent]
            if release <= t:
                ready.append(i)
            else:
                future.append(release - t)
        rates = dict.fromkeys(ready, Fraction(0))
        free = set(ready)
        available = resources.copy()
        while free:
            usage = Counter(port for i in free for port in messages[i][4])
            step = min(Fraction(available[port], n) for port, n in usage.items())
            for port, n in usage.items():
                available[port] -= n * step
            for i in free:
                rates[i] += step
            free = {i for i in free if all(available[port] for port in messages[i][4])}
        dt = min(future + [left[i] / rates[i] for i in ready])
        t += dt
        for i in ready:
            left[i] -= dt * rates[i]
            if not left[i]:
                arrived[i] = t + 1
    return arrived


def reference(ranks, size):
    messages, resources = [], {}
    append_group(ranks, messages, resources)
    return float(max(simulate(messages, resources, size).values())), messages


def verify(exe, topo, ranks, size):
    elapsed, messages = reference(ranks, size)
    for view in ranks:
        out = subprocess.check_output([exe, topo, str(size), "--ranks", ",".join(map(str, ranks)),
                                       "--rank", str(view)], text=True)
        predicted = float(re.search(r"elapsed_us=([\d.eE+-]+)", out)[1])
        assert abs(predicted - elapsed) <= 1e-10 * max(elapsed, 1), (ranks, predicted, elapsed)
        for scope, divisor, lowest_hop in (("card", 1, 0), ("blade_boundary", 8, 1), ("pod_boundary", 64, 2)):
            selected = [m for m in messages if m[2] >= lowest_hop]
            expected = tuple(sum(m[i] // divisor == view // divisor for m in selected) for i in (0, 1))
            matched = re.search(rf"^{scope}  tx_blocks=(\d+)  rx_blocks=(\d+)", out, re.M)
            assert tuple(map(int, matched.groups())) == expected, (scope, ranks, view, expected)


def verify_world(exe, topo, groups, size, option, selection, views):
    messages, resources, group_ends = [], {}, {}
    for members in groups:
        start = len(messages)
        append_group(members, messages, resources)
        for r in members:
            group_ends[r] = range(start, len(messages))
    arrivals = simulate(messages, resources, size)
    round_end = float(max(arrivals.values()))
    for view in views:
        expected = float(max(arrivals[i] for i in group_ends[view]))
        out = subprocess.check_output([exe, topo, str(size), "--world", str(len(group_ends)), option,
                                       selection, "--rank", str(view)], text=True)
        for label, wanted in (("group_elapsed_us", expected), ("round_elapsed_us", round_end)):
            got = float(re.search(rf"\b{label}=([\d.eE+-]+)", out)[1])
            assert abs(got - wanted) <= 1e-10 * max(wanted, 1), (view, label, got, wanted)
        for scope, divisor, lowest_hop in (("card", 1, 0), ("blade_boundary", 8, 1), ("pod_boundary", 64, 2)):
            counts = tuple(sum(m[side] // divisor == view // divisor for m in messages if m[2] >= lowest_hop)
                           for side in (0, 1))
            matched = re.search(rf"^{scope}  tx_blocks=(\d+)  rx_blocks=(\d+)", out, re.M)
            assert tuple(map(int, matched.groups())) == counts, (view, scope, counts)
        assert int(re.search(r"\bworld_logical_p2ps=(\d+)", out)[1]) == len(messages)
    return round_end


def world_cases(exe, topo):
    # Enumerate the group/slot coordinates directly, independently of seed inference.
    for c, b, d in ((8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 2, 4), (1, 4, 8)):
        groups = [[64*(dp+k) + 8*(bp+j) + cp+i for k in range(d) for j in range(b) for i in range(c)]
                  for dp in range(0, 8, d) for bp in range(0, 8, b) for cp in range(0, 8, c)]
        seed = ",".join(map(str, groups[-1]))
        verify_world(exe, topo, groups, 1048576, "--ranks", seed, [0, 511])
    parity = [[base + bit + 2*i for i in range(8)] for base in range(0, 32, 16) for bit in (0, 1)]
    verify_world(exe, topo, parity, 65536, "--ranks", ",".join(map(str, parity[1])), [0, 15])
    translated = [list(range(i, i+3)) for i in range(0, 24, 3)]
    verify_world(exe, topo, translated, 56000, "--ranks", "3-5", [0, 6, 8, 15, 23])
    mixed = [[0,1,2,3], [4,5,8,9], [6,7,10,11], [12,13,14,15]]
    verify_world(exe, topo, mixed, 56000, "--groups", "0-3|4-5,8-9|6-7,10-11|12-15", [0, 4, 12])
    # Several groups use the last blade through different branches and at different times.
    mixed = [list(range(i, i+4)) for i in range(0, 72, 4)]
    for a, i, b, j in ((0,3,16,0), (2,2,17,0), (0,2,3,0)):
        mixed[a][i], mixed[b][j] = mixed[b][j], mixed[a][i]
    selection = "|".join(",".join(map(str, group)) for group in reversed(mixed))
    for size in (17, 1048576):
        verify_world(exe, topo, mixed, size, "--groups", selection, [0, 4, 64, 71])


if __name__ == "__main__":
    exe, topo = map(Path, sys.argv[1:3])
    if sys.argv[3:] == ["--world"]:
        world_cases(exe, topo)
        print("Concurrent group times and physical traffic match the explicit-message reference.")
        sys.exit(0)
    for ranks in ([1, 3, 9, 11], [0, 1, 8, 64], [7, 9, 67, 72, 129, 131, 139],
                  [0, 2, 7, 9, 14, 24, 65, 68, 71, 81, 131, 145]):
        for size in (17, 1048576):
            verify(exe, topo, ranks, size)
    print("Tiny explicit broadcast trees agree on time and on each rank, blade and PoD boundary.")
