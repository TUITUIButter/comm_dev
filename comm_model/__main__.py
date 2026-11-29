"""Command-line entry points for native topology inspection and AllGather prediction."""

import argparse
from statistics import median
import sys
from time import perf_counter_ns

from . import RankDomain, Topology, atlas_allgather, atlas_allgather_world


def _topo(args):
    topo = Topology.load(args.topology)
    if args.output:
        topo.save(args.output)
    print(f"{topo.xpu_count} XPUs, {len(topo.hierarchy)} levels")
    for unit in topo.hierarchy:
        print(f"{unit.name}  instances={unit.instances}  XPUs/unit={unit.xpus_per_unit}")
        for r in unit.connections:
            print(f"  {r.src.owner}.{r.src.component} -> {r.tar.owner}.{r.tar.component}  {r.kind}  "
                  f"planes={r.planes}  ports/pair={r.ports}  {r.bandwidth:g} GB/s/port  "
                  f"links/unit={r.links}  latency={r.latency:g} us")


def _report(r, trace, world):
    branches = ("mesh", "via_SWITCH_L2", "via_5808", "via_1825_Leaf_Spine")[:4 if r.cluster_topology else 3]
    print(f"participants={r.ranks}  input_bytes_per_card={r.input_bytes}  active_blades={r.active_blades}  "
          f"active_pods={r.active_pods}" + (f"  active_superpods={r.active_superpods}" if r.cluster_topology else ""))
    print(f"rank_roles={r.rank_roles}  blade_roles={r.blade_roles}  pod_shapes={r.pod_shapes}  "
          f"fabric_route_classes={r.fabric_routes}  logical_p2ps={r.p2p_messages}")
    print(f"rank={r.view_rank}  blade={r.view_rank//8}  pod={r.view_rank//64}")

    def volume(label, tx, rx):
        print(f"{label}  tx_blocks={tx}  rx_blocks={rx}  tx_bytes={tx*r.input_bytes}  rx_bytes={rx*r.input_bytes}")

    for label, traffic, first in (("card", r.card, 0), ("blade_boundary", r.blade, 1)):
        volume(label, sum(traffic.tx), sum(traffic.rx))
        for hop in range(first, len(branches)):
            volume("  "+branches[hop], traffic.tx[hop], traffic.rx[hop])
    volume("pod_boundary", sum(r.pod.tx), sum(r.pod.rx))
    if r.cluster_topology:
        volume("superpod_boundary", r.superpod.tx[3], r.superpod.rx[3])
    print(f"startup_us={r.startup_us:.12g}  elapsed_us={r.elapsed_us:.12g}  "
          f"useful_rx_GB/s_per_card={r.useful_rx_gbps_per_card:.12g}")
    labels = ("mesh", "pod", "global", "cluster")
    print("last_arrival_us  " + "  ".join(f"{labels[h]}={r.last_arrival_us[h]:.12g}" for h in range(len(branches))))
    if trace:
        print(f"Initial P2P destinations for rank {r.view_rank}")
        for name, peers in zip(branches, r.initial_peers):
            print("  " + name, *peers)
        columns = len(branches) - 1
        print("Fabric intervals (times in us, rates in GB/s on the selected card; PoD,5808"
              + (",cluster)" if r.cluster_topology else ")"))
        access = "access-L1[0:4]" if r.cluster_topology else "access"
        ports = [f"{dev}.{direction}" for dev in (access, "blade-L2", "blade-5808", "L1-1825",
                                                  "1825-Leaf", "Leaf-Spine") for direction in ("tx", "rx")]

        def row(values):
            return ",".join(format(v, ".12g") for v in values[:columns])

        for interval in r.fabric_timeline:
            saturated = "".join(" "+port for port, flag in zip(ports, interval.saturated) if flag)
            print(f"  [{interval.begin_us:.12g}, {interval.end_us:.12g})  tx_flows={row(interval.tx_flows)}  "
                  f"rx_flows={row(interval.rx_flows)}  tx_GB/s={row(interval.tx_gbps)}  "
                  f"rx_GB/s={row(interval.rx_gbps)}  saturated={saturated}")
        print("Direct mesh releases on the selected card (one independent directed link per peer)")
        for event in r.mesh_releases:
            print(f"  ready_us={event.ready_us:.12g}  peers={event.peers}  new_blocks/peer={event.blocks_per_peer}"
                  f"  link_drain_us_if_no_new_blocks={event.drain_us:.12g}")
    if world:
        print(f"world_size={r.world_size}  group_count={r.group_count}  group_size={r.ranks}  "
              f"group_first_rank={r.group_first_rank}" + (f"  member_mask={r.member_mask}" if r.member_mask is not None else ""))
        print(f"world_logical_p2ps={r.world_p2p_messages}  group_elapsed_us={r.elapsed_us:.12g}  "
              f"round_elapsed_us={r.round_elapsed_us:.12g}")


def _ag(args):
    if args.repeat <= 0 or args.repeat >= 2**32:
        raise ValueError("repeat count must be a positive unsigned integer")
    if args.groups is not None and args.world is None:
        raise ValueError("--groups requires --world")
    if args.groups is not None:
        selection = [RankDomain.parse(g) for g in args.groups.split("|")]
    elif args.ranks is not None:
        selection = RankDomain.parse(args.ranks)
    elif args.size is not None:
        selection = RankDomain.prefix(args.size)
    else:
        selection = None
    start = perf_counter_ns()
    topo = Topology.load(args.topology)
    load_us = (perf_counter_ns()-start)/1000
    if selection is None:
        selection = RankDomain.prefix(topo.xpu_count if args.world is None else args.world)
    seed = selection[0] if args.groups is not None else selection
    view = seed.first if args.rank is None else args.rank

    def solve():
        if args.world is None:
            return atlas_allgather(topo, selection, args.input_bytes, view, args.timeline)
        return atlas_allgather_world(topo, args.world, selection, args.input_bytes, view, args.timeline)

    if args.repeat > 1:
        solve()
    times = []
    result = None
    for _ in range(args.repeat):
        start = perf_counter_ns()
        answer = solve()
        end = perf_counter_ns()
        times.append((end-start)/1000)
        # Destroy the previous result outside the measured call, as in C++.
        result = answer
    _report(result, args.timeline, args.world is not None)
    if args.world is not None or args.repeat > 1 or result.cluster_topology:
        times.sort()
        print(f"topology_load_us={load_us:.12g}  solve_samples={args.repeat}  solve_us_p50={median(times):.12g}"
              f"  solve_us_p95={times[args.repeat-1-args.repeat//20]:.12g}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    topo = commands.add_parser("topo", help="inspect or save a native JSONC topology")
    topo.add_argument("topology")
    topo.add_argument("output", nargs="?")
    ag = commands.add_parser("allgather", help="predict a hierarchical AllGather")
    ag.add_argument("topology")
    ag.add_argument("input_bytes", type=int, help="input bytes per participating rank")
    ag.add_argument("--world", type=int, help="fill physical ranks [0,W) with simultaneous groups")
    domains = ag.add_mutually_exclusive_group()
    domains.add_argument("--size", type=int)
    domains.add_argument("--ranks", help="seed ranks, inclusive ranges or first-last:stride")
    domains.add_argument("--groups", help="complete partition, separated by |")
    ag.add_argument("--rank", type=int, help="physical rank to observe")
    ag.add_argument("--timeline", action="store_true")
    ag.add_argument("--repeat", type=int, default=1, help="in-process calls including plan construction")
    args = parser.parse_args(argv)
    try:
        if args.command == "topo":
            _topo(args)
        else:
            _ag(args)
    except (ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
