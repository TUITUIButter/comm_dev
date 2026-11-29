"""Host timings for full-world hierarchical collectives with equal shards or uniform expected MoE traffic."""
import argparse
import csv
import json
import re
import subprocess
import sys

from allgather_512 import ROOT, regular_512
from allgather_131072 import regular_128p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, default=1048576)
    parser.add_argument("--repeat", type=int, default=101)
    parser.add_argument("--local-repeat", type=int, default=11,
                        help="repetitions with example HBM/SUM capacities; zero skips these cases")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(("world", "group_size", "groups", "shape_cards_blades_pods_superpods", "seed", "op",
                     "input_bytes_per_rank", "hbm_GB_s", "sum_elements_per_us", "round_us", "barrier_us",
                     "network_bytes_per_group", "messages_per_world", "compression", "planned_actions",
                     "event_intervals", "samples", "plan_us_p50", "solve_us_p50", "plan_and_solve_us_p50",
                     "topo_load_us", "peak_rss_KiB"))
    placements = [(512, (*shape, 1), seed) for shape, seed in regular_512()]
    placements += [(131072, shape, seed) for shape, seed in regular_128p()]
    local_examples = {(8,8,2,1), (8,2,1,8), (1,1,1,128)}
    for world, shape, seed in placements:
        topo = "topo-atlas950-1024.jsonc" if world == 512 else "topo-atlas950-131072.jsonc"
        modes = [(False, args.repeat)]
        if world == 131072 and shape in local_examples and args.local_repeat:
            modes.append((True, args.local_repeat))
        for local, repeats in modes:
            for op in ("reduce_scatter", "allreduce", "all_to_all", "moe_all_to_allv"):
                options = ["--hbm-gbps", "1000"] if local else []
                if local and op in ("allreduce", "reduce_scatter"):
                    options.extend(["--sum-elements-per-us", "65536"])
                cmd = ["/usr/bin/time", "-f", "rss_kib=%M", ROOT / "build/collective", ROOT / topo, op,
                       "--bytes", str(args.bytes), "--world", str(world), "--ranks", seed, "--repeat", str(repeats), *options]
                run = subprocess.run(cmd, check=True, text=True, capture_output=True)
                r = json.loads(run.stdout)
                assert r["round_elapsed_us"] == r["group_elapsed_us"]
                writer.writerow((world, r["group_size"], r["groups"], "x".join(map(str, shape)), seed, op,
                                 args.bytes, r["hbm_GBps"], r["sum_elements_per_us"], r["round_elapsed_us"],
                                 r["group_barrier_us"], sum(r["group_work"]["network_bytes"]),
                                 sum(r["world_work"]["messages"]), r["compression"], r["planned_actions"],
                                 r["event_intervals"], repeats, r["plan_us_p50"], r["solve_us_p50"],
                                 r["plan_and_solve_us_p50"], r["topology_load_us"],
                                 int(re.search(r"rss_kib=(\d+)", run.stderr)[1])))


if __name__ == "__main__":
    main()
