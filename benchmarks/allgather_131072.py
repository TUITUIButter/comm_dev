"""Measure 128-rank AG on the native 131072-card topology, isolated and concurrently tiled."""
import argparse
import csv
from itertools import product
import random
import re
import statistics
import subprocess
import sys
import time

from allgather_512 import ROOT, rank_ranges


def regular_128p():
    for c, b, d, s in product((8, 4, 2, 1), (8, 4, 2, 1), (16, 8, 4, 2, 1), (1, 2, 4, 8, 16, 32, 64, 128)):
        if c * b * d * s == 128:
            ranks = [1024*sp + 64*pod + 8*blade + card for sp in range(s) for pod in range(d)
                     for blade in range(b) for card in range(c)]
            yield (c, b, d, s), rank_ranges(ranks)


def random_128p():
    return rank_ranges(sorted(random.Random(950).sample(range(131072), 128)))


def measure(seed, args, tiled, repetitions):
    command = [ROOT / "build/allgather", ROOT / "topo-atlas950-131072.jsonc",
               str(args.bytes), "--ranks", seed]
    if tiled:
        command.extend(["--world", "131072"])
    run = subprocess.run(["/usr/bin/time", "-f", "rss_kib=%M", *command, "--repeat", str(repetitions)],
                         check=True, text=True, capture_output=True)
    fields = dict(re.findall(r"\b([\w/]+)=([\d.eE+-]+)", run.stdout + run.stderr))
    ag = fields["elapsed_us"]
    if tiled:
        assert fields["group_elapsed_us"] == fields["round_elapsed_us"] == ag
        assert int(fields["world_logical_p2ps"]) == (131072 * 127 if args.bytes else 0)
    fresh_ms, load_us = [], []
    for _ in range(args.cli_samples):
        start = time.perf_counter_ns()
        once = subprocess.run(command, stdout=subprocess.PIPE, check=True)
        fresh_ms.append((time.perf_counter_ns() - start) / 1e6)
        load_us.append(float(re.search(rb"\btopology_load_us=([\d.eE+-]+)", once.stdout)[1]))
    return ["tiled" if tiled else "isolated", fields.get("group_count", "1"),
            fields.get("world_logical_p2ps", fields["logical_p2ps"]), fields["rank_roles"],
            fields["fabric_route_classes"], ag, fields["useful_rx_GB/s_per_card"], repetitions,
            fields["solve_us_p50"], fields["solve_us_p95"], fields["rss_kib"], args.cli_samples,
            round(statistics.median(fresh_ms), 4) if fresh_ms else "",
            statistics.median(load_us) if load_us else fields["topology_load_us"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, default=1048576, help="input bytes per rank")
    parser.add_argument("--repeat", type=int, default=2001)
    parser.add_argument("--cli-samples", type=int, default=31, help="fresh processes per placement and mode")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["placement", "cards_per_blade", "blades_per_pod", "pods_per_superpod", "superpods",
                     "seed_ranks", "bytes_per_rank", "mode", "groups", "logical_p2ps", "rank_roles", "routes",
                     "ag_us", "rx_GB_s_per_rank", "solve_samples", "solve_p50_us", "solve_p95_us", "peak_rss_kib",
                     "cli_samples", "cli_p50_ms", "topology_load_p50_us"])
    for shape, seed in regular_128p():
        for tiled in (False, True):
            writer.writerow(["regular", *shape, seed, args.bytes, *measure(seed, args, tiled, args.repeat)])
    seed = random_128p()
    writer.writerow(["random_seed_950", "", "", "", "", seed, args.bytes, *measure(seed, args, False, min(args.repeat, 51))])


if __name__ == "__main__":
    main()
