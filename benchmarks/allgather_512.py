"""Print AG predictions and host solve times for every regular 8P/16P/32P shape on 512 cards."""
import argparse
import csv
from itertools import groupby, product
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def rank_ranges(ranks):
    result = []
    for _, run in groupby(enumerate(ranks), key=lambda item: item[1] - item[0]):
        values = [rank for _, rank in run]
        result.append(str(values[0]) if len(values) == 1 else f"{values[0]}-{values[-1]}")
    return ",".join(result)


def query(nbytes, seed, *options):
    command = [ROOT / "build/allgather", ROOT / "topo-atlas950-1024.jsonc",
               str(nbytes), "--ranks", seed, *options]
    output = subprocess.check_output(command, text=True)
    return dict(re.findall(r"\b(\w+)=([\d.eE+-]+)", output))


def regular_512():
    for p in (8, 16, 32):
        for c, b, d in product((8, 4, 2, 1), repeat=3):
            if c * b * d == p:
                cards = range(0, 8, 2) if c == 4 else range(c)
                ranks = [64*pod + 8*blade + card for pod in range(d) for blade in range(b) for card in cards]
                yield (c, b, d), rank_ranges(ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, default=1048576, help="input bytes per rank")
    parser.add_argument("--repeat", type=int, default=2001, help="measured in-process calls per shape")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(("world", "group_size", "groups", "cards_per_blade", "blades_per_pod", "pods_per_group",
                     "seed_ranks", "bytes_per_rank", "isolated_ag_us", "group_ag_us", "round_ag_us",
                     "solve_samples", "solve_p50_us", "solve_p95_us", "rank_roles", "fabric_route_classes"))
    for (c, b, d), seed in regular_512():
        isolated = query(args.bytes, seed)
        joint = query(args.bytes, seed, "--world", "512", "--repeat", str(args.repeat))
        writer.writerow((512, c*b*d, joint["group_count"], c, b, d, seed, args.bytes, isolated["elapsed_us"],
                         joint["group_elapsed_us"], joint["round_elapsed_us"], joint["solve_samples"],
                         joint["solve_us_p50"], joint["solve_us_p95"], joint["rank_roles"],
                         joint["fabric_route_classes"]))


if __name__ == "__main__":
    main()
