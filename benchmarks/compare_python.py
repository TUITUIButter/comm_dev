"""Paired Python/C++ AllGather benchmarks on the same native topology and ordered rank selections."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

from allgather_512 import ROOT, regular_512
from allgather_131072 import random_128p, regular_128p

FIELDS = ["topology_cards", "active_world", "group_ranks", "placement", "shape", "mode", "seed_ranks",
          "bytes_per_rank", "groups", "rank_roles", "routes", "cpp_ag_us", "python_ag_us",
          "cpp_round_us", "python_round_us", "cpp_rx_gbps", "python_rx_gbps", "solve_samples",
          "cpp_solve_p50_us", "python_solve_p50_us", "solve_ratio", "cpp_solve_p95_us", "python_solve_p95_us",
          "cpp_peak_rss_kib", "python_peak_rss_kib", "fresh_samples", "cpp_load_p50_us", "python_load_p50_us",
          "cpp_load_plus_query_p50_us", "python_load_plus_query_p50_us",
          "cpp_cli_p50_ms", "python_cli_p50_ms"]


def cases():
    for shape, seed in regular_512():
        for world in (None, 512):
            yield 1024, world, "regular", shape, seed, world == 512 and shape == (8,1,1)
    for shape, seed in regular_128p():
        for world in (None, 131072):
            cold = (shape == (8,8,2,1) and world is None) or (shape == (1,1,1,128) and world)
            yield 131072, world, "regular", shape, seed, bool(cold)
    yield 131072, None, "random_seed_950", (), random_128p(), True
    for p in (8, 16, 32, 64, 128, 256, 512, 1024):
        yield 1024, None, "contiguous", (), f"0-{p-1}", False


def run(command, env):
    return subprocess.check_output(command, cwd=ROOT, env=env, stderr=subprocess.STDOUT, text=True)


def fields(out):
    return dict(re.findall(r"\b([\w/]+)=([\d.eE+-]+)", out))


def fresh_processes(commands, env, samples):
    elapsed, loads, load_and_query = [[], []], [[], []], [[], []]
    for iteration in range(samples):
        for i in (iteration % 2, 1 - iteration % 2):
            start = perf_counter_ns()
            out = run(commands[i], env)
            elapsed[i].append((perf_counter_ns() - start)/1e6)
            stats = fields(out)
            load = float(stats["topology_load_us"])
            loads[i].append(load)
            load_and_query[i].append(load + float(stats["solve_us_p50"]))
    if not samples:
        return [0, "", "", "", "", "", ""]
    return [samples, *map(median, loads), *map(median, load_and_query), *map(median, elapsed)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp", type=Path, default=ROOT / "build/allgather")
    parser.add_argument("--bytes", type=int, default=1048576)
    parser.add_argument("--repeat", type=int, default=501)
    parser.add_argument("--random-repeat", type=int, default=51)
    parser.add_argument("--cold-samples", type=int, default=31)
    args = parser.parse_args()
    if min(args.repeat, args.random_repeat) < 2 or args.cold_samples < 0:
        parser.error("use at least two warm samples and a nonnegative fresh-process count")
    env = os.environ.copy()
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env["PYTHONPYCACHEPREFIX"] = str(ROOT / "build/python-cache")
    cpp = str(args.cpp.resolve())
    py = [sys.executable, "-m", "comm_model", "allgather"]
    # Populate interpreter bytecode and OS file caches before measuring fresh processes.
    run([*py, "--help"], env)
    writer = csv.writer(sys.stdout)
    writer.writerow(FIELDS)
    for number, (cards, world, label, shape, seed, cold) in enumerate(cases()):
        options = [f"topo-atlas950-{cards}.jsonc", str(args.bytes), "--ranks", seed]
        if world:
            options += ["--world", str(world)]
        commands = [[cpp, *options], [*py, *options]]
        reps = args.random_repeat if label == "random_seed_950" else args.repeat
        pair = [None, None]
        for i in (number % 2, 1 - number % 2):
            pair[i] = fields(run(["/usr/bin/time", "-f", "rss_kib=%M", *commands[i], "--repeat", str(reps)], env))
        c, p = pair
        for key in ("participants", "logical_p2ps", "rank_roles", "fabric_route_classes",
                    "group_count", "world_logical_p2ps"):
            if c.get(key) != p.get(key):
                raise RuntimeError(f"mismatched {key}: {options}")
        for key in ("elapsed_us", "round_elapsed_us", "useful_rx_GB/s_per_card"):
            if key in c and not math.isclose(float(c[key]), float(p[key]), rel_tol=2e-10, abs_tol=1e-10):
                raise RuntimeError(f"mismatched {key}: {options}")
        writer.writerow([cards, world or c["participants"], c["participants"], label, "x".join(map(str, shape)),
                         "tiled" if world else "isolated", seed, args.bytes, c.get("group_count", 1),
                         c["rank_roles"], c["fabric_route_classes"], c["elapsed_us"], p["elapsed_us"],
                         c.get("round_elapsed_us", c["elapsed_us"]), p.get("round_elapsed_us", p["elapsed_us"]),
                         c["useful_rx_GB/s_per_card"], p["useful_rx_GB/s_per_card"], reps,
                         c["solve_us_p50"], p["solve_us_p50"], float(p["solve_us_p50"])/float(c["solve_us_p50"]),
                         c["solve_us_p95"], p["solve_us_p95"], c["rss_kib"], p["rss_kib"],
                         *fresh_processes(commands, env, args.cold_samples if cold else 0)])


if __name__ == "__main__":
    main()
