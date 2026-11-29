"""Physical rank selections stored as disjoint inclusive runs."""

from bisect import bisect_left
import re


MAX_RANKS = 131072


class RankDomain:
    __slots__ = ("_runs", "_size", "varying_bits")

    def __init__(self, ranks=()):
        self._runs = []
        self._size = 0
        self.varying_bits = 0
        for rank in sorted(ranks):
            self.add_range(rank, rank)

    @classmethod
    def prefix(cls, size: int):
        if type(size) is not int:
            raise ValueError("domain size must be an integer")
        domain = cls()
        domain.add_range(0, size - 1)
        return domain

    @classmethod
    def parse(cls, selection: str):
        domain = cls()
        for entry in selection.split(","):
            match = re.fullmatch(r"\s*([0-9]+)\s*(?:-\s*([0-9]+)\s*(?::\s*([0-9]+)\s*)?)?", entry)
            if not match:
                raise ValueError(f"invalid rank selection {entry!r}")
            lo, hi, step = int(match[1]), int(match[2] or match[1]), int(match[3] or 1)
            if not (0 <= lo <= hi < MAX_RANKS and 0 < step < 2**32):
                raise ValueError(f"invalid rank range {entry!r}")
            if step == 1:
                domain.add_range(lo, hi)
            else:
                for rank in range(lo, hi + 1, step):
                    domain.add_range(rank, rank)
        return domain

    def add_range(self, first: int, last: int):
        if type(first) is not int or type(last) is not int or not 0 <= first <= last < MAX_RANKS:
            raise ValueError("rank range outside [0,131071]")
        runs = self._runs
        i = bisect_left(runs, (first,))
        if (i and runs[i-1][1] >= first) or (i < len(runs) and runs[i][0] <= last):
            raise ValueError("overlapping rank selection")
        anchor = runs[0][0] if runs else first
        self.varying_bits |= (anchor ^ first) | ((1 << (first ^ last).bit_length()) - 1)
        self._size += last - first + 1
        joins_left = i > 0 and runs[i-1][1] + 1 == first
        joins_right = i < len(runs) and last + 1 == runs[i][0]
        lo = runs[i-1][0] if joins_left else first
        hi = runs[i][1] if joins_right else last
        runs[i-int(joins_left):i+int(joins_right)] = [(lo, hi)]

    def __len__(self):
        return self._size

    def __contains__(self, rank):
        i = bisect_left(self._runs, (rank + 1,))
        return i > 0 and rank <= self._runs[i-1][1]

    def __iter__(self):
        for lo, hi in self._runs:
            yield from range(lo, hi + 1)

    @property
    def first(self):
        if not self._runs:
            raise ValueError("empty AllGather domain")
        return self._runs[0][0]

    @property
    def last(self):
        if not self._runs:
            raise ValueError("empty AllGather domain")
        return self._runs[-1][1]
