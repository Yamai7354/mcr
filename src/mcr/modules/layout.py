"""Real positions for the points of the field, laid out from how close they are to each other.

Each point gets a home when it arrives: the place that best agrees with its closeness to the
points already there. Relations then move it from home. Where it is now is worked out from the
homes and the relations every time, so a relation that is taken back also takes back its pull.
Design: docs/memory.md, "Two geometries".
"""

import hashlib
import math
from collections.abc import Iterable, Mapping

Place = list[float]

FAR = 1.0
"""The distance from which two points have nothing to do with each other."""
_ROUNDS = 100
_DIGITS = 6
"""Rounding keeps the saved state short, and a restored instance equal to one that ran on."""


class Layout:
    def __init__(self, dimensions: int, homes: dict[str, Place], places: dict[str, Place]) -> None:
        self._dimensions = dimensions
        self._homes = homes
        self._places = places

    def __contains__(self, point: str) -> bool:
        return point in self._homes

    def keep(self, points: Iterable[str]) -> None:
        points = set(points)
        for point in [p for p in self._homes if p not in points]:
            del self._homes[point]
            self._places.pop(point, None)

    def settle(self, point: str, closeness: Mapping[str, float]) -> float:
        """Give a new point its home. Returns by how much its closeness is off, on average.

        Points it has nothing in common with only need to be far enough, not at one distance.
        """
        others = [(self._homes[other], FAR - near) for other, near in closeness.items()]
        start = _direction(point, self._dimensions)
        near = [(home, FAR - distance) for home, distance in others if distance < FAR]
        if near:
            weight = math.fsum(w for _, w in near)
            home = [
                math.fsum(h[axis] * w for h, w in near) / weight + x / 100
                for axis, x in enumerate(start)
            ]
        else:
            home = self._outside(start)
        for _ in range(_ROUNDS):
            wishes = []
            for other, wanted in others:
                distance = math.dist(home, other)
                if wanted >= FAR and distance >= FAR:
                    continue
                scale = wanted / distance if distance else 0.0
                wishes.append([o + (h - o) * scale for h, o in zip(home, other, strict=True)])
            if not wishes:
                break
            home = [math.fsum(axis) / len(wishes) for axis in zip(*wishes, strict=True)]
        self._homes[point] = [round(x, _DIGITS) for x in home]
        self._places[point] = self._homes[point]
        off = [abs(_near(self._homes[point], h) - (FAR - wanted)) for h, wanted in others]
        return math.fsum(off) / len(off) if off else 0.0

    def _outside(self, direction: Place) -> Place:
        """Beyond every point there is, so that a stranger is near nobody by accident."""
        if not self._homes:
            return [0.0] * self._dimensions
        homes = list(self._homes.values())
        middle = [math.fsum(axis) / len(homes) for axis in zip(*homes, strict=True)]
        reach = max(math.dist(middle, home) for home in homes) + FAR
        return [m + x * reach for m, x in zip(middle, direction, strict=True)]

    def move(
        self, drawn: Mapping[tuple[str, str], float], pushed: Mapping[tuple[str, str], float]
    ) -> None:
        """Move points from home: drawn together by a share of the distance, or pushed apart.

        Points that nothing draws or pushes stay exactly where they are.
        """
        limits = []
        for pairs, sign in ((drawn, -1), (pushed, 1)):
            for (first, second), amount in sorted(pairs.items()):
                if amount and first in self._homes and second in self._homes:
                    apart = math.dist(self._homes[first], self._homes[second])
                    wanted = apart + amount if sign > 0 else apart * (1 - amount)
                    limits.append((first, second, sign, wanted))
        now = {id_: list(self._homes[id_]) for limit in limits for id_ in limit[:2]}
        for _ in range(_ROUNDS):
            steps: dict[str, list[Place]] = {}
            for first, second, sign, wanted in limits:
                a, b = now[first], now[second]
                distance = math.dist(a, b)
                if sign * (wanted - distance) <= 10**-_DIGITS:
                    continue
                if distance:
                    away = [(x - y) / distance for x, y in zip(a, b, strict=True)]
                else:
                    away = _direction(f"{first}|{second}", self._dimensions)
                half = (wanted - distance) / 2
                steps.setdefault(first, []).append([x * half for x in away])
                steps.setdefault(second, []).append([-x * half for x in away])
            if not steps:
                break
            for id_, wishes in steps.items():
                for axis in range(self._dimensions):
                    now[id_][axis] += math.fsum(w[axis] for w in wishes) / len(wishes)
        self._places.clear()
        self._places.update(self._homes)
        self._places.update({id_: [round(x, _DIGITS) for x in at] for id_, at in now.items()})

    def closeness(self, first: str, second: str) -> float:
        a, b = self._places.get(first), self._places.get(second)
        return _near(a, b) if a and b else 0.0


def _near(a: Place, b: Place) -> float:
    return max(0.0, FAR - math.dist(a, b))


def _direction(name: str, dimensions: int) -> Place:
    """Some direction, always the same for the same name."""
    raw = [
        int.from_bytes(hashlib.sha256(f"{name} {axis}".encode()).digest()[:4]) / 2**31 - 1
        for axis in range(dimensions)
    ]
    size = math.hypot(*raw) or 1.0
    return [x / size for x in raw]
