"""Raw RBFE cycle residuals independent of the fitted node potentials."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Any


def _canonical(path: tuple[str, ...]) -> tuple[str, ...]:
    """Start at the smallest node and choose a reproducible orientation."""
    start = path.index(min(path))
    path = path[start:] + path[:start]
    return min(path, path[:1] + path[:0:-1])


def _tree_path(u: str, v: str, parent: dict[str, str | None]) -> tuple[str, ...]:
    ancestors = {}
    node = u
    while node is not None:
        ancestors[node] = len(ancestors)
        node = parent[node]
    tail = []
    node = v
    while node not in ancestors:
        tail.append(node)
        node = parent[node]
    return tuple(ancestors)[: ancestors[node] + 1] + tuple(reversed(tail))


def _cycles(adjacency, parent):
    # Retain all short cycles. Sorted neighbors avoid duplicates without
    # materializing all paths of a dense graph.
    nodes = sorted(adjacency)
    for a in nodes:
        for b in sorted(adjacency[a]):
            if b <= a:
                continue
            for c in sorted(adjacency[b]):
                if c <= a:
                    continue
                if c > b and a in adjacency[c]:
                    yield (a, b, c)
                for d in sorted(adjacency[c].intersection(adjacency[a])):
                    if d > b:
                        yield (a, b, c, d)
    # Every non-tree edge completes one independent fundamental cycle. The
    # unique tree path can be arbitrarily long. Short ones were emitted above.
    for u in nodes:
        for v in sorted(adjacency[u]):
            if v > u and parent[u] != v and parent[v] != u:
                path = _tree_path(u, v, parent)
                if len(path) > 4:
                    yield _canonical(path)


def cycle_summary(edges: Sequence[Mapping[str, Any]], limit: float) -> dict[str, Any]:
    """Check reciprocal measurements, all triangles and squares, and a cycle basis.

    The input is one row per directed transformation after repeat handling.
    A reverse measurement contributes its own two-edge cycle. For larger
    loops the minimum and maximum possible signed sums also test every choice
    of measurement direction, without enumerating exponentially many paths.
    Phase sums are diagnostics. Dummy-state reference terms can be leg-specific.
    """
    adj = defaultdict(set)
    directed = defaultdict(list)
    for row in edges:
        u, v = row["from_id"], row["to_id"]
        if u == v:
            raise ValueError("Self edges cannot validate a free energy network")
        directed[u, v].append(row)
        adj[u].add(v)
        adj[v].add(u)

    nodes = sorted(adj)
    parent = {}
    n_components = 0
    for node in nodes:
        if node in parent:
            continue
        n_components += 1
        parent[node] = None
        todo = deque([node])
        while todo:
            current = todo.popleft()
            for other in sorted(adj[current]):
                if other not in parent:
                    parent[other] = current
                    todo.append(other)

    def oriented(pair, name):
        data = [r.get(name) for r in directed.get(pair, ())]
        if not data or any(type(v) not in (int, float) or not math.isfinite(v) for v in data):
            return None
        return math.fsum(data) / len(data)

    def observations(pair, name, reciprocal):
        out = []
        for key, sign in ((pair, 1), (pair[::-1], -1)):
            if key in directed:
                value = oriented(key, name)
                if value is None:
                    return []
                out.append(sign * value)
            if reciprocal:
                break
        return out

    reciprocal_pairs = [pair for pair in sorted(directed) if pair[0] < pair[1] and pair[::-1] in directed]
    checked = failed = 0
    largest = None
    examples = []
    worst = None
    covered = set()

    for path in chain(reciprocal_pairs, _cycles(adj, parent)):
        pairs = list(zip(path, path[1:] + path[:1], strict=True))
        if len(path) >= 3:
            covered.update(tuple(sorted(pair)) for pair in pairs)
        values = [observations(pair, "ddg_kcal_mol", len(path) == 2) for pair in pairs]
        if not all(values):
            raise ValueError("Missing numeric free energy on a cycle")
        low = math.fsum(map(min, values))
        high = math.fsum(map(max, values))
        residual = max((low, high), key=abs)
        record = {
            "nodes": list(path),
            "length": len(path),
            "closure_residual_kcal_mol": round(residual, 4),
            "within_limit": abs(residual) < limit,
        }
        if low != high:
            record["directional_range_kcal_mol"] = [round(low, 4), round(high, 4)]
        # Use the same directed observations for each term of this residual.
        for leg in ("bound", "unbound"):
            phases = [observations(pair, f"{leg}_dg_kcal_mol", len(path) == 2) for pair in pairs]
            if all(phases):
                select = min if residual == low else max
                total = math.fsum(p[v.index(select(v))] for v, p in zip(values, phases, strict=True))
                record[f"{leg}_residual_kcal_mol"] = round(total, 4)
        checked += 1
        failed += int(not record["within_limit"])
        if largest is None or abs(residual) > largest:
            largest, worst = abs(residual), record
        if len(examples) < 50:
            examples.append(record)
    if worst and worst not in examples:
        examples[-1] = worst
    return {
        "connected_components": n_components,
        "cycle_rank": len(directed) - len(nodes) + n_components,
        "pairs_in_cycles_of_length_at_least_three": [list(pair) for pair in sorted(covered)],
        "cycles_checked": checked,
        "cycles_exceeding_limit": failed,
        "cycle_coverage": "reciprocal_pairs_all_triangles_all_squares_and_fundamental_basis",
        "max_cycle_closure_abs_kcal_mol": round(largest, 4) if largest is not None else None,
        "cycles": examples,
    }

