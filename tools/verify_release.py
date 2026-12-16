"""Verify the published core co-authorship metrics offline with the standard library."""

import argparse
import csv
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path

Graph = dict[str, set[str]]


def rows(path: Path, columns: list[str]) -> Iterator[tuple[str, list[str]]]:
    """Report file and line numbers without echoing any input records."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != columns:
                raise ValueError(f"{path.name}: expected header {','.join(columns)}")
            for row in reader:
                location = f"{path.name}:{reader.line_num}"
                if len(row) != len(columns):
                    raise ValueError(f"{location}: expected {len(columns)} fields")
                fields = [field.strip() for field in row]
                if not all(fields):
                    raise ValueError(f"{location}: empty field")
                yield location, fields
    except OSError as exc:
        raise ValueError(f"{path.name}: cannot read file") from exc
    except (csv.Error, UnicodeError) as exc:
        raise ValueError(f"{path.name}: invalid UTF-8 or malformed CSV") from exc


def read_graph(directory: Path) -> Graph:
    # Seed the graph from the node table so isolates count in the denominator.
    graph: Graph = {}
    for location, (node, _) in rows(directory / "coauthorship_nodes.csv", ["node", "culture"]):
        if node in graph:
            raise ValueError(f"{location}: duplicate node")
        graph[node] = set()

    edges = directory / "coauthorship_edges.csv"
    for location, (source, target, weight) in rows(edges, ["source", "target", "weight"]):
        if source not in graph or target not in graph:
            raise ValueError(f"{location}: unknown endpoint")
        if source == target:
            raise ValueError(f"{location}: self-loop")
        if target in graph[source]:
            raise ValueError(f"{location}: duplicate undirected edge")
        if not re.fullmatch(r"0*[1-9][0-9]*", weight):
            raise ValueError(f"{location}: weight must be a positive integer")
        graph[source].add(target)
        graph[target].add(source)
    return graph


def metrics(graph: Graph) -> dict[str, int | float]:
    unseen = set(graph)
    sizes = []
    while unseen:
        stack = [unseen.pop()]
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for neighbor in graph[node]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        sizes.append(size)

    largest = max(sizes, default=0)
    degrees = [len(neighbors) for neighbors in graph.values()]
    return {
        "nodes": len(graph),
        "edges": sum(degrees) // 2,
        "isolates": degrees.count(0),
        "components": len(sizes),
        "components_size2plus": sum(size >= 2 for size in sizes),
        "lcc_nodes": largest,
        "lcc_share_pct": round(100 * largest / len(graph), 1) if graph else 0.0,
        "max_degree": max(degrees, default=0),
    }


def read_core(path: Path) -> dict:
    # json.loads otherwise accepts nonstandard numbers and silently overwrites duplicate keys.
    def reject_constant(token: str) -> None:
        raise ValueError("nonstandard JSON number")

    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant,
                          object_pairs_hook=unique_object)
    except OSError as exc:
        raise ValueError(f"{path.name}: cannot read file") from exc
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path.name}: invalid JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("core"), dict):
        raise ValueError(f"{path.name}: expected a core object")
    return data["core"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="directory containing release/ and results/ (default: repository root)")
    parser.add_argument("--snapshot", default="2026-11-01", help="snapshot label (default: %(default)s)")
    args = parser.parse_args()
    label = args.snapshot
    if not label.strip() or label.endswith((" ", ".")) or any(c in label for c in "/\\:\0"):
        parser.error("--snapshot must be a single directory name")

    try:
        computed = metrics(read_graph(args.root / "release" / label))
        core = read_core(args.root / "results" / label / "network" / "network.json")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    passed = True
    for name, value in computed.items():
        recorded = core.get(name)
        # JSON booleans compare equal to 0 and 1 in Python.
        if type(recorded) not in (int, float):
            recorded = "<invalid>" if name in core else "<missing>"
        match = value == recorded
        print(f"{'PASS' if match else 'FAIL'} {name:<21} computed={value} recorded={recorded}")
        passed = passed and match
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
