"""Compact persisted elastic records, without looking up immutable source material.

Expanded entries are self-describing dictionaries. Contracted entries use fixed-schema
rows keyed by stable identity. A run of entirely worn adjacent episodes can share one
identity interval and step progression. These encodings are lossless with respect to
retained fields, not to original observations.
"""

from typing import Any

_NODE = ("step", "resolution", "detail", "unknown", "corrected_by")
_EDGE = ("endpoints", "status", "attraction", "repulsion", "payload")


def _decode(records: dict, fields: tuple[str, ...]) -> dict[str, dict]:
    return {
        id_: dict(value)
        if isinstance(value, dict)
        else {"id": id_, **dict(zip(fields, value, strict=True))}
        for id_, value in records.items()
    }


def _worn(id_: str, step: int) -> dict:
    return {
        "id": id_,
        "step": step,
        "resolution": 0.0,
        "detail": "",
        "unknown": ["wording unavailable"],
    }


def lookup_node(state: dict, id_: str) -> dict | None:
    """Read one retained identity without materializing a whole compressed interval."""
    raw = state.get("nodes", {})
    if id_ in raw:
        value = raw[id_]
        node = _worn(id_, value) if isinstance(value, int) else _decode({id_: value}, _NODE)[id_]
        if node.get("corrected_by") is None:
            node.pop("corrected_by", None)
        return node
    prefix, marker, suffix = id_.rpartition("/o")
    if not marker or not suffix.isdecimal() or str(int(suffix)) != suffix:
        return None
    number = int(suffix)
    for owner, first, count, step, delta in state.get("runs", []):
        if owner == prefix and first <= number < first + count:
            return _worn(id_, step + (number - first) * delta)
    return None


def decode_nodes(state: dict) -> dict[str, dict]:
    nodes = {}
    for id_, value in state.get("nodes", {}).items():
        nodes[id_] = (
            _worn(id_, value) if isinstance(value, int) else _decode({id_: value}, _NODE)[id_]
        )
        if nodes[id_].get("corrected_by") is None:
            nodes[id_].pop("corrected_by", None)
    for prefix, first, count, step, delta in state.get("runs", []):
        for offset in range(count):
            id_ = f"{prefix}/o{first + offset}"
            if id_ in nodes:
                raise ValueError(f"duplicate elastic identity {id_}")
            nodes[id_] = _worn(id_, step + offset * delta)
    return dict(sorted(nodes.items(), key=lambda item: (item[1]["step"], item[0])))


def decode_edges(state: dict) -> dict[str, dict]:
    return _decode(state.get("edges", {}), _EDGE)


def _encode_node(node: dict) -> dict | list | int:
    if node["resolution"] == 1:
        return node
    if node == _worn(node["id"], node["step"]):
        return node["step"]
    return [node.get(k) for k in _NODE]


def _runs(nodes: dict) -> list:
    """Only fully worn, uncorrected observations with consecutive IDs may share a run."""
    candidates = []
    for id_, value in nodes.items():
        prefix, marker, suffix = id_.rpartition("/o")
        if isinstance(value, int) and marker and suffix.isdecimal() and str(int(suffix)) == suffix:
            candidates.append((prefix, int(suffix), value, id_))
    candidates.sort()
    runs = []
    start = 0
    while start < len(candidates):
        prefix, first, step, _ = candidates[start]
        end = start + 1
        if end < len(candidates):
            delta = candidates[end][2] - step
            while end < len(candidates):
                p, number, at, _ = candidates[end]
                offset = end - start
                if (
                    p != prefix
                    or number != first + offset
                    or at != step + offset * delta
                    or delta < 0
                ):
                    break
                end += 1
        else:
            delta = 0
        if end - start >= 4:
            runs.append([prefix, first, end - start, step, delta])
            for _, _, _, id_ in candidates[start:end]:
                del nodes[id_]
        start = end
    return runs


def pack(state: dict) -> dict[str, Any]:
    """Return the actual retained payload; expanded and protected nodes remain explicit."""
    nodes = decode_nodes(state)
    edges = decode_edges(state)
    encoded = {id_: _encode_node(node) for id_, node in nodes.items()}
    runs = _runs(encoded)
    return {
        "nodes": encoded,
        "runs": runs,
        "edges": {
            id_: [edge[k] for k in _EDGE] if edge["status"] != "active" else edge
            for id_, edge in edges.items()
        },
        "lifecycle": {
            id_: status for id_, status in state.get("lifecycle", {}).items() if id_ not in nodes
        },
        "accounts": state.get("accounts", []),
        "repairs": state.get("repairs", []),
    }
