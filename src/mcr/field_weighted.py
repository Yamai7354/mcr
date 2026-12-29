"""Weighted signed relations, nuclei, inhibition and reified links.

Categorical field.latent remains the default arm. Design: docs/phase-4-contracts.md C3.
"""

from typing import Any


def key(first: str, second: str) -> str:
    left, right = sorted((first, second))
    return f"{left}|{right}"


def record(
    first: str,
    second: str,
    *,
    closeness: float,
    attraction: float,
    repulsion: float,
    status: str,
    source: str,
    step: int,
    relation_id: str,
) -> dict[str, Any]:
    return {
        "id": relation_id,
        "endpoints": [first, second],
        "closeness": _bound(closeness),
        "attraction": _bound(attraction),
        "repulsion": _bound(repulsion),
        "activation": 0.0,
        "stability": 0.2,
        "resolution": 1.0,
        "status": status,
        "source": source,
        "step": step,
        "layer": "interstitial",
    }


def update(edge: dict[str, Any], *, attraction: float = 0.0, repulsion: float = 0.0) -> None:
    edge["attraction"] = _bound(float(edge["attraction"]) + attraction)
    edge["repulsion"] = _bound(float(edge["repulsion"]) + repulsion)
    edge["stability"] = _bound(float(edge["stability"]) + 0.05)
    edge["activation"] = _bound(float(edge["activation"]) + 0.1)


def nucleate(state: dict[str, Any], first: str, second: str, step: int) -> dict[str, Any]:
    nuclei: list[dict] = state.setdefault("nuclei", [])
    members = tuple(sorted((first, second)))
    for nucleus in nuclei:
        if tuple(nucleus["members"]) == members and nucleus["status"] != "dissolved":
            return nucleus
    number = int(state.get("nuclei_formed", 0)) + 1
    state["nuclei_formed"] = number
    nucleus = {
        "id": f"n{number}",
        "members": list(members),
        "status": "provisional",
        "support": 1,
        "step": step,
        "lineage": [first, second],
    }
    nuclei.append(nucleus)
    return nucleus


def inhibit(
    state: dict[str, Any], origin: str, neighbors: list[str], step: int, reach: int
) -> dict:
    waves: list[dict] = state.setdefault("waves", [])
    number = int(state.get("waves_formed", 0)) + 1
    state["waves_formed"] = number
    wave = {
        "id": f"w{number}",
        "origin": origin,
        "neighbors": neighbors[:reach],
        "amplitude": 0.4,
        "step": step,
        "decay": 0.5,
    }
    waves.append(wave)
    return wave


def decay_waves(state: dict[str, Any]) -> None:
    kept = []
    for wave in state.get("waves", []):
        wave["amplitude"] = round(float(wave["amplitude"]) * float(wave["decay"]), 3)
        if wave["amplitude"] >= 0.05:
            kept.append(wave)
    state["waves"] = kept


def evolve(nucleus: dict[str, Any], support: int, conflict: bool) -> str:
    nucleus["support"] = support
    if conflict and support <= 1:
        nucleus["status"] = "split" if len(nucleus["members"]) > 2 else "dissolved"
    elif support >= 2 and not conflict:
        nucleus["status"] = "stable"
    elif support == 0:
        nucleus["status"] = "dissolved"
    return nucleus["status"]


def reify(state: dict[str, Any], edge: dict[str, Any]) -> dict[str, Any]:
    objects: dict[str, dict] = state.setdefault("reified", {})
    found = objects.get(edge["id"])
    if found:
        return found
    item = {
        "id": edge["id"],
        "kind": "relation",
        "endpoints": list(edge["endpoints"]),
        "qualifiers": {"status": edge["status"], "layer": edge.get("layer", "interstitial")},
        "links": [],
    }
    objects[edge["id"]] = item
    return item


def traverse(state: dict[str, Any], start: str, budget: int) -> list[str]:
    objects: dict[str, dict] = state.get("reified", {})
    seen: list[str] = []
    stack = [start]
    while stack and len(seen) < budget:
        current = stack.pop()
        if current in seen:
            continue
        seen.append(current)
        item = objects.get(current)
        if not item:
            continue
        for linked in item.get("links", []):
            if linked not in seen:
                stack.append(linked)
        for endpoint in item.get("endpoints", []):
            if endpoint not in seen:
                stack.append(endpoint)
    return seen


def layer_params(layer: str) -> dict[str, float]:
    if layer == "settled":
        return {"attraction": 0.2, "inhibition": 0.1, "saturation": 0.8}
    return {"attraction": 0.35, "inhibition": 0.3, "saturation": 0.5}


def _bound(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
