"""memory.elastic: asymmetric promotion, resolution, dormant relations and repair.

Rehydration is not new evidence. Design: docs/phase-4-contracts.md C4.
"""

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.data import to_line
from mcr.elastic_codec import decode_edges, decode_nodes, pack
from mcr.records import BeliefStatus, Recall
from mcr.view import RecordType


class ElasticMemory:
    def __init__(self, setup: ModuleSetup) -> None:
        self._budget = int(setup.settings["bytes"])
        self._durable = int(setup.settings["durable"])
        self._sleep_expansion = float(setup.settings["sleep_expansion"])
        if self._budget < 0 or self._durable < 0 or not 1 <= self._sleep_expansion <= 4:
            raise ValueError("invalid memory budget, durable capacity or sleep expansion")

    def run(self, context: StepContext) -> None:
        nodes = context.state["nodes"] = decode_nodes(context.state)
        context.state.pop("runs", None)  # Work on decoded records; repack on commit.
        edges = context.state["edges"] = decode_edges(context.state)
        lifecycle: dict[str, str] = context.state.setdefault("lifecycle", {})
        accounts: list[dict] = context.state.setdefault("accounts", [])
        repairs: list[dict] = context.state.setdefault("repairs", [])
        if context.phase is Phase.RECALL:
            accounts.clear()
            self._recall(context, nodes, edges)
            self._account(context)
            context.state.update(pack(context.state))
            return
        repairs.clear()
        # Pending/displaced markers outside the accessible window need not be duplicated.
        visible = {o.id for o in context.view.observations}
        for id_ in tuple(lifecycle):
            if id_ not in visible:
                del lifecycle[id_]
        unread = {words.id for words in context.view.unread}
        for observation in context.view.observations:
            status = context.view.sensory_mark(observation.id)
            mark = context.view.attention_mark(observation.id)
            if status == "displaced" or (mark == "unattended" and status != "committed"):
                if lifecycle.get(observation.id) != "processed":
                    lifecycle[observation.id] = "displaced"
                    context.notes.append(
                        {
                            "what": "displaced",
                            "observation": observation.id,
                            "because": "unprocessed sensory pressure",
                        }
                    )
                continue
            if status == "pending" or observation.id in unread:
                lifecycle[observation.id] = "pending"
                continue
            if observation.id in nodes:
                continue  # Never refill a contracted node from retained audit data.
            if not context.effort.spend(1):
                break
            node = self._node(observation)
            nodes[observation.id] = node
            if mark == "attended" or status in {"attended", "committed", ""}:
                if lifecycle.get(observation.id) != "durable":
                    lifecycle[observation.id] = "processed"
                    context.notes.append(
                        {
                            "what": "promoted",
                            "observation": observation.id,
                            "because": "processed material, not new evidence",
                        }
                    )
        self._link(context, nodes, edges)
        self._repair(context, nodes, edges, repairs)
        self._compress(context, nodes, edges, lifecycle)
        self._account(context)
        context.state.update(pack(context.state))
        context.provided["elastic_memory"] = {
            "nodes": nodes,
            "edges": edges,
            "lifecycle": lifecycle,
            "cognitive_bytes": context.state["cognitive_bytes"],
            "audit_bytes": context.state["audit_bytes"],
            "accounts": accounts,
            "repairs": repairs,
        }

    def close(self) -> None:
        pass

    def _node(self, observation) -> dict:
        text = observation.input.content
        return {
            "id": observation.id,
            "resolution": 1.0,
            "detail": text,
            "unknown": [],
            "step": observation.step,
        }

    def _repair(self, context: StepContext, nodes: dict, edges: dict, repairs: list) -> None:
        for observation in context.view.observations:
            if observation.step != context.step or not observation.input.corrects:
                continue
            for ref in observation.input.corrects:
                target = context.view.retained_ref(ref, observation.id)
                if target not in nodes:
                    continue
                previous = dict(nodes[target])
                # A correction is a distinct episode, never new wording for the old one.
                nodes[target]["corrected_by"] = observation.id
                for edge in edges.values():
                    if target in edge["endpoints"]:
                        edge["status"] = "retracted"
                repairs.append(
                    {
                        "node": target,
                        "before": previous.get("corrected_by"),
                        "after": observation.id,
                        "source": observation.id,
                    }
                )
                context.notes.append(
                    {
                        "what": "repaired",
                        "node": target,
                        "source": observation.id,
                        "because": "later evidence revised the reconstruction",
                    }
                )

    def _link(self, context: StepContext, nodes: dict, edges: dict) -> None:
        field = context.given.get("field")
        if field is None:
            return  # No arbitrary adjacency from observation IDs.
        for relation in field.weighted.values():
            if not context.effort.spend(1):
                break
            first, second = relation["endpoints"]
            if first not in nodes or second not in nodes:
                continue
            exists = edges.get(relation["id"])
            if relation["status"] == "retracted":
                if exists:
                    exists["status"] = "retracted"
                continue
            if relation["status"] != "active" or relation["attraction"] <= 0:
                if exists and exists["status"] == "active":
                    exists["status"] = "dormant"
                continue
            if not exists:
                edges[relation["id"]] = {
                    "id": relation["id"],
                    "endpoints": [first, second],
                    "status": "active",
                    "attraction": relation["attraction"],
                    "repulsion": relation["repulsion"],
                    "payload": relation["source"],
                }
            else:
                if exists["status"] == "retracted":
                    exists["status"] = "dormant"  # Restored testimony may cue it, not expand it.
                exists["attraction"], exists["repulsion"] = (
                    relation["attraction"],
                    relation["repulsion"],
                )

    def _compress(self, context: StepContext, nodes: dict, edges: dict, lifecycle: dict) -> None:
        # Active exceptions are explicit protected evidence, not disposable noise.
        protected = {
            item["source"]
            for item in context.given.get("exceptions", ())
            if item["status"] == "held"
        }
        # Contradictory evidence remains distinct (including the evidence it challenges).
        for belief in context.view.beliefs:
            if belief.status is BeliefStatus.IN_QUESTION or belief.against:
                protected.update(belief.against)
                protected.update(id_ for group in belief.support for id_ in group)
        # Compact wording first; retain identity, provenance and explicit loss. Metadata
        # can itself make a budget infeasible: report that instead of pretending it fits.
        # Regulate the expanded layer according to actual byte headroom. Rest permits
        # additional full-resolution promotion within the same hard target, never
        # expansion from the immutable source.
        sleep = context.given.get("sleep", {})
        durable = (
            int(self._durable * self._sleep_expansion) if sleep.get("asleep") else self._durable
        )
        context.state["expanded_target"] = durable
        expanded = sorted(
            (n for n in nodes.values() if n["resolution"] == 1),
            key=lambda n: (n.get("step", 0), n["id"]),
        )
        for node in expanded:
            if node["id"] in protected:
                continue
            if len(expanded) <= durable and self._bytes(context.state) <= self._budget:
                break
            if not context.effort.spend(1):
                break
            detail = node["detail"]
            node["detail"] = detail[:24]
            node["resolution"] = min(0.3, len(node["detail"]) / max(1, len(detail)))
            node["unknown"] = ["wording beyond retained prefix"] if node["detail"] != detail else []
            lifecycle[node["id"]] = "contracted"
            context.notes.append(
                {"what": "contracted", "node": node["id"], "lost": node["unknown"]}
            )
            # Remove the actual compressed node, not a skipped protected one.
            expanded = [item for item in expanded if item["id"] != node["id"]]
        for edge in sorted(edges.values(), key=lambda item: item["id"]):
            if self._bytes(context.state) <= self._budget or not context.effort.spend(1):
                break
            if edge["status"] != "active":
                continue
            edge["payload"] = ""
            edge["status"] = "dormant"
            context.notes.append({"what": "dormant", "edge": edge["id"]})
        for node in sorted(nodes.values(), key=lambda n: (n.get("step", 0), n["id"])):
            if self._bytes(context.state) <= self._budget or not context.effort.spend(1):
                break
            if not node["detail"] or node["id"] in protected:
                continue
            node["detail"] = ""
            node["resolution"] = 0.0
            node["unknown"] = ["wording unavailable"]
            lifecycle[node["id"]] = "contracted"
            context.notes.append(
                {"what": "contracted", "node": node["id"], "lost": node["unknown"]}
            )

    def _recall(self, context: StepContext, nodes: dict, edges: dict) -> None:
        cues: dict[str, float] = {}
        for recall in context.view.suggested:
            if recall.activation > 0 and not recall.problem:
                cues[recall.record_id] = max(cues.get(recall.record_id, 0.0), recall.activation)
        recovered = []
        reached = dict(cues)
        for edge in edges.values():
            if not context.effort.spend(1):
                break
            cue_hit = edge["id"] in cues
            if edge["status"] == "dormant" and (
                cue_hit or any(endpoint in cues for endpoint in edge["endpoints"])
            ):
                hit = next((id_ for id_ in edge["endpoints"] if id_ in cues), None)
                if hit is None:
                    continue
                other = next(id_ for id_ in edge["endpoints"] if id_ != hit)
                if not context.view.can_rehydrate(other, hit) or context.view.was_corrected(hit):
                    continue
                if not context.effort.spend(1):
                    break
                activation = cues[hit] * edge["attraction"] * (1 - edge["repulsion"]) * 0.5
                if activation <= 0:
                    continue
                context.recalled.append(Recall(other, activation, "elastic-dormant", hit))
                recovered.append(edge["id"])
                reached[other] = max(reached.get(other, 0.0), activation)
                context.notes.append(
                    {
                        "what": "relation-first",
                        "edge": edge["id"],
                        "because": "a cue reached the dormant relation",
                    }
                )
        for cue in sorted(reached, key=lambda id_: (-reached[id_], id_)):
            node = nodes.get(cue)
            if not node or context.view.was_corrected(cue) or not context.effort.spend(1):
                continue
            parts = {
                "observed": [node["detail"]] if node["detail"] else [],
                "inferred": [],
                "gaps": list(node.get("unknown") or []),
                "conflicts": [],
            }
            account = {
                "id": f"a{context.step}:{len(context.state.setdefault('accounts', [])) + 1}",
                "node": cue,
                **parts,
            }
            accounts = context.state["accounts"]
            accounts.append(account)
            if self._bytes(context.state) > self._budget:
                accounts.pop()
                context.notes.append(
                    {
                        "what": "reconstruction deferred",
                        "node": cue,
                        "because": "retained byte budget",
                    }
                )
                continue
            context.notes.append({"what": "reconstructed", **account})
        context.provided["elastic_memory"] = {
            "recovered": recovered,
            "nodes": nodes,
            "edges": edges,
        }

    def _bytes(self, state: dict) -> int:
        # Measure all retained representation and indexes (metrics are not working memory).
        return len(to_line(pack(state)).encode("utf-8"))

    def _account(self, context: StepContext) -> None:
        used = self._bytes(context.state)
        context.state["cognitive_bytes"] = used
        context.state["expanded_count"] = sum(
            n["resolution"] == 1 for n in decode_nodes(context.state).values()
        )
        context.state["budget_bytes"] = self._budget
        context.state["overflow_bytes"] = max(0, used - self._budget)
        # Only visible source wording, not the complete forensic audit; retain old metric
        # name for compatibility and explicitly label its coverage.
        context.state["audit_bytes_scope"] = "visible source wording only"
        context.state["audit_bytes"] = sum(
            len(o.input.content.encode("utf-8")) for o in context.view.observations
        )
        if used > self._budget:
            context.notes.append(
                {
                    "what": "elastic budget exceeded",
                    "retained_bytes": used,
                    "budget": self._budget,
                    "effort_left": context.effort.left,
                    "because": "retained representation exceeds budget; "
                    "identity and lineage preserved",
                }
            )


ELASTIC_MEMORY = ModuleSpec(
    id="memory.elastic",
    version="1.2",
    state_version=3,
    phases=(Phase.RECALL, Phase.MAINTAIN),
    build=ElasticMemory,
    provides=frozenset({"elastic_memory"}),
    uses=frozenset({"attention", "recall", "field", "exceptions", "sleep"}),
    reads=frozenset(
        {RecordType.OBSERVATIONS, RecordType.RECALL, RecordType.MEMORY, RecordType.BELIEFS}
    ),
    settings={
        "bytes": Setting(
            32768, "Elastic representation byte budget, including indexes and residuals"
        ),
        "durable": Setting(20, "How many processed nodes may stay fully expanded"),
        "sleep_expansion": Setting(
            1.5, "Rest-time multiplier of expanded durable places (same byte target)"
        ),
    },
)
