"""Convert authorized KGK Statement events to private evidence."""

import json

from mcr.records import Claim, Input, SourceRef


def reference(namespace, statement_id):
    return json.dumps([namespace, statement_id], separators=(",", ":"))


def observation(actor, statement, now, *, allowed):
    scope = statement.namespace
    if not allowed(actor, statement):
        raise PermissionError("KGK statement outside listener scope")
    key = reference(scope, statement.id)
    fields = dict(actor=actor, source="kgk", scope=scope, captured_at=now, stays_local=True)
    if statement.status == "active":
        return Input(
            **fields,
            source_id=key,
            happened_at=statement.created_at,
            claims=(Claim(statement.subject_id, statement.relation_id, statement.object_id),),
        )
    if statement.status not in ("retracted", "superseded"):
        raise ValueError("Unknown KGK statement status")
    return Input(
        **fields,
        source_id=key + "#inactive",
        claims=(),
        corrects=(SourceRef("kgk", key),),
        happened_at=statement.retracted_at or now,
    )


def confirmations(actor, required, fetch, *, allowed):
    """Only fresh, matching active statements count. Return failures for host diagnostics."""
    confirmed = []
    errors = {}
    for key in required:
        try:
            scope, ident = json.loads(key)
            record = fetch(scope, ident)
            if (
                (record.namespace, record.id) == (scope, ident)
                and allowed(actor, record)
                and record.status == "active"
            ):
                confirmed.append(key)
            else:
                errors[key] = "inactive, mismatched or outside scope"
        except Exception as error:
            errors[key] = type(error).__name__
    return tuple(confirmed), errors
