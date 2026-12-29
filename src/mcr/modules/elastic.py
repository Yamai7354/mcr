"""Reserve part of the next opportunity for maintenance when earlier work borrowed it."""

from mcr.contracts import ModuleSpec, Phase, Setting


class Elastic:
    def __init__(self, setup):
        self.share = setup.settings["maintenance_share"]
        if not 0 < self.share < 1:
            raise ValueError("maintenance_share must be between zero and one")

    def run(self, c):
        # Intake and corrections have already run outside this pool.
        total = c.effort.limit
        due = c.state.get("backlog", 0)
        base = int(total * self.share)
        repayment = min(due, max(0, total - base - c.effort.used))
        # Once in debt, protect both the regular share and repayment.
        if due:
            c.effort.limit = max(c.effort.used, total - base - repayment)
        c.provided["allocation"] = (total, base, repayment)

    def close(self):
        pass


ELASTIC = ModuleSpec(
    "resources.elastic",
    "1.0",
    (Phase.PERCEIVE,),
    Elastic,
    provides=frozenset({"allocation"}),
    settings={"maintenance_share": Setting(0.25, "Fraction of effort allotted to maintenance")},
)
