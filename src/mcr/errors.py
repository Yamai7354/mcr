"""Errors a host can expect from MCR."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Problem:
    """One thing wrong with a profile, and where."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


class ProfileError(Exception):
    """A profile cannot be used. Lists every problem found, and nothing was started."""

    def __init__(self, source: str, problems: Iterable[Problem]) -> None:
        self.source = source
        self.problems = tuple(problems)
        lines = [f'Profile "{source}" cannot start.']
        lines += [f"  {problem}" for problem in self.problems]
        lines.append("Nothing was started.")
        super().__init__("\n".join(lines))


class ModuleStartError(Exception):
    """A module failed while being built. Modules built before it have been closed."""

    def __init__(self, instance_id: str, module_id: str) -> None:
        self.instance_id = instance_id
        self.module_id = module_id
        super().__init__(f'Instance "{instance_id}": module {module_id} failed to start.')


class StepError(Exception):
    """A module raised during a step. The step was aborted and is not counted."""

    def __init__(self, instance_id: str, step: int, module_id: str) -> None:
        self.instance_id = instance_id
        self.step = step
        self.module_id = module_id
        super().__init__(f'Instance "{instance_id}": step {step} aborted by module {module_id}.')
