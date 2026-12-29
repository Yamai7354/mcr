# Modular Cognitive Runtime (MCR)

MCR is an experimental, standalone cognitive architecture for studying how interacting mechanisms produce individual, adaptive behavior. A host steps one or more isolated minds. The runtime neither executes real-world actions nor requires a language model or network for its deterministic core.

## Research focus

- Perception and resource pressure
- Working and long-term memory, latent relationships, and reconstructive recall
- Incremental learning, identity, and thought formation
- Reflection, motivation, regulation, and sleep-like resource allocation

Mechanisms are independently configurable where their dependencies permit. Traces, state snapshots, and deterministic replay support inspection and controlled comparisons.

## Try it

Requires Python 3.11+ and optionally uv.

```sh
uv sync
uv run mcr check examples/plain.toml
uv run pytest
```

```python
from datetime import UTC, datetime
from mcr import BUILT_IN, Instance, load_profile, resolve

resolved = resolve(load_profile("examples/plain.toml"), BUILT_IN)
with Instance(resolved) as instance:
    print(instance.step(datetime.now(UTC)))
```

The plain, remembering, and perceiving profiles can run without an external model. Model-enabled profiles require user-configured services; an example environment file provides variable names without credentials.

## Documentation

- [Implemented architecture and module maps](.maps/implemented/INDEX.md)
- [Core](docs/core.md)
- [Memory](docs/memory.md)
- [Cognition](docs/cognition.md)
- [Identity](docs/identity.md)
- [Modules](docs/modules.md)
- [Historical Phase 3 results and limitations](docs/phase-3-results.md)
- [Phase 4 repair status and remaining limitations](docs/phase-4-repair-progress.md)

## Status

Research prototype, not a validated model of human cognition. Phase 3 measurements refer to historical pinned versions and do not certify the current Phase 4 implementation. In particular, the equal-input plain-text benchmark showed the older full MCR arm at 15/20 versus 20/20 for both baselines.

This distribution contains the runtime, example profiles, offline runtime tests, and selected technical documentation. Private project notes, raw traces, historic experiment runners/locks, and machine-specific configuration are not distributed. Historical pilot tests dependent on those omitted frozen artifacts are not part of this distribution.

