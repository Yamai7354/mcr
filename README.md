# Modular Cognitive Runtime (MCR)

MCR is an experimental, standalone cognitive architecture. It studies how interacting mechanisms can produce adaptive behavior in isolated computational individuals.

## Architecture

- Perception, attention, and input pressure
- Working memory, latent relationships, and reconstructive recall
- Incremental learning, identity, and thought formation
- Reflection, motivation, regulation, and sleep-like resource allocation
- Configurable modules, state snapshots, and deterministic replay

A host provides observations, advances world time, and receives decisions and proposals. The runtime does not execute real-world actions itself. The deterministic core needs neither a network connection nor a language model.

## Quick start

Python 3.11 or newer; uv is optional.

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

The plain, remembering, and perceiving profiles can run without a model server. Model-enabled examples require a separately configured service.

## Source layout

- `src/mcr/` - runtime, contracts, state, services, and mechanisms
- `examples/` - example module configurations
- `tests/` - offline validation and regression tests

MCR is a research prototype, not a validated model of human cognition. This edition is a standalone source snapshot. Historical evaluation artifacts are not included.
