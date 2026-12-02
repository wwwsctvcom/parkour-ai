# JEV notes

JEV is TypeSafe's System One decision model. The Python package is a decorator that
compiles a typed function into a request against the TypeSafe API:

```python
import jev
from typing import Literal
from pydantic import BaseModel

class ActionDecision(BaseModel):
    action: Literal["left", "right", "jump", "slide", "nothing"]

@jev.fn
def choose_action(state: str) -> ActionDecision:
    """Choose the best immediate action from the supplied game-state summary."""
```

It requires:

- Python **>= 3.14** (the project currently runs 3.12);
- a `TYPESAFE_API_KEY` from `console.typesafe.ai`;
- network access for every decision.

It does **not** accept raw screenshots; `state` is text. For PARKOUR AI you would need a
visual state extractor first, for example:

```text
speed=medium; lane=1; nearest_obstacle=lane2, medium; coins=lane3, near; ...
```

That two-stage design adds vision latency and API round-trip latency. It is not suitable
for the existing 25 Hz/40 ms control loop. It could be tested as a slow strategic layer
or as an offline judge, but Laya is the more practical local experiment.

`jev_example.py` is a runnable example for a Python 3.14 environment with `jev` installed.
It is intentionally not wired into the main package or UI.
