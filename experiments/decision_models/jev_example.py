"""Example JEV protocol (requires Python >= 3.14, jev, and TYPESAFE_API_KEY)."""

from __future__ import annotations

from typing import Literal

try:
    import jev
    from pydantic import BaseModel
except ImportError as exc:
    raise SystemExit(
        "This example requires Python >= 3.14, jev, and TYPESAFE_API_KEY.\n"
        "Install with: uv pip install jev"
    ) from exc


class ActionDecision(BaseModel):
    action: Literal["left", "right", "jump", "slide", "nothing"]


@jev.fn
def choose_action(state: str) -> ActionDecision:
    """Choose the best immediate action from a textual game-state summary."""
    # JEV compiles the signature and this docstring into a typed request.
    ...


if __name__ == "__main__":
    state = (
        "speed=medium; lane=center; obstacle=lane-right, close; "
        "coin=lane-left, near; character=running"
    )
    print(choose_action(state))
