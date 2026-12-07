"""A simple ring-buffer Replay Buffer, commonly used in reinforcement learning.

Stores the most recent `capacity` experiences and lets you sample random
mini-batches for training. When full, the oldest experience is overwritten.
"""

from __future__ import annotations

import random
from typing import Any, NamedTuple


class Transition(NamedTuple):
    state: Any
    action: Any
    reward: float
    next_state: Any
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int | None = None):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._data: list[Transition | None] = [None] * capacity
        self._next = 0   # index where the next item will be written
        self._size = 0   # number of valid items
        self._rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done) -> None:
        """Add a transition, overwriting the oldest one if full. O(1)."""
        self._data[self._next] = Transition(state, action, reward, next_state, done)
        self._next = (self._next + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> list[Transition]:
        """Return `batch_size` distinct random transitions."""
        if batch_size > self._size:
            raise ValueError(f"batch_size {batch_size} > buffer size {self._size}")
        idx = self._rng.sample(range(self._size), batch_size)
        return [self._data[i] for i in idx]

    def sample_columns(self, batch_size: int) -> tuple[list, ...]:
        """Sample and return (states, actions, rewards, next_states, dones)."""
        return tuple(map(list, zip(*self.sample(batch_size))))

    def __len__(self) -> int:
        return self._size

    def __repr__(self) -> str:
        return f"ReplayBuffer(size={self._size}/{self.capacity})"


if __name__ == "__main__":
    buf = ReplayBuffer(capacity=5, seed=0)
    for t in range(8):  # 8 pushes into capacity 5 -> oldest 3 overwritten
        buf.push(state=t, action=t % 2, reward=float(t), next_state=t + 1, done=(t == 7))

    print(buf)
    assert len(buf) == 5
    assert {tr.state for tr in buf._data} == {3, 4, 5, 6, 7}

    states, actions, rewards, next_states, dones = buf.sample_columns(3)
    print("sampled states:", states)
    print("sampled rewards:", rewards)
    print("All checks passed.")
