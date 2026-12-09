"""Base for parts that run at their own rate, and a delay line."""


class Module:
    def __init__(self, rate_hz: float) -> None:
        self.rate_hz = rate_hz
        self._next_update_s = 0.0

    def due(self, t: float) -> bool:
        """True when an update is due at t; schedules the next."""
        if t + 1e-9 < self._next_update_s:
            return False
        self._next_update_s += 1.0 / self.rate_hz
        return True


class Delayed:
    """A value as it was delay_s ago."""

    def __init__(self, delay_s: float, initial=False) -> None:
        self._delay_s = delay_s
        self._initial = initial
        self._seen: list[tuple[float, object]] = []

    def update(self, t: float, value):
        self._seen.append((t, value))
        out = self._initial
        while self._seen and self._seen[0][0] <= t - self._delay_s + 1e-9:
            out = self._initial = self._seen.pop(0)[1]
        return out
