"""Minimal executable contracts; full panel schema is in docs/CONTRACTS.md."""
from dataclasses import dataclass
from datetime import datetime

@dataclass(frozen=True)
class MinuteBar:
    asset: str
    timestamp: datetime
    close: float

@dataclass(frozen=True)
class Target:
    asset: str
    timestamp: datetime
    horizon: int
    rv: float
    y_log: float
    target_end: datetime
    baseline_log: float | None
