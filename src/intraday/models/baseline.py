"""C: historical RV in the same past H-minute window, log-transformed."""
from intraday.contracts import Target

def predict(rows: list[Target]) -> list[float]:
    if any(r.baseline_log is None for r in rows):
        raise ValueError("drop rows without a complete past H-minute baseline first")
    return [r.baseline_log for r in rows]
