"""C: shared timestamp split; fit transforms and tune only inside training."""
from datetime import datetime, timedelta
from intraday.contracts import Target

def split_before(rows: list[Target], validation_start: datetime,
                 validation_end: datetime, gap_minutes: int):
    """Half-open validation window; exclude targets reaching its end.

    Gap measured on timestamps, not row counts (all assets use same bounds).
    Training labels must end strictly before validation begins.
    """
    if validation_start >= validation_end or gap_minutes < 0:
        raise ValueError("invalid time boundaries/gap")
    if rows and gap_minutes < max(r.horizon for r in rows):
        raise ValueError("gap must be at least H")
    cutoff = validation_start-timedelta(minutes=gap_minutes)
    train = [r for r in rows if r.timestamp < cutoff and r.target_end < validation_start]
    valid = [r for r in rows if validation_start <= r.timestamp < validation_end
             and r.target_end < validation_end]
    if not train or not valid:
        raise ValueError("empty train/validation; check coverage")
    return train, valid
