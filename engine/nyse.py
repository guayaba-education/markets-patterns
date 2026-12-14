"""NYSE trading calendar (full-day holidays only), computed from the exchange's rules."""
from __future__ import annotations

from datetime import date, timedelta


def _nth_weekday(y: int, m: int, weekday: int, n: int) -> date:
    d = date(y, m, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_weekday(y: int, m: int, weekday: int) -> date:
    d = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(y, month, day)


def _observed(d: date) -> date | None:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def holidays(y: int) -> set[date]:
    h = {
        _nth_weekday(y, 1, 0, 3),            # Martin Luther King Jr. Day
        _nth_weekday(y, 2, 0, 3),            # Washington's Birthday
        _easter(y) - timedelta(days=2),      # Good Friday
        _last_weekday(y, 5, 0),              # Memorial Day
        _nth_weekday(y, 9, 0, 1),            # Labor Day
        _nth_weekday(y, 11, 3, 4),           # Thanksgiving
        _observed(date(y, 7, 4)),            # Independence Day
        _observed(date(y, 12, 25)),          # Christmas
    }
    if y >= 2022:
        h.add(_observed(date(y, 6, 19)))     # Juneteenth
    ny = date(y, 1, 1)
    if ny.weekday() != 5:                     # a Saturday New Year's Day is not observed on the Friday before
        h.add(_observed(ny))
    return h


def is_trading_day(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    return d not in holidays(d.year) and d not in holidays(d.year + 1)
