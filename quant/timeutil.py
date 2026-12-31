"""A股交易时间工具（北京时间）。内置 2025–2027 年 A 股法定休市日。"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

try:
    from zoneinfo import ZoneInfo
    CN_TZ = ZoneInfo("Asia/Shanghai")
except Exception:  # noqa: BLE001  (极老的 Python 环境)
    from datetime import timezone
    CN_TZ = timezone(timedelta(hours=8))

SESSIONS = [(time(9, 30), time(11, 30)), (time(13, 0), time(15, 0))]

# A 股沪深交易所法定休市日（不含周末），每年休市安排公布后可补充。
CN_HOLIDAYS: frozenset[date] = frozenset({
    # 2025
    date(2025, 1, 1),
    date(2025, 1, 28), date(2025, 1, 29), date(2025, 1, 30), date(2025, 1, 31),
    date(2025, 2, 3), date(2025, 2, 4),
    date(2025, 4, 4),
    date(2025, 5, 1), date(2025, 5, 2), date(2025, 5, 5),
    date(2025, 6, 2),
    date(2025, 10, 1), date(2025, 10, 2), date(2025, 10, 3), date(2025, 10, 6),
    date(2025, 10, 7), date(2025, 10, 8),
    # 2026
    date(2026, 1, 1), date(2026, 1, 2),
    date(2026, 2, 16), date(2026, 2, 17), date(2026, 2, 18), date(2026, 2, 19),
    date(2026, 2, 20), date(2026, 2, 23),
    date(2026, 4, 6),
    date(2026, 5, 1), date(2026, 5, 4), date(2026, 5, 5),
    date(2026, 6, 19),
    date(2026, 9, 25),
    date(2026, 10, 1), date(2026, 10, 2), date(2026, 10, 5), date(2026, 10, 6),
    date(2026, 10, 7),
    # 2027
    date(2027, 1, 1),
    date(2027, 2, 5), date(2027, 2, 8), date(2027, 2, 9), date(2027, 2, 10),
    date(2027, 2, 11), date(2027, 2, 12),
    date(2027, 4, 5),
    date(2027, 5, 3), date(2027, 5, 4), date(2027, 5, 5),
    date(2027, 6, 9),
    date(2027, 9, 15),
    date(2027, 10, 1), date(2027, 10, 4), date(2027, 10, 5), date(2027, 10, 6),
    date(2027, 10, 7),
})


def now_cn() -> datetime:
    return datetime.now(CN_TZ)


def _as_date(dt: date | datetime) -> date:
    return dt.date() if isinstance(dt, datetime) else dt


def is_trading_day(dt: date | datetime) -> bool:
    d = _as_date(dt)
    return d.weekday() < 5 and d not in CN_HOLIDAYS


def next_trading_day(day: date | datetime, steps: int = 1) -> date:
    """从指定日期向后推进 steps 个 A 股交易日（跳过周末与法定休市日）。"""
    if steps < 1:
        raise ValueError("steps 必须为正整数")
    cur = _as_date(day)
    moved = 0
    while moved < steps:
        cur += timedelta(days=1)
        if is_trading_day(cur):
            moved += 1
    return cur


def is_trading_time(dt: datetime | None = None) -> bool:
    dt = dt or now_cn()
    if not is_trading_day(dt):
        return False
    t = dt.time()
    return any(s <= t <= e for s, e in SESSIONS)


def last_close_time(dt: datetime | None = None) -> datetime:
    """最近一次收盘（15:00）时间点，用于判断日线缓存是否过期。"""
    dt = dt or now_cn()
    d = dt
    if not (is_trading_day(d) and d.time() >= time(15, 5)):
        d = d - timedelta(days=1)
        while not is_trading_day(d):
            d -= timedelta(days=1)
    return d.replace(hour=15, minute=5, second=0, microsecond=0)


def seconds_to_next_session(dt: datetime | None = None) -> float:
    dt = dt or now_cn()
    for add in range(0, 8):
        day = dt + timedelta(days=add)
        if not is_trading_day(day):
            continue
        for s, _ in SESSIONS:
            start = day.replace(hour=s.hour, minute=s.minute, second=0, microsecond=0)
            if start > dt:
                return (start - dt).total_seconds()
    return 3600.0
