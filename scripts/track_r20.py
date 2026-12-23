"""Independent research watchlist from a saved close report."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def select_one(frame):
    fields = ["date", "code", "name", "r20"]
    rows = frame[fields].copy()
    rows["原榜位置"] = range(1, len(rows) + 1)
    rows["r20"] = pd.to_numeric(rows.r20, errors="coerce")
    if len(rows) != 10 or rows.code.nunique() != 10 or not np.isfinite(rows.r20).all():
        return rows.head(0)
    return rows.nlargest(1, "r20", keep="first")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="20日涨幅实验观察，未经独立验证")
    parser.add_argument("day", help="信号日 YYYYMMDD")
    day = datetime.strptime(parser.parse_args().day, "%Y%m%d")
    source = Path("output/hot_predict") / f"其他条件合并前十_{day:%Y%m%d}.csv"
    frame = pd.read_csv(source, dtype={"code": str})
    if not pd.to_datetime(frame.date).eq(day).all():
        raise ValueError("信号日不一致")
    target = Path("output/research") / f"实验观察_{day:%Y%m%d}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    select_one(frame).to_csv(target, index=False, encoding="utf-8-sig")
    print(target)
