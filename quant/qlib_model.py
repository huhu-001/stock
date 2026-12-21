"""Qlib 方向模型。训练目标为下一交易日收盘高于信号日收盘。"""
import numpy as np
import pandas as pd

from .hot_predict import picks

QLIB_MODEL = "Qlib LightGBM"
DOUBLE = "DoubleEnsemble"
VALID_DAYS = 10
SEED = 42
PARAMS = dict(learning_rate=.04, num_leaves=15, min_data_in_leaf=300, lambda_l2=1.,
              num_threads=4, seed=SEED, deterministic=True, force_col_wise=True, verbosity=-1)


def split_history(train, sample, gap):
    """只用预测前已走出下一交易日收盘的历史。"""
    if sample.empty or train.empty or train.day.max() + gap >= sample.day.min():
        raise ValueError("Qlib 训练与预测之间需要完整的持有期隔离")
    settled = train.dropna(subset=["next_up"])
    days = np.sort(settled.day.unique())
    if len(days) <= VALID_DAYS:
        raise ValueError("Qlib 内部验证历史不足")
    first = days[-VALID_DAYS]
    fit = settled[settled.day < first - gap]
    valid = settled[settled.day >= first]
    if len(fit) < 2 or fit.date.max() >= valid.date.min() or valid.date.max() >= sample.date.min():
        raise ValueError("Qlib 训练、内部验证和预测日期必须有序且互不重叠")
    return fit, valid


def rank_live(sample, scores, count=10):
    """按模型分数取每日前十。不要求当天收涨，也不使用 0.5 绝对分数线。"""
    from .hot_predict import risk_label
    frames = []
    for name, score in scores.items():
        top = picks(sample, score, count=count)
        if top.empty:
            continue
        top["模型"] = name
        top["预测排序分"] = top["score"]
        top["风险"] = [risk_label(row, sample) for _, row in top.iterrows()]
        frames.append(top)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def as_up_probability(score):
    """把模型分数收成上涨概率。LightGBM 二分类本身在 0 到 1；回归分数越界时截到这个区间。"""
    values = pd.to_numeric(pd.Series(score), errors="coerce")
    finite = values[np.isfinite(values)]
    if not finite.empty and (finite.min() < 0 or finite.max() > 1):
        values = values.clip(0, 1)
    return values


def probability_list(sample, scores, count=10):
    """先取平均上涨概率最高的若干只，再按风险、涨跌幅和预测概率等权综合分排列。"""
    from .hot_predict import risk_label, sort_stable
    if sample is None or sample.empty or not scores:
        return pd.DataFrame()
    frame = sample.copy()
    columns = []
    for name, score in scores.items():
        frame[name] = as_up_probability(pd.Series(score).reindex(sample.index)).to_numpy()
        columns.append(name)
    frame["预测概率"] = frame[columns].mean(axis=1)
    frame = frame[np.isfinite(frame["预测概率"])]
    if frame.empty:
        return pd.DataFrame()
    frame = frame.sort_values(["预测概率", "code"], ascending=[False, True]).head(count)
    frame["风险"] = [risk_label(row, sample) for _, row in frame.iterrows()]
    frame = sort_stable(frame, "预测概率")
    frame["排名"] = np.arange(1, len(frame) + 1)
    return frame.reset_index(drop=True)


def beats_pool(report):
    """两个模型在验证和测试里，前五收盘上涨率都要高于全体。"""
    if report is None or len(report) == 0:
        return False
    needed = {("验证", QLIB_MODEL), ("验证", DOUBLE), ("测试", QLIB_MODEL), ("测试", DOUBLE)}
    found = set()
    for _, row in report.iterrows():
        found.add((row["阶段"], row["模型"]))
        selected, base = row["入选收盘上涨%"], row["全体收盘上涨%"]
        if not (np.isfinite(selected) and np.isfinite(base) and selected > base):
            return False
    return needed <= found


def predict(train, sample, factors, experiment_dir, gap):
    import qlib
    from qlib.config import C
    from qlib.contrib.model.double_ensemble import DEnsembleModel
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.workflow import R

    class StableEnsemble(DEnsembleModel):
        def feature_selection(self, df_train, loss_values):
            # Qlib 0.9.7 通过 set 返回列名，需要固定跨进程列顺序。
            return super().feature_selection(df_train, loss_values).sort_values()

    fit, valid = split_history(train, sample, gap)

    def panel(rows, labels):
        features = rows[factors].copy()
        features.index = pd.MultiIndex.from_frame(rows[["date", "code"]],
                                                  names=["datetime", "instrument"])
        targets = pd.DataFrame({"next_close_up": labels}, index=features.index)
        return pd.concat({"feature": features, "label": targets}, axis=1)

    if not C.registered:
        qlib.init()
    frame = pd.concat([panel(fit, fit.next_up.to_numpy()), panel(valid, valid.next_up.to_numpy()),
                       panel(sample, np.nan)]).sort_index()
    dataset = DatasetH(DataHandlerLP.from_df(frame), segments={
        "train": (fit.date.min(), fit.date.max()),
        "valid": (valid.date.min(), valid.date.max()),
        "test": (sample.date.min(), sample.date.max()),
    })
    models = {
        QLIB_MODEL: LGBModel(loss="binary", num_boost_round=80, early_stopping_rounds=0, **PARAMS),
        # Qlib 0.9.7 DoubleEnsemble 的误差曲线只实现 MSE。
        # 对 0/1 事件标签做 MSE 回归，输出仍表示上涨事件分数。
        DOUBLE: StableEnsemble(loss="mse", num_models=3, epochs=80, decay=1.,
                               enable_sr=True, enable_fs=True, **PARAMS),
    }
    uri = experiment_dir.resolve().as_uri()
    target_index = pd.MultiIndex.from_frame(sample[["date", "code"]],
                                           names=["datetime", "instrument"])
    scores = {}
    for name, model in models.items():
        with R.start(experiment_name="hot_predict", uri=uri, recorder_name=f"{name}_{sample.date.min():%Y%m%d}"):
            R.log_params(model=name, train_end=str(fit.date.max().date()),
                         valid_start=str(valid.date.min().date()), valid_end=str(valid.date.max().date()),
                         predict_start=str(sample.date.min().date()), predict_end=str(sample.date.max().date()),
                         target="next_close_above_signal_close", seed=SEED,
                         submodels=getattr(model, "num_models", 1))
            if name == DOUBLE:
                # 上游特征置换与采样使用 NumPy 全局随机数。
                state = np.random.get_state()
                try:
                    np.random.seed(SEED)
                    model.fit(dataset)
                finally:
                    np.random.set_state(state)
            else:
                model.fit(dataset, verbose_eval=0)
            result = model.predict(dataset).reindex(target_index)
            if not np.isfinite(result).all():
                raise ValueError(f"{name} 输出缺少股票或日期")
            scores[name] = pd.Series(result.to_numpy(), index=sample.index)
    return scores
