"""経過日数揃え・経過割合補間・最大悪化区間（変化点）検出ロジック。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.term_comparison.models import LargestSwingFact, TermElapsedSeries


def _build_aligned_by_day(
    cur: TermElapsedSeries,
    prev: TermElapsedSeries,
) -> pd.DataFrame:
    """経過日数（Day 1..max_day）を揃えた比較用 DataFrame を構築する。"""
    max_day = max(cur.elapsed_days, prev.elapsed_days)
    if max_day <= 0:
        return pd.DataFrame(
            columns=[
                "day",
                "cur_date",
                "prev_date",
                "cur_cum_apps",
                "prev_cum_apps",
                "diff_cum_apps",
                "cur_ach",
                "prev_ach",
                "diff_ach_pt",
                "cur_cum_sessions",
                "prev_cum_sessions",
                "diff_cum_sessions",
                "cur_cum_ad_cost",
                "prev_cum_ad_cost",
                "diff_cum_ad_cost",
                "cur_ad_missing",
                "prev_ad_missing",
            ]
        )

    base = pd.DataFrame({"day": list(range(1, max_day + 1))})
    cols = [
        "day",
        "date",
        "cum_apps",
        "achievement_rate",
        "cum_sessions",
        "cum_ad_cost",
        "ad_missing",
    ]
    cur_part = cur.daily_df[cols].rename(
        columns={
            "date": "cur_date",
            "cum_apps": "cur_cum_apps",
            "achievement_rate": "cur_ach",
            "cum_sessions": "cur_cum_sessions",
            "cum_ad_cost": "cur_cum_ad_cost",
            "ad_missing": "cur_ad_missing",
        }
    )
    prev_part = prev.daily_df[cols].rename(
        columns={
            "date": "prev_date",
            "cum_apps": "prev_cum_apps",
            "achievement_rate": "prev_ach",
            "cum_sessions": "prev_cum_sessions",
            "cum_ad_cost": "prev_cum_ad_cost",
            "ad_missing": "prev_ad_missing",
        }
    )
    merged = base.merge(cur_part, on="day", how="left").merge(prev_part, on="day", how="left")
    merged["cur_ad_missing"] = merged["cur_ad_missing"].astype("boolean").fillna(False).astype(bool)
    merged["prev_ad_missing"] = merged["prev_ad_missing"].astype("boolean").fillna(False).astype(bool)
    merged["diff_cum_apps"] = merged["cur_cum_apps"] - merged["prev_cum_apps"]
    merged["diff_ach_pt"] = merged["cur_ach"] - merged["prev_ach"]
    merged["diff_cum_sessions"] = merged["cur_cum_sessions"] - merged["prev_cum_sessions"]
    merged["diff_cum_ad_cost"] = merged["cur_cum_ad_cost"] - merged["prev_cum_ad_cost"]
    return merged


def _dedup_sorted_ratios(raw_ratios: list[float], tol: float = 1e-12) -> np.ndarray:
    """昇順ソートし、浮動小数点誤差（tol 以内）の重複点のみ除去する（未丸め精密点を保持）。"""
    ordered = sorted(float(r) for r in raw_ratios if 0.0 <= float(r) <= 1.0)
    deduped: list[float] = []
    for r in ordered:
        if not deduped or abs(r - deduped[-1]) > tol:
            deduped.append(r)
    return np.asarray(deduped, dtype=float)


def _interp_metric_on_ratios(
    series: TermElapsedSeries,
    col: str,
    ratios: np.ndarray,
) -> np.ndarray:
    """連続して取得済みの暦日区間のみ線形補間する（欠損区間は跨がず NaN を維持、全欠損は NaN）。"""
    out = np.full(len(ratios), np.nan, dtype=float)
    if series.daily_df.empty or series.elapsed_days <= 0 or series.total_days <= 0:
        return out

    val_by_day: dict[int, float | None] = {}
    has_any_valid = False
    for r in series.daily_df[["day", col]].itertuples(index=False):
        d_int = int(r[0])
        v = r[1]
        if pd.notna(v):
            val_by_day[d_int] = float(v)
            has_any_valid = True
        else:
            val_by_day[d_int] = None

    if not has_any_valid:
        return out

    total_days = series.total_days
    max_day = series.elapsed_days
    tol = 1e-12

    for i, p in enumerate(ratios):
        pf = float(p)
        if pf <= tol:
            out[i] = 0.0
            continue

        exact_day_float = pf * total_days
        if exact_day_float > max_day + tol:
            continue

        nearest_day = int(round(exact_day_float))
        if 1 <= nearest_day <= max_day and abs(exact_day_float - nearest_day) <= 1e-9:
            v_exact = val_by_day.get(nearest_day)
            if v_exact is not None:
                out[i] = v_exact
            continue

        d_lo = int(np.floor(exact_day_float))
        d_hi = int(np.ceil(exact_day_float))
        if d_hi > max_day:
            continue

        v_lo: float | None = 0.0 if d_lo == 0 else val_by_day.get(d_lo)
        v_hi: float | None = val_by_day.get(d_hi)
        if v_lo is None or v_hi is None:
            continue

        r_lo = d_lo / total_days
        r_hi = d_hi / total_days
        frac = (pf - r_lo) / (r_hi - r_lo)
        out[i] = v_lo + (v_hi - v_lo) * frac

    return out


def _build_aligned_by_ratio(
    cur: TermElapsedSeries,
    prev: TermElapsedSeries,
    steps: int = 50,
) -> pd.DataFrame:
    """経過割合（0%〜100%）を揃えた比較用 DataFrame を構築する。"""
    raw_grid = np.linspace(0.0, 1.0, steps + 1).tolist()
    if 0.0 < cur.elapsed_ratio < 1.0:
        raw_grid.append(cur.elapsed_ratio)
    if 0.0 < prev.elapsed_ratio < 1.0:
        raw_grid.append(prev.elapsed_ratio)
    ratios = _dedup_sorted_ratios(raw_grid)

    cur_apps = _interp_metric_on_ratios(cur, "cum_apps", ratios)
    prev_apps = _interp_metric_on_ratios(prev, "cum_apps", ratios)
    cur_ach = _interp_metric_on_ratios(cur, "achievement_rate", ratios)
    prev_ach = _interp_metric_on_ratios(prev, "achievement_rate", ratios)
    cur_sess = _interp_metric_on_ratios(cur, "cum_sessions", ratios)
    prev_sess = _interp_metric_on_ratios(prev, "cum_sessions", ratios)
    cur_cost = _interp_metric_on_ratios(cur, "cum_ad_cost", ratios)
    prev_cost = _interp_metric_on_ratios(prev, "cum_ad_cost", ratios)

    return pd.DataFrame(
        {
            "elapsed_ratio": ratios,
            "ratio_pct": ratios * 100.0,
            "cur_cum_apps": cur_apps,
            "prev_cum_apps": prev_apps,
            "diff_cum_apps": cur_apps - prev_apps,
            "cur_ach": cur_ach,
            "prev_ach": prev_ach,
            "diff_ach_pt": cur_ach - prev_ach,
            "cur_cum_sessions": cur_sess,
            "prev_cum_sessions": prev_sess,
            "diff_cum_sessions": cur_sess - prev_sess,
            "cur_cum_ad_cost": cur_cost,
            "prev_cum_ad_cost": prev_cost,
            "diff_cum_ad_cost": cur_cost - prev_cost,
        }
    )


def find_largest_diff_drop_window(
    aligned_by_day_df: pd.DataFrame,
    window_days: int = 5,
    exclude_last_days_if_length_diff: int = 0,
) -> LargestSwingFact:
    """共通期間内で累積申込差（今期 − 前回）が最も大きく悪化した連続 window_days 日間を特定する。

    募集日数が異なる場合、片方の締切最終日ラッシュによる見かけの段差を誤検出しないよう、
    exclude_last_days_if_length_diff で終端の比較外れ日数を除外できる。
    """
    if aligned_by_day_df.empty or window_days <= 0:
        return LargestSwingFact(available=False, window_days=window_days)

    valid = aligned_by_day_df[aligned_by_day_df["diff_cum_apps"].notna()].copy()
    if exclude_last_days_if_length_diff > 0 and len(valid) > exclude_last_days_if_length_diff:
        max_valid_day = int(valid["day"].max()) - exclude_last_days_if_length_diff
        valid = valid[valid["day"] <= max_valid_day].copy()

    if len(valid) < window_days:
        return LargestSwingFact(available=False, window_days=window_days)

    day_map = {
        int(r.day): (float(r.diff_cum_apps), str(r.cur_date) if pd.notna(r.cur_date) else None)
        for r in valid.itertuples(index=False)
    }
    days_sorted = sorted(day_map.keys())

    best_delta: float | None = None
    best_tuple: tuple[int, int, str | None, str | None, int, int] | None = None

    for end_day in days_sorted:
        start_day = end_day - window_days + 1
        if start_day < 1:
            continue
        if not all(d in day_map for d in range(start_day, end_day + 1)):
            continue
        prev_day = start_day - 1
        if prev_day == 0:
            before_val = 0.0
        elif prev_day in day_map:
            before_val = day_map[prev_day][0]
        else:
            continue
        after_val = day_map[end_day][0]
        delta = after_val - before_val
        if best_delta is None or delta < best_delta:
            best_delta = delta
            best_tuple = (
                start_day,
                end_day,
                day_map[start_day][1],
                day_map[end_day][1],
                int(round(before_val)),
                int(round(after_val)),
            )

    if best_delta is None or best_tuple is None:
        return LargestSwingFact(available=False, window_days=window_days)

    s_day, e_day, s_date, e_date, b_val, a_val = best_tuple
    return LargestSwingFact(
        available=True,
        start_day=s_day,
        end_day=e_day,
        start_date_cur=s_date,
        end_date_cur=e_date,
        delta_diff_apps=int(round(best_delta)),
        diff_before=b_val,
        diff_after=a_val,
        window_days=window_days,
    )
