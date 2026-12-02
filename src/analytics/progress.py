"""目標進捗・過去実績 U 字カーブ基準・必要日次ペース算出ロジック（M-3）。

docs/metrics_and_policy.md の合意仕様:
- 完了済み募集回（recruitment_end <= 基準日 かつ申込実績あり）の経過割合 p 時点の
  累積申込シェアを線形補間し、その中央値 S(p) を【参考基準：過去実績カーブ】とする。
- 達成率比 R = 現在達成率 / S(p) により判定:
  R < 0.90: 遅れ / 0.90 <= R < 0.95: 要注意 / R >= 0.95: 順調
- 外的要因により例年と異なる推移になりうるため、判定は「早期気づきの参考基準」とし、
  残日数・必要日次ペース vs 直近7日平均・予算消化率を並べて総合判断できるデータを返す。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from src.analytics.constants import (
    PACE_DELAY_THRESHOLD,
    PACE_WARNING_THRESHOLD,
    STATUS_ACHIEVED,
    STATUS_DELAYED,
    STATUS_MISSED,
    STATUS_NOT_STARTED,
    STATUS_ON_TRACK,
    STATUS_PRIORITY,
    STATUS_WARNING,
)


@dataclass(frozen=True)
class ReferenceCurveModel:
    """完了済み募集回から構築した標準累積カーブ【参考基準】。"""

    completed_term_ids: tuple[str, ...]
    term_curves: dict[str, tuple[np.ndarray, np.ndarray]]
    uses_linear_fallback: bool

    @property
    def sample_count(self) -> int:
        return len(self.completed_term_ids)

    @property
    def description(self) -> str:
        if self.uses_linear_fallback:
            return "線形ペース基準（完了済み募集回が 0 件のため暫定適用）"
        return f"過去実績 U 字カーブ基準（完了済み {self.sample_count} 回の中央値）"

    def expected_share(self, elapsed_ratio: float) -> float:
        """経過割合 p in [0, 1] に対する標準累積シェア S(p) を返す。"""
        p = float(np.clip(elapsed_ratio, 0.0, 1.0))
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return 1.0
        if self.uses_linear_fallback or not self.term_curves:
            return p

        values = [
            float(np.interp(p, xs, ys))
            for xs, ys in self.term_curves.values()
        ]
        return float(np.median(values))

    def to_summary_dataframe(self, steps: int = 10) -> pd.DataFrame:
        """画面の説明パネル用に 0%〜100% の参考カーブ表を生成する。"""
        ratios = np.linspace(0.0, 1.0, steps + 1)
        rows = []
        for p in ratios:
            if self.uses_linear_fallback or not self.term_curves:
                med = float(p)
                lo = float(p)
                hi = float(p)
            else:
                vals = [float(np.interp(p, xs, ys)) for xs, ys in self.term_curves.values()]
                med = float(np.median(vals))
                lo = float(np.min(vals))
                hi = float(np.max(vals))
            rows.append(
                {
                    "elapsed_ratio": float(p),
                    "median_share": med,
                    "min_share": lo,
                    "max_share": hi,
                    "linear_share": float(p),
                }
            )
        return pd.DataFrame(rows)


def _to_date(val: str | date) -> date:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    return datetime.strptime(str(val), "%Y-%m-%d").date()


def build_reference_curve_model(
    master_df: pd.DataFrame,
    apps_df: pd.DataFrame,
    reference_date: str | date,
) -> ReferenceCurveModel:
    """完了済み募集回（recruitment_end <= 基準日 かつ実績あり）から標準 U 字カーブを構築する。"""
    ref_dt = _to_date(reference_date)
    term_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    completed_ids: list[str] = []

    if master_df.empty or apps_df.empty:
        return ReferenceCurveModel(
            completed_term_ids=(),
            term_curves={},
            uses_linear_fallback=True,
        )

    for term in master_df.itertuples(index=False):
        start_dt = _to_date(term.recruitment_start)
        end_dt = _to_date(term.recruitment_end)
        if end_dt > ref_dt:
            continue

        total_days = (end_dt - start_dt).days + 1
        if total_days <= 0:
            continue

        t_apps = apps_df[
            (apps_df["term_id"] == term.term_id)
            & (apps_df["date"] >= term.recruitment_start)
            & (apps_df["date"] <= term.recruitment_end)
        ]
        if t_apps.empty:
            continue

        daily_sum = t_apps.groupby("date")["applications"].sum().to_dict()
        final_total = float(sum(daily_sum.values()))
        if final_total <= 0:
            continue

        xs = [0.0]
        ys = [0.0]
        cum = 0.0
        for day_idx in range(1, total_days + 1):
            cur_str = (start_dt + timedelta(days=day_idx - 1)).strftime("%Y-%m-%d")
            cum += float(daily_sum.get(cur_str, 0.0))
            xs.append(day_idx / total_days)
            ys.append(cum / final_total)

        term_curves[str(term.term_id)] = (np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))
        completed_ids.append(str(term.term_id))

    if not completed_ids:
        return ReferenceCurveModel(
            completed_term_ids=(),
            term_curves={},
            uses_linear_fallback=True,
        )

    return ReferenceCurveModel(
        completed_term_ids=tuple(sorted(completed_ids)),
        term_curves=term_curves,
        uses_linear_fallback=False,
    )


def classify_pace_status(pace_index: float | None) -> str:
    """進捗ペース指数 R = 達成率 / 参考基準達成率 から判定ステータスを返す。"""
    if pace_index is None:
        return STATUS_NOT_STARTED
    if pace_index < PACE_DELAY_THRESHOLD:
        return STATUS_DELAYED
    if pace_index < PACE_WARNING_THRESHOLD:
        return STATUS_WARNING
    return STATUS_ON_TRACK


def compute_term_progress_table(
    master_df: pd.DataFrame,
    apps_df: pd.DataFrame,
    ads_df: pd.DataFrame,
    reference_date: str | date,
) -> tuple[pd.DataFrame, ReferenceCurveModel]:
    """全募集回の目標進捗・ギャップ・参考基準ペース・必要日次ペース一覧を算出する。"""
    curve_model = build_reference_curve_model(master_df, apps_df, reference_date)
    if master_df.empty:
        return pd.DataFrame(), curve_model

    ref_dt = _to_date(reference_date)
    ref_str = ref_dt.strftime("%Y-%m-%d")
    rows: list[dict[str, object]] = []

    for term in master_df.itertuples(index=False):
        start_dt = _to_date(term.recruitment_start)
        end_dt = _to_date(term.recruitment_end)
        total_days = (end_dt - start_dt).days + 1

        if ref_dt < start_dt:
            term_state = "募集前"
            elapsed_days = 0
            remaining_days = total_days
            elapsed_ratio = 0.0
            eff_end_dt = None
        elif ref_dt <= end_dt:
            term_state = "募集中"
            elapsed_days = (ref_dt - start_dt).days + 1
            remaining_days = max((end_dt - ref_dt).days, 0)
            elapsed_ratio = elapsed_days / total_days
            eff_end_dt = ref_dt
        else:
            term_state = "終了"
            elapsed_days = total_days
            remaining_days = 0
            elapsed_ratio = 1.0
            eff_end_dt = end_dt

        eff_end_str = eff_end_dt.strftime("%Y-%m-%d") if eff_end_dt is not None else ""

        # 申込実績【申込システム実測】
        if eff_end_dt is not None and not apps_df.empty:
            t_apps = apps_df[
                (apps_df["term_id"] == term.term_id)
                & (apps_df["date"] >= term.recruitment_start)
                & (apps_df["date"] <= eff_end_str)
            ]
            actual_apps = int(t_apps["applications"].sum())
        else:
            t_apps = pd.DataFrame(columns=["date", "applications"])
            actual_apps = 0

        target_apps = int(term.target_applications)
        gap_apps = actual_apps - target_apps
        achievement_rate = actual_apps / target_apps if target_apps > 0 else 0.0

        # 直近 7 日平均日次申込数
        recent_7d_avg: float | None = None
        if eff_end_dt is not None and elapsed_days > 0:
            win_start_dt = max(start_dt, eff_end_dt - timedelta(days=6))
            win_days = (eff_end_dt - win_start_dt).days + 1
            win_start_str = win_start_dt.strftime("%Y-%m-%d")
            win_sum = (
                int(t_apps.loc[t_apps["date"] >= win_start_str, "applications"].sum())
                if not t_apps.empty
                else 0
            )
            recent_7d_avg = win_sum / win_days

        # 残期間の必要日次ペース
        required_daily_pace: float | None = None
        if term_state == "募集中" and remaining_days > 0:
            remaining_needed = max(target_apps - actual_apps, 0)
            required_daily_pace = remaining_needed / remaining_days

        # 広告費実績・予算消化率【広告実測】
        if eff_end_dt is not None and not ads_df.empty:
            t_ads = ads_df[
                (ads_df["term_id"] == term.term_id)
                & (ads_df["date"] >= term.recruitment_start)
                & (ads_df["date"] <= eff_end_str)
            ]
            actual_ad_cost = int(t_ads["cost_jpy"].sum())
        else:
            actual_ad_cost = 0

        ad_budget = int(term.ad_budget_jpy)
        budget_utilization = actual_ad_cost / ad_budget if ad_budget > 0 else None

        # 進捗ペース判定
        if term_state == "募集中":
            expected_rate = curve_model.expected_share(elapsed_ratio)
            pace_index = achievement_rate / expected_rate if expected_rate > 0 else None
            status = classify_pace_status(pace_index)
            expected_gap_pt = achievement_rate - expected_rate
        elif term_state == "終了":
            expected_rate = 1.0
            pace_index = achievement_rate
            status = STATUS_ACHIEVED if achievement_rate >= 1.0 else STATUS_MISSED
            expected_gap_pt = achievement_rate - 1.0
        else:
            expected_rate = 0.0
            pace_index = None
            status = STATUS_NOT_STARTED
            expected_gap_pt = None

        rows.append(
            {
                "term_id": str(term.term_id),
                "course_id": str(term.course_id),
                "course_name": str(term.course_name),
                "term_name": str(term.term_name),
                "landing_page": str(term.landing_page),
                "term_state": term_state,
                "status": status,
                "status_priority": STATUS_PRIORITY[status],
                "recruitment_start": str(term.recruitment_start),
                "recruitment_end": str(term.recruitment_end),
                "reference_date": ref_str,
                "total_days": total_days,
                "elapsed_days": elapsed_days,
                "remaining_days": remaining_days,
                "elapsed_ratio": elapsed_ratio,
                "target_applications": target_apps,
                "actual_applications": actual_apps,
                "gap_applications": gap_apps,
                "achievement_rate": achievement_rate,
                "expected_achievement_rate": expected_rate,
                "expected_gap_pt": expected_gap_pt,
                "pace_index": pace_index,
                "required_daily_pace": required_daily_pace,
                "recent_7d_avg": recent_7d_avg,
                "ad_budget_jpy": ad_budget,
                "actual_ad_cost_jpy": actual_ad_cost,
                "budget_utilization": budget_utilization,
            }
        )

    result = pd.DataFrame(rows)
    result["_sort_pace"] = result["pace_index"].fillna(999.0)
    result = (
        result.sort_values(
            by=["status_priority", "_sort_pace", "term_id"],
            ascending=[True, True, True],
        )
        .drop(columns=["_sort_pace"])
        .reset_index(drop=True)
    )
    return result, curve_model
