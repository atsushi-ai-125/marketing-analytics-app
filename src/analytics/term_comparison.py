"""前回の募集回との比較（R-3）集計・経過揃え・変化点・他講座参考カーブロジック。

合意仕様（2026-12-06 設計確定）:
- 3 層ストーリー:
  1. 勝敗と全体像: 同経過時点（および募集日数差がある終了回の最終実績）で実申込数・達成率・セッション・全体 CVR・広告費を比較
  2. 変化点: 経過日数（デフォルト）⇔ 経過割合（切替）の累積カーブ＋「累積差（今期 − 前回）」で開始曜日ズレを避けつつ急変区間を特定
  3. 要因の一次切り分け: 既存合意 4 指標（実申込・セッション・全体実申込 CVR・広告費/予算消化率）で集客量・転換効率・コストを並置
- 欠損日・未取得日の誠実な処理（AGENTS.md ルール 4・9）:
  - 申込・GA4・広告の欠損日は 0 補完せず NaN 保持・欠損日数を明示
  - 全体実申込 CVR は申込と GA4 の共通日のみで算出（M-2 / R-1 と完全一致）
  - 同一 LP の他募集回と期間重複する GA4 日は除外して帰属混入を防止
- 前回回が存在しない講座（例: C-2026 / D-2026A / E-2027S）:
  - 同一講座の前回回が無いことを明示したうえで、完了済み他講座の中央達成率カーブ＋最小〜最大レンジ【参考値：他講座】を
    経過割合揃え（達成率のみ、実申込数比較は行わない）で算出する。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from src.analytics.channel_metrics import safe_div
from src.analytics.constants import (
    PAID_CHANNELS,
    STATUS_DELAYED,
    STATUS_ON_TRACK,
    STATUS_WARNING,
)
from src.analytics.progress import ReferenceCurveModel, classify_pace_status


def _to_date(val: str | date) -> date:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    return datetime.strptime(str(val), "%Y-%m-%d").date()


# =============================================================================
# 比較対象回の選定ロジック
# =============================================================================


def list_previous_terms(master_df: pd.DataFrame, term_id: str) -> pd.DataFrame:
    """同一講座（course_id）における対象回より前の募集回を新しい順で返す。"""
    if master_df.empty or "term_id" not in master_df.columns:
        return pd.DataFrame(columns=master_df.columns)
    target_rows = master_df[master_df["term_id"] == term_id]
    if target_rows.empty:
        return pd.DataFrame(columns=master_df.columns)
    target = target_rows.iloc[0]
    course_id = str(target["course_id"])
    target_start = str(target["recruitment_start"])

    candidates = master_df[
        (master_df["course_id"] == course_id)
        & (master_df["term_id"] != term_id)
        & (master_df["recruitment_start"] < target_start)
    ]
    if candidates.empty:
        return pd.DataFrame(columns=master_df.columns)
    return candidates.sort_values(
        by=["recruitment_start", "recruitment_end", "term_id"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def pick_default_comparison_term_id(master_df: pd.DataFrame) -> str | None:
    """初回表示時（他画面からの引き継ぎなし）に優先選択する募集回 ID を返す。

    同一講座の前回回が存在する募集回のうち recruitment_start が最新のものを優先し、
    該当が無い場合は master_df の先頭を返す。
    """
    if master_df.empty or "term_id" not in master_df.columns:
        return None
    ordered = master_df.sort_values(
        by=["recruitment_start", "term_id"],
        ascending=[False, True],
    ).reset_index(drop=True)
    for r in ordered.itertuples(index=False):
        tid = str(r.term_id)
        if not list_previous_terms(master_df, tid).empty:
            return tid
    return str(ordered.iloc[0]["term_id"])


# =============================================================================
# データクラス
# =============================================================================


@dataclass(frozen=True)
class TermElapsedSeries:
    """単一募集回の経過日次データと品質・メタ情報。"""

    term_id: str
    course_id: str
    course_name: str
    term_name: str
    landing_page: str
    recruitment_start: str
    recruitment_end: str
    term_state: str  # "募集前" | "募集中" | "終了"
    total_days: int
    elapsed_days: int
    remaining_days: int
    elapsed_ratio: float
    target_applications: int
    ad_budget_jpy: int
    apps_no_data: bool
    apps_missing_days: int
    ga4_no_data: bool
    ga4_missing_days: int
    excluded_overlap_days: int
    ad_cost_is_missing: bool
    ad_missing_days: int
    ad_missing_day_numbers: tuple[int, ...]
    daily_df: pd.DataFrame  # columns: day, date, elapsed_ratio, daily_apps, cum_apps, achievement_rate, daily_sessions, cum_sessions, daily_ad_cost, cum_ad_cost, ad_missing, has_apps, has_ga4


@dataclass(frozen=True)
class PointSnapshot:
    """単一時点（Day N または最終日）における 1 募集回の実績スナップショット。"""

    day: int
    date: str | None
    elapsed_ratio: float
    cum_apps: int | None
    achievement_rate: float | None
    cum_sessions: int | None
    overall_actual_cvr: float | None  # 申込×GA4 共通日ベース
    cvr_common_days: int
    cum_ad_cost: int | None
    budget_utilization: float | None
    apps_missing_days: int
    ga4_missing_days: int
    ad_missing_days: int
    ad_cost_is_missing: bool


@dataclass(frozen=True)
class ComparisonSnapshotPair:
    """同経過時点または最終時点の今期 vs 前回スナップショット差分。"""

    label: str
    cur: PointSnapshot
    prev: PointSnapshot
    diff_apps: int | None
    apps_change_rate: float | None
    diff_achievement_pt: float | None
    diff_sessions: int | None
    sessions_change_rate: float | None
    diff_cvr_pt: float | None
    diff_ad_cost: int | None
    ad_cost_change_rate: float | None
    diff_budget_util_pt: float | None


@dataclass(frozen=True)
class LargestSwingFact:
    """共通期間内で累積申込差（今期 − 前回）が最も大きく悪化／改善した連続区間の事実。"""

    available: bool
    start_day: int | None = None
    end_day: int | None = None
    start_date_cur: str | None = None
    end_date_cur: str | None = None
    delta_diff_apps: int | None = None  # 期間中の (今期−前回) 変化量（負なら差が開いた）
    diff_before: int | None = None
    diff_after: int | None = None
    window_days: int = 5


@dataclass(frozen=True)
class CrossCourseReferenceResult:
    """前回回なし講座向け：完了済み他講座の標準進捗カーブ S(p) 比較【参考値：他講座】。

    他講座の各募集回は「最終実申込数＝100%」として正規化した時間配分シェアの中央値・レンジを算出する
    （画面 1 の目標進捗一覧と同一基準であり、他講座の目標設定の甘辛さに左右されない）。
    """

    available: bool
    reference_term_ids: tuple[str, ...]
    excluded_self: bool
    cur_elapsed_ratio: float
    cur_achievement_rate: float | None
    ref_median_rate: float | None
    ref_min_rate: float | None
    ref_max_rate: float | None
    diff_from_median_pt: float | None
    early_day10_ach: float | None
    early_day10_ref: float | None
    cur_snapshot: PointSnapshot | None
    curve_df: pd.DataFrame  # ratio_pct, ref_median, ref_min, ref_max, cur_ach, diff_pt
    excluded_same_course_term_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TermComparisonResult:
    """R-3 前回募集比較の統合分析結果。"""

    mode: str  # "previous_term" | "cross_course_reference" | "no_comparison"
    current: TermElapsedSeries
    previous: TermElapsedSeries | None
    available_previous_terms: pd.DataFrame
    common_day: int
    total_days_diff: int  # current.total_days - previous.total_days（前回なし時は 0）
    common_snapshot: ComparisonSnapshotPair | None
    final_snapshot: ComparisonSnapshotPair | None  # 両回終了かつ総募集日数が異なる場合に設定
    aligned_by_day_df: pd.DataFrame
    aligned_by_ratio_df: pd.DataFrame
    largest_drop: LargestSwingFact
    cross_course_ref: CrossCourseReferenceResult | None
    conclusion_level: str  # "danger" | "warning" | "ok" | "info"
    conclusion_headline: str
    conclusion_detail: str


# =============================================================================
# 1. 単一募集回の経過日次系列構築
# =============================================================================


def build_term_elapsed_series(
    term_row: pd.Series,
    apps_df: pd.DataFrame,
    ga4_df: pd.DataFrame,
    ads_df: pd.DataFrame,
    reference_date: str | date,
    master_df: pd.DataFrame | None = None,
) -> TermElapsedSeries:
    """1 募集回について Day 1..elapsed_days の連続経過日次データと欠損情報を厳密に構築する。"""
    tid = str(term_row["term_id"])
    cid = str(term_row["course_id"])
    cname = str(term_row["course_name"])
    tname = str(term_row["term_name"])
    lp = str(term_row["landing_page"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])
    target_apps = int(term_row["target_applications"])
    ad_budget = int(term_row["ad_budget_jpy"])

    start_dt = _to_date(rec_start)
    end_dt = _to_date(rec_end)
    ref_dt = _to_date(reference_date)
    total_days = max((end_dt - start_dt).days + 1, 1)

    empty_cols = [
        "day",
        "date",
        "elapsed_ratio",
        "daily_apps",
        "cum_apps",
        "achievement_rate",
        "daily_sessions",
        "cum_sessions",
        "daily_ad_cost",
        "cum_ad_cost",
        "ad_missing",
        "has_apps",
        "has_ga4",
    ]

    if ref_dt < start_dt:
        return TermElapsedSeries(
            term_id=tid,
            course_id=cid,
            course_name=cname,
            term_name=tname,
            landing_page=lp,
            recruitment_start=rec_start,
            recruitment_end=rec_end,
            term_state="募集前",
            total_days=total_days,
            elapsed_days=0,
            remaining_days=total_days,
            elapsed_ratio=0.0,
            target_applications=target_apps,
            ad_budget_jpy=ad_budget,
            apps_no_data=True,
            apps_missing_days=0,
            ga4_no_data=True,
            ga4_missing_days=0,
            excluded_overlap_days=0,
            ad_cost_is_missing=False,
            ad_missing_days=0,
            ad_missing_day_numbers=(),
            daily_df=pd.DataFrame(columns=empty_cols),
        )

    if ref_dt < end_dt:
        term_state = "募集中"
        elapsed_days = (ref_dt - start_dt).days + 1
        remaining_days = max((end_dt - ref_dt).days, 0)
        eff_end_dt = ref_dt
    else:
        term_state = "終了"
        elapsed_days = total_days
        remaining_days = 0
        eff_end_dt = end_dt

    eff_end_str = eff_end_dt.strftime("%Y-%m-%d")
    elapsed_ratio = elapsed_days / total_days

    calendar_dates = [
        (start_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(elapsed_days)
    ]

    # --- 申込実績【実測】：(course_id, term_id) で厳密照合 ---
    app_by_date: dict[str, int] = {}
    if not apps_df.empty:
        mask = (
            (apps_df["term_id"] == tid)
            & (apps_df["date"] >= rec_start)
            & (apps_df["date"] <= eff_end_str)
        )
        if "course_id" in apps_df.columns:
            mask = mask & (apps_df["course_id"] == cid)
        sub_apps = apps_df[mask]
        if not sub_apps.empty:
            grouped = sub_apps.groupby("date")["applications"].sum()
            app_by_date = {str(d): int(v) for d, v in grouped.items()}

    apps_no_data = len(app_by_date) == 0

    # --- GA4【計測】：LP＋期間＋同一 LP 他募集回との重複日除外 ---
    ga4_by_date: dict[str, int] = {}
    ga4_paid_dates: set[str] = set()
    excluded_overlap_days = 0
    if not ga4_df.empty:
        sub_ga4 = ga4_df[
            (ga4_df["landing_page"] == lp)
            & (ga4_df["date"] >= rec_start)
            & (ga4_df["date"] <= eff_end_str)
        ].copy()
        if not sub_ga4.empty and master_df is not None and not master_df.empty:
            other_lp = master_df[
                (master_df["landing_page"] == lp) & (master_df["term_id"] != tid)
            ]
            if not other_lp.empty:
                ov_mask = pd.Series(False, index=sub_ga4.index)
                for other in other_lp.itertuples(index=False):
                    ov_mask = ov_mask | (
                        (sub_ga4["date"] >= str(other.recruitment_start))
                        & (sub_ga4["date"] <= str(other.recruitment_end))
                    )
                excluded_overlap_days = int(sub_ga4.loc[ov_mask, "date"].nunique())
                if excluded_overlap_days > 0:
                    sub_ga4 = sub_ga4[~ov_mask].copy()
        if not sub_ga4.empty:
            grouped_s = sub_ga4.groupby("date")["sessions"].sum()
            ga4_by_date = {str(d): int(v) for d, v in grouped_s.items()}
            paid_sub = sub_ga4[
                sub_ga4["channel_group"].isin(PAID_CHANNELS) & (sub_ga4["sessions"] > 0)
            ]
            ga4_paid_dates = set(paid_sub["date"].astype(str).unique())

    ga4_no_data = len(ga4_by_date) == 0

    # --- 広告費【広告実測】：(course_id, term_id) で厳密照合＋欠損日検知 ---
    ad_by_date: dict[str, int] = {}
    ad_missing_date_set: set[str] = set()
    ad_cost_is_missing = False
    active_dates = set(app_by_date.keys()) | set(ga4_by_date.keys())

    sub_ads_all = pd.DataFrame()
    if not ads_df.empty:
        ad_mask = ads_df["term_id"] == tid
        if "course_id" in ads_df.columns:
            ad_mask = ad_mask & (ads_df["course_id"] == cid)
        sub_ads_all = ads_df[ad_mask]

    sub_ads = (
        sub_ads_all[
            (sub_ads_all["date"] >= rec_start) & (sub_ads_all["date"] <= eff_end_str)
        ]
        if not sub_ads_all.empty
        else pd.DataFrame()
    )

    if sub_ads.empty:
        if ga4_paid_dates:
            ad_cost_is_missing = True
            ad_missing_date_set = set(ga4_paid_dates)
    else:
        ad_dates = set(sub_ads["date"].astype(str).unique())
        ad_missing_date_set = set(active_dates - ad_dates)
        # 媒体単位の中抜け欠損検知（対象募集回全体の配信範囲を参照）
        if "platform" in sub_ads_all.columns:
            plat_bounds: dict[str, tuple[str, str]] = {}
            for plat, grp in sub_ads_all.groupby("platform"):
                p_dates = grp["date"].astype(str)
                if len(p_dates) >= 2:
                    plat_bounds[str(plat)] = (str(p_dates.min()), str(p_dates.max()))
            in_window_plat_dates: dict[str, set[str]] = {}
            for d_str, plat in zip(sub_ads["date"].astype(str), sub_ads["platform"].astype(str)):
                in_window_plat_dates.setdefault(plat, set()).add(d_str)
            common_ad_active = ad_dates & active_dates
            for plat, (first_d, last_d) in plat_bounds.items():
                p_set = in_window_plat_dates.get(plat, set())
                for d_str in common_ad_active:
                    if first_d < d_str < last_d and d_str not in p_set:
                        ad_missing_date_set.add(d_str)
        grouped_cost = sub_ads.groupby("date")["cost_jpy"].sum()
        ad_by_date = {str(d): int(v) for d, v in grouped_cost.items()}

    # --- 連続経過日次フレーム生成（欠損日は 0 補完しない） ---
    rows: list[dict[str, object]] = []
    cum_apps_acc = 0
    cum_sess_acc = 0
    cum_cost_acc = 0
    apps_missing_days = 0
    ga4_missing_days = 0
    ad_missing_day_nums: list[int] = []

    for idx, d_str in enumerate(calendar_dates, start=1):
        has_app = d_str in app_by_date
        has_ga4 = d_str in ga4_by_date
        is_ad_missing = d_str in ad_missing_date_set

        if has_app:
            d_apps = float(app_by_date[d_str])
            cum_apps_acc += app_by_date[d_str]
            c_apps: float = float(cum_apps_acc)
            ach = (c_apps / target_apps) if target_apps > 0 else np.nan
        else:
            apps_missing_days += 1
            d_apps = np.nan
            c_apps = np.nan
            ach = np.nan

        if has_ga4:
            d_sess = float(ga4_by_date[d_str])
            cum_sess_acc += ga4_by_date[d_str]
            c_sess: float = float(cum_sess_acc)
        else:
            ga4_missing_days += 1
            d_sess = np.nan
            c_sess = np.nan

        if is_ad_missing:
            ad_missing_day_nums.append(idx)
            # 媒体一部欠損日の場合も該当日は不完全データとして NaN 表示しつつ、
            # 取得済み実測累計への加算は「広告行が完全欠損の日（ad_by_date に無い日）」は 0 加算せず、
            # 既存行がある媒体一部欠損日のみ実測済み費を累計に含める（画面 1/2 の広告費合計と完全一致）
            if d_str in ad_by_date:
                cum_cost_acc += ad_by_date[d_str]
            d_cost = np.nan
            c_cost = np.nan
        elif ad_cost_is_missing:
            d_cost = np.nan
            c_cost = np.nan
        elif d_str in ad_by_date:
            d_cost = float(ad_by_date[d_str])
            cum_cost_acc += ad_by_date[d_str]
            c_cost = float(cum_cost_acc)
        else:
            # 広告未出稿日（active_dates 外または有料流入なし）
            d_cost = 0.0 if not ad_cost_is_missing else np.nan
            c_cost = float(cum_cost_acc) if not ad_cost_is_missing else np.nan

        rows.append(
            {
                "day": idx,
                "date": d_str,
                "elapsed_ratio": idx / total_days,
                "daily_apps": d_apps,
                "cum_apps": c_apps,
                "achievement_rate": ach,
                "daily_sessions": d_sess,
                "cum_sessions": c_sess,
                "daily_ad_cost": d_cost,
                "cum_ad_cost": c_cost,
                "ad_missing": is_ad_missing,
                "has_apps": has_app,
                "has_ga4": has_ga4,
            }
        )

    daily_df = pd.DataFrame(rows, columns=empty_cols)
    return TermElapsedSeries(
        term_id=tid,
        course_id=cid,
        course_name=cname,
        term_name=tname,
        landing_page=lp,
        recruitment_start=rec_start,
        recruitment_end=rec_end,
        term_state=term_state,
        total_days=total_days,
        elapsed_days=elapsed_days,
        remaining_days=remaining_days,
        elapsed_ratio=elapsed_ratio,
        target_applications=target_apps,
        ad_budget_jpy=ad_budget,
        apps_no_data=apps_no_data,
        apps_missing_days=apps_missing_days,
        ga4_no_data=ga4_no_data,
        ga4_missing_days=ga4_missing_days,
        excluded_overlap_days=excluded_overlap_days,
        ad_cost_is_missing=ad_cost_is_missing,
        ad_missing_days=len(ad_missing_date_set),
        ad_missing_day_numbers=tuple(ad_missing_day_nums),
        daily_df=daily_df,
    )


# =============================================================================
# 2. 時点スナップショット・差分・変化点・経過割合補間
# =============================================================================


def _compute_point_snapshot(
    series: TermElapsedSeries,
    up_to_day: int,
    raw_ads_df: pd.DataFrame | None = None,
) -> PointSnapshot:
    """Day 1..up_to_day までの実績スナップショットを算出する（欠損は 0 補完しない）。"""
    if up_to_day <= 0 or series.daily_df.empty:
        return PointSnapshot(
            day=0,
            date=None,
            elapsed_ratio=0.0,
            cum_apps=None,
            achievement_rate=None,
            cum_sessions=None,
            overall_actual_cvr=None,
            cvr_common_days=0,
            cum_ad_cost=None,
            budget_utilization=None,
            apps_missing_days=0,
            ga4_missing_days=0,
            ad_missing_days=0,
            ad_cost_is_missing=series.ad_cost_is_missing,
        )

    sub = series.daily_df[series.daily_df["day"] <= up_to_day]
    if sub.empty:
        return PointSnapshot(
            day=0,
            date=None,
            elapsed_ratio=0.0,
            cum_apps=None,
            achievement_rate=None,
            cum_sessions=None,
            overall_actual_cvr=None,
            cvr_common_days=0,
            cum_ad_cost=None,
            budget_utilization=None,
            apps_missing_days=0,
            ga4_missing_days=0,
            ad_missing_days=0,
            ad_cost_is_missing=series.ad_cost_is_missing,
        )

    last_row = sub.iloc[-1]
    actual_day = int(last_row["day"])
    last_date = str(last_row["date"])
    ratio = actual_day / series.total_days

    apps_sub = sub[sub["has_apps"]]
    apps_miss = int((~sub["has_apps"]).sum())
    if apps_sub.empty:
        cum_apps: int | None = None
        ach_rate: float | None = None
    else:
        cum_apps = int(round(float(apps_sub["daily_apps"].sum())))
        ach_rate = safe_div(cum_apps, series.target_applications)

    ga4_sub = sub[sub["has_ga4"]]
    ga4_miss = int((~sub["has_ga4"]).sum())
    cum_sess: int | None = (
        int(round(float(ga4_sub["daily_sessions"].sum()))) if not ga4_sub.empty else None
    )

    # 全体実申込 CVR：申込と GA4 の両方にデータが存在する共通日のみで算出（M-2 / R-1 と一致）
    both_sub = sub[sub["has_apps"] & sub["has_ga4"]]
    cvr_common_days = int(len(both_sub))
    if cvr_common_days > 0:
        c_apps_sum = float(both_sub["daily_apps"].sum())
        c_sess_sum = float(both_sub["daily_sessions"].sum())
        overall_cvr = safe_div(c_apps_sum, c_sess_sum)
    else:
        overall_cvr = None

    ad_miss = int(sub["ad_missing"].sum())
    if series.ad_cost_is_missing:
        cum_ad: int | None = None
        budget_util: float | None = None
        ad_is_miss_here = True
    else:
        # 媒体一部欠損日の実測分も含め、対象範囲の広告費実測合計を正確に集計する
        if raw_ads_df is not None and not raw_ads_df.empty:
            m = (
                (raw_ads_df["term_id"] == series.term_id)
                & (raw_ads_df["date"] >= series.recruitment_start)
                & (raw_ads_df["date"] <= last_date)
            )
            if "course_id" in raw_ads_df.columns:
                m = m & (raw_ads_df["course_id"] == series.course_id)
            sub_raw_ads = raw_ads_df[m]
            if sub_raw_ads.empty and ad_miss > 0:
                cum_ad = None
                budget_util = None
                ad_is_miss_here = True
            else:
                cum_ad = int(sub_raw_ads["cost_jpy"].sum())
                budget_util = safe_div(cum_ad, series.ad_budget_jpy)
                ad_is_miss_here = False
        else:
            valid_costs = sub["daily_ad_cost"].dropna()
            if valid_costs.empty and ad_miss > 0:
                cum_ad = None
                budget_util = None
                ad_is_miss_here = True
            else:
                cum_ad = int(round(float(valid_costs.sum())))
                budget_util = safe_div(cum_ad, series.ad_budget_jpy)
                ad_is_miss_here = False

    return PointSnapshot(
        day=actual_day,
        date=last_date,
        elapsed_ratio=ratio,
        cum_apps=cum_apps,
        achievement_rate=ach_rate,
        cum_sessions=cum_sess,
        overall_actual_cvr=overall_cvr,
        cvr_common_days=cvr_common_days,
        cum_ad_cost=cum_ad,
        budget_utilization=budget_util,
        apps_missing_days=apps_miss,
        ga4_missing_days=ga4_miss,
        ad_missing_days=ad_miss,
        ad_cost_is_missing=ad_is_miss_here,
    )


def _pair_snapshots(
    label: str,
    cur: PointSnapshot,
    prev: PointSnapshot,
) -> ComparisonSnapshotPair:
    diff_apps = (
        cur.cum_apps - prev.cum_apps
        if (cur.cum_apps is not None and prev.cum_apps is not None)
        else None
    )
    apps_chg = (
        safe_div(diff_apps, prev.cum_apps)
        if (diff_apps is not None and prev.cum_apps is not None and prev.cum_apps > 0)
        else None
    )
    diff_ach = (
        cur.achievement_rate - prev.achievement_rate
        if (cur.achievement_rate is not None and prev.achievement_rate is not None)
        else None
    )
    diff_sess = (
        cur.cum_sessions - prev.cum_sessions
        if (cur.cum_sessions is not None and prev.cum_sessions is not None)
        else None
    )
    sess_chg = (
        safe_div(diff_sess, prev.cum_sessions)
        if (diff_sess is not None and prev.cum_sessions is not None and prev.cum_sessions > 0)
        else None
    )
    diff_cvr = (
        cur.overall_actual_cvr - prev.overall_actual_cvr
        if (cur.overall_actual_cvr is not None and prev.overall_actual_cvr is not None)
        else None
    )
    diff_cost = (
        cur.cum_ad_cost - prev.cum_ad_cost
        if (cur.cum_ad_cost is not None and prev.cum_ad_cost is not None)
        else None
    )
    cost_chg = (
        safe_div(diff_cost, prev.cum_ad_cost)
        if (diff_cost is not None and prev.cum_ad_cost is not None and prev.cum_ad_cost > 0)
        else None
    )
    diff_b_util = (
        cur.budget_utilization - prev.budget_utilization
        if (cur.budget_utilization is not None and prev.budget_utilization is not None)
        else None
    )
    return ComparisonSnapshotPair(
        label=label,
        cur=cur,
        prev=prev,
        diff_apps=diff_apps,
        apps_change_rate=apps_chg,
        diff_achievement_pt=diff_ach,
        diff_sessions=diff_sess,
        sessions_change_rate=sess_chg,
        diff_cvr_pt=diff_cvr,
        diff_ad_cost=diff_cost,
        ad_cost_change_rate=cost_chg,
        diff_budget_util_pt=diff_b_util,
    )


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
    cur_part = cur.daily_df[
        [
            "day",
            "date",
            "cum_apps",
            "achievement_rate",
            "cum_sessions",
            "cum_ad_cost",
            "ad_missing",
        ]
    ].rename(
        columns={
            "date": "cur_date",
            "cum_apps": "cur_cum_apps",
            "achievement_rate": "cur_ach",
            "cum_sessions": "cur_cum_sessions",
            "cum_ad_cost": "cur_cum_ad_cost",
            "ad_missing": "cur_ad_missing",
        }
    )
    prev_part = prev.daily_df[
        [
            "day",
            "date",
            "cum_apps",
            "achievement_rate",
            "cum_sessions",
            "cum_ad_cost",
            "ad_missing",
        ]
    ].rename(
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

    # day 1..elapsed_days の実測値マップ（欠損日は None）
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
            # Day 0（開始前 0）は Day 1 以降に 1 点でも有効値があれば起点 0.0 とする
            out[i] = 0.0
            continue

        exact_day_float = pf * total_days
        if exact_day_float > max_day + tol:
            # 今期の経過時点より先は NaN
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

        # Day 0 -> Day 1 区間は Day 1 が有効なときのみ補間可
        v_lo: float | None = 0.0 if d_lo == 0 else val_by_day.get(d_lo)
        v_hi: float | None = val_by_day.get(d_hi)
        if v_lo is None or v_hi is None:
            # 欠損日を含む区間は補間せず NaN（空白）を維持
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
    # 現在の経過割合を丸めずにそのまま追加し、最新点が欠落しないようにする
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

    df = pd.DataFrame(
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
    return df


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
        # 窓内の全日が有効値を持っていること（欠損日を跨ぐ誤検出を防止）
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


# =============================================================================
# 3. 他講座完了回カーブ比較（前回回なし講座向け【参考値：他講座】）
# =============================================================================


def build_cross_course_reference(
    current: TermElapsedSeries,
    curve_model: ReferenceCurveModel,
    raw_ads_df: pd.DataFrame | None = None,
    master_df: pd.DataFrame | None = None,
    steps: int = 50,
) -> CrossCourseReferenceResult:
    """完了済み他講座（同一 course_id の全回を除外）の標準進捗カーブ S(p)（最終100%正規化）と比較する。"""
    same_course_tids: set[str] = {current.term_id}
    if master_df is not None and not master_df.empty and "course_id" in master_df.columns:
        same_course_tids |= set(
            master_df.loc[master_df["course_id"] == current.course_id, "term_id"]
            .astype(str)
            .tolist()
        )

    other_curves = {
        tid: xy for tid, xy in curve_model.term_curves.items() if tid not in same_course_tids
    }
    excluded_same_course = tuple(
        sorted(tid for tid in curve_model.term_curves.keys() if tid in same_course_tids)
    )
    excluded_self = current.term_id in curve_model.term_curves
    empty_df = pd.DataFrame(
        columns=["elapsed_ratio", "ratio_pct", "ref_median", "ref_min", "ref_max", "cur_ach", "diff_pt"]
    )

    if not other_curves or current.term_state == "募集前":
        return CrossCourseReferenceResult(
            available=False,
            reference_term_ids=(),
            excluded_self=excluded_self,
            cur_elapsed_ratio=current.elapsed_ratio,
            cur_achievement_rate=None,
            ref_median_rate=None,
            ref_min_rate=None,
            ref_max_rate=None,
            diff_from_median_pt=None,
            early_day10_ach=None,
            early_day10_ref=None,
            cur_snapshot=None,
            curve_df=empty_df,
            excluded_same_course_term_ids=excluded_same_course,
        )

    raw_grid = np.linspace(0.0, 1.0, steps + 1).tolist()
    if 0.0 < current.elapsed_ratio < 1.0:
        raw_grid.append(current.elapsed_ratio)
    ratios = _dedup_sorted_ratios(raw_grid)

    ref_meds = np.zeros(len(ratios), dtype=float)
    ref_mins = np.zeros(len(ratios), dtype=float)
    ref_maxs = np.zeros(len(ratios), dtype=float)

    for i, p in enumerate(ratios):
        vals = [float(np.interp(p, xs, ys)) for xs, ys in other_curves.values()]
        ref_meds[i] = float(np.median(vals))
        ref_mins[i] = float(np.min(vals))
        ref_maxs[i] = float(np.max(vals))

    cur_ach_series = _interp_metric_on_ratios(current, "achievement_rate", ratios)
    diff_series = cur_ach_series - ref_meds

    curve_df = pd.DataFrame(
        {
            "elapsed_ratio": ratios,
            "ratio_pct": ratios * 100.0,
            "ref_median": ref_meds,
            "ref_min": ref_mins,
            "ref_max": ref_maxs,
            "cur_ach": cur_ach_series,
            "diff_pt": diff_series,
        }
    )

    # 最新時点（elapsed_days）の達成率 vs 標準進捗カーブ S(p)
    cur_snap = _compute_point_snapshot(current, current.elapsed_days, raw_ads_df=raw_ads_df)
    cur_ach = cur_snap.achievement_rate
    p_now = float(np.clip(current.elapsed_ratio, 0.0, 1.0))
    now_vals = [float(np.interp(p_now, xs, ys)) for xs, ys in other_curves.values()]
    ref_med_now = float(np.median(now_vals))
    ref_min_now = float(np.min(now_vals))
    ref_max_now = float(np.max(now_vals))
    diff_now = (cur_ach - ref_med_now) if cur_ach is not None else None

    # 初動確認（Day 10 時点）
    early_ach: float | None = None
    early_ref: float | None = None
    if current.elapsed_days >= 10:
        d10_snap = _compute_point_snapshot(current, 10, raw_ads_df=raw_ads_df)
        early_ach = d10_snap.achievement_rate
        p10 = 10.0 / current.total_days
        early_ref = float(np.median([float(np.interp(p10, xs, ys)) for xs, ys in other_curves.values()]))

    return CrossCourseReferenceResult(
        available=True,
        reference_term_ids=tuple(sorted(other_curves.keys())),
        excluded_self=excluded_self,
        cur_elapsed_ratio=current.elapsed_ratio,
        cur_achievement_rate=cur_ach,
        ref_median_rate=ref_med_now,
        ref_min_rate=ref_min_now,
        ref_max_rate=ref_max_now,
        diff_from_median_pt=diff_now,
        early_day10_ach=early_ach,
        early_day10_ref=early_ref,
        cur_snapshot=cur_snap,
        curve_df=curve_df,
        excluded_same_course_term_ids=excluded_same_course,
    )


# =============================================================================
# 4. 冒頭結論サマリー自動評価＋統合エントリーポイント
# =============================================================================


def _evaluate_previous_term_conclusion(
    cur: TermElapsedSeries,
    prev: TermElapsedSeries,
    common_snap: ComparisonSnapshotPair,
    final_snap: ComparisonSnapshotPair | None,
    largest_drop: LargestSwingFact,
) -> tuple[str, str, str]:
    """判定に採用する集計期間（最終実績または同経過時点）の欠損有無を確認し、3 秒で理解できる 1 行結論を生成する。"""
    label_prefix = f"{cur.course_name}（{cur.term_id} vs 前回 {prev.term_id}）"

    # 判定に採用する集計期間を先に決定し、その期間に今期・前回の申込欠損があれば勝敗判定を保留する
    ref_pair = final_snap if final_snap is not None else common_snap
    scope_tag = "最終実績" if final_snap is not None else f"同経過時点（Day {common_snap.cur.day}）"

    if (
        ref_pair.cur.cum_apps is None
        or ref_pair.prev.cum_apps is None
        or ref_pair.cur.apps_missing_days > 0
        or ref_pair.prev.apps_missing_days > 0
    ):
        return (
            "info",
            f"⬜ {label_prefix}：申込データに未取得・欠損があるため勝敗判定を保留しています",
            (
                f"{scope_tag}の申込欠損日数：今期 {ref_pair.cur.apps_missing_days} 日"
                f" ／ 前回 {ref_pair.prev.apps_missing_days} 日。下のグラフと表で取得済み範囲をご確認ください。"
            ),
        )

    p_apps_ref = ref_pair.prev.cum_apps
    diff_apps = ref_pair.diff_apps or 0
    diff_ach = ref_pair.diff_achievement_pt or 0.0
    cost_chg = ref_pair.ad_cost_change_rate

    # 広告費の欠損チェック：どちらかに欠損があれば前回比 % による急増判定は保留する
    has_ad_missing = (
        ref_pair.cur.ad_cost_is_missing
        or ref_pair.prev.ad_cost_is_missing
        or ref_pair.cur.ad_missing_days > 0
        or ref_pair.prev.ad_missing_days > 0
    )
    # 取得済み実測費だけで既に予算 100% 超過が確定している場合は予算超過として警告する
    budget_over = (
        not ref_pair.cur.ad_cost_is_missing
        and ref_pair.cur.budget_utilization is not None
        and ref_pair.cur.budget_utilization > 1.0
    )
    cost_ratio_surge = (not has_ad_missing) and (cost_chg is not None and cost_chg >= 0.25)
    ad_surge = budget_over or cost_ratio_surge

    # 変化点メモ（5日間で前回比 -150件以上 かつ 前回総申込の 2% 超の急落があれば明示）
    drop_note = ""
    if (
        largest_drop.available
        and largest_drop.delta_diff_apps is not None
        and largest_drop.delta_diff_apps <= -150
        and p_apps_ref > 0
        and abs(largest_drop.delta_diff_apps) / p_apps_ref >= 0.02
    ):
        date_span = (
            f"（{largest_drop.start_date_cur}〜{largest_drop.end_date_cur}）"
            if largest_drop.start_date_cur and largest_drop.end_date_cur
            else ""
        )
        drop_note = (
            f"特に Day {largest_drop.start_day}〜{largest_drop.end_day}{date_span} の"
            f"{largest_drop.window_days}日間で前回差が {largest_drop.delta_diff_apps:+,} 件悪化しています。"
        )

    ad_missing_note = (
        f"（※広告欠損：今期 {ref_pair.cur.ad_missing_days} 日／前回 {ref_pair.prev.ad_missing_days} 日のため前回比の広告費増減判定は保留）"
        if has_ad_missing
        else ""
    )

    # 判定優先度:
    # 1. 申込実数も達成率も大きくビハインド（達成率 -5pt 以下 かつ 実数マイナス） -> danger
    # 2. 広告費急膨張（欠損なし前回比 +25% 超、または実測済み予算 100% 超過） -> warning
    # 3. 達成率が -3pt 以下 or 実数マイナス -> warning
    # 4. それ以外 -> ok
    if diff_apps < 0 and diff_ach <= -0.05:
        headline = (
            f"🔴 {label_prefix}：{scope_tag}で実申込・達成率とも前回を下回っています"
            f"（{diff_apps:+,} 件 ／ 達成率 {diff_ach * 100:+.1f}pt）"
        )
        sess_diff_txt = (
            "算出不可" if common_snap.diff_sessions is None else f"{common_snap.diff_sessions:+,} 件"
        )
        ad_diff_txt = (
            "算出不可" if common_snap.diff_ad_cost is None else f"¥{common_snap.diff_ad_cost:+,}"
        )
        detail = (
            f"{drop_note}"
            f"セッション差 {sess_diff_txt}・広告費差 {ad_diff_txt}（Day {common_snap.cur.day} 時点）。{ad_missing_note}"
            "下の「2. いつ差がついたか」「3. 要因切り分け」で原因を確認してください。"
        )
        return ("danger", headline, detail)

    if ad_surge:
        if has_ad_missing and budget_over and ref_pair.cur.budget_utilization is not None:
            headline = (
                f"🟡 {label_prefix}：申込数は前回比 {diff_apps:+,} 件ですが、"
                f"広告費が予算を超過しています（予算消化 {ref_pair.cur.budget_utilization * 100:.1f}%・取得済み実測）"
            )
        else:
            cost_pct_txt = f"{cost_chg * 100:+.1f}%" if cost_chg is not None else "—"
            budget_txt = (
                f"・予算消化 {ref_pair.cur.budget_utilization * 100:.1f}%"
                if ref_pair.cur.budget_utilization is not None
                else ""
            )
            headline = (
                f"🟡 {label_prefix}：申込数は前回比 {diff_apps:+,} 件ですが、"
                f"広告費が大きく膨らんでいます（前回比 {cost_pct_txt}{budget_txt}）"
            )
        detail = (
            f"{scope_tag}の達成率は前回比 {diff_ach * 100:+.1f}pt"
            f"（目標 {prev.target_applications:,}→{cur.target_applications:,} 件）。{ad_missing_note}"
            "「3. 要因切り分け」と「📈 チャネル別ダッシュボード」で広告単価（CPA）の推移を確認してください。"
        )
        return ("warning", headline, detail)

    if diff_ach <= -0.03 or diff_apps < 0:
        headline = (
            f"🟡 {label_prefix}：{scope_tag}で前回ペースをやや下回っています"
            f"（実申込 {diff_apps:+,} 件 ／ 達成率 {diff_ach * 100:+.1f}pt）"
        )
        detail = (
            f"{drop_note}{ad_missing_note}"
            "下の累積差グラフと要因切り分けで、集客量・申込率・広告費のどこに差があるか確認してください。"
        )
        return ("warning", headline, detail)

    headline = (
        f"🟢 {label_prefix}：{scope_tag}で前回並み〜前回を上回るペースです"
        f"（実申込 {diff_apps:+,} 件 ／ 達成率 {diff_ach * 100:+.1f}pt）"
    )
    detail = (
        f"同経過時点（Day {common_snap.cur.day}）の比較でも大きな悪化サインはありません。{ad_missing_note}"
        "目標引上げや広告費の推移とあわせて下の各セクションをご確認ください。"
    )
    return ("ok", headline, detail)


def build_term_comparison(
    master_df: pd.DataFrame,
    term_id: str,
    apps_df: pd.DataFrame,
    ga4_df: pd.DataFrame,
    ads_df: pd.DataFrame,
    reference_date: str | date,
    curve_model: ReferenceCurveModel | None = None,
    compare_term_id: str | None = None,
) -> TermComparisonResult:
    """R-3 前回募集比較の分析結果一式を算出する。"""
    target_rows = master_df[master_df["term_id"] == term_id]
    if target_rows.empty:
        raise ValueError(f"募集回が見つかりません: {term_id}")
    cur_row = target_rows.iloc[0]

    prev_candidates = list_previous_terms(master_df, term_id)
    cur_series = build_term_elapsed_series(
        term_row=cur_row,
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date=reference_date,
        master_df=master_df,
    )

    # 比較対象回の決定
    prev_row: pd.Series | None = None
    if not prev_candidates.empty:
        if compare_term_id is not None:
            matched = prev_candidates[prev_candidates["term_id"] == compare_term_id]
            prev_row = matched.iloc[0] if not matched.empty else prev_candidates.iloc[0]
        else:
            prev_row = prev_candidates.iloc[0]

    # Case 1: 同一講座の前回回あり
    if prev_row is not None:
        prev_series = build_term_elapsed_series(
            term_row=prev_row,
            apps_df=apps_df,
            ga4_df=ga4_df,
            ads_df=ads_df,
            reference_date=reference_date,
            master_df=master_df,
        )
        common_day = min(cur_series.elapsed_days, prev_series.elapsed_days)
        total_days_diff = cur_series.total_days - prev_series.total_days

        aligned_day = _build_aligned_by_day(cur_series, prev_series)
        aligned_ratio = _build_aligned_by_ratio(cur_series, prev_series)

        if common_day > 0:
            cur_common = _compute_point_snapshot(cur_series, common_day, raw_ads_df=ads_df)
            prev_common = _compute_point_snapshot(prev_series, common_day, raw_ads_df=ads_df)
            common_pair = _pair_snapshots(
                label=f"同経過時点（Day {common_day}）",
                cur=cur_common,
                prev=prev_common,
            )
        else:
            common_pair = None

        final_pair: ComparisonSnapshotPair | None = None
        if (
            cur_series.term_state == "終了"
            and prev_series.term_state == "終了"
            and cur_series.total_days != prev_series.total_days
        ):
            cur_fin = _compute_point_snapshot(cur_series, cur_series.total_days, raw_ads_df=ads_df)
            prev_fin = _compute_point_snapshot(prev_series, prev_series.total_days, raw_ads_df=ads_df)
            final_pair = _pair_snapshots(
                label=f"最終実績（今期 Day {cur_series.total_days} vs 前回 Day {prev_series.total_days}）",
                cur=cur_fin,
                prev=prev_fin,
            )

        # 募集日数が異なる終了回では、終端の日数差ぶんを変化点検出から外して締切ラッシュの誤検出を防ぐ
        edge_excl = (
            abs(total_days_diff)
            if (cur_series.term_state == "終了" and prev_series.term_state == "終了")
            else 0
        )
        largest_drop = find_largest_diff_drop_window(
            aligned_day,
            window_days=5,
            exclude_last_days_if_length_diff=edge_excl,
        )

        if common_pair is None:
            level = "info"
            headline = f"⬜ {cur_series.course_name}（{cur_series.term_id}）：募集開始前のため比較対象日がまだありません"
            detail = f"募集開始予定日：{cur_series.recruitment_start}（前回 {prev_series.term_id} は {prev_series.total_days} 日間で {prev_series.target_applications:,} 件目標）。"
        else:
            level, headline, detail = _evaluate_previous_term_conclusion(
                cur=cur_series,
                prev=prev_series,
                common_snap=common_pair,
                final_snap=final_pair,
                largest_drop=largest_drop,
            )

        return TermComparisonResult(
            mode="previous_term",
            current=cur_series,
            previous=prev_series,
            available_previous_terms=prev_candidates,
            common_day=common_day,
            total_days_diff=total_days_diff,
            common_snapshot=common_pair,
            final_snapshot=final_pair,
            aligned_by_day_df=aligned_day,
            aligned_by_ratio_df=aligned_ratio,
            largest_drop=largest_drop,
            cross_course_ref=None,
            conclusion_level=level,
            conclusion_headline=headline,
            conclusion_detail=detail,
        )

    # Case 2: 同一講座の前回回なし → 他講座完了回の標準進捗カーブ S(p)【参考値：他講座】で経過割合揃え比較
    cross_ref = (
        build_cross_course_reference(
            cur_series, curve_model, raw_ads_df=ads_df, master_df=master_df
        )
        if curve_model is not None
        else None
    )

    if cross_ref is not None and cross_ref.available:
        if cur_series.apps_no_data or cur_series.apps_missing_days > 0 or cross_ref.cur_achievement_rate is None:
            level = "info"
            headline = f"⬜ {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回データなし（申込データ未取得・欠損あり）"
            detail = "申込実績の欠損があるため標準進捗カーブとの自動判定は行っていません。"
        else:
            diff_pt = cross_ref.diff_from_median_pt or 0.0
            n_ref = len(cross_ref.reference_term_ids)
            early_txt = ""
            if cross_ref.early_day10_ach is not None and cross_ref.early_day10_ref is not None:
                early_diff = cross_ref.early_day10_ach - cross_ref.early_day10_ref
                if early_diff <= -0.04:
                    early_txt = f"Day 10 時点で既に {cross_ref.early_day10_ach * 100:.1f}%（標準ペース {cross_ref.early_day10_ref * 100:.1f}%）と初動から出遅れています。"
            if cur_series.term_state == "募集中":
                pace_ratio = (
                    cross_ref.cur_achievement_rate / cross_ref.ref_median_rate
                    if (cross_ref.ref_median_rate is not None and cross_ref.ref_median_rate > 0)
                    else None
                )
                pace_status = classify_pace_status(pace_ratio)
                if pace_status == STATUS_DELAYED:
                    level = "danger"
                    headline = (
                        f"🔴 {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回データなし"
                        f"（標準ペース比 {diff_pt * 100:+.1f}pt の大幅遅れ）"
                    )
                elif pace_status == STATUS_WARNING:
                    level = "warning"
                    headline = (
                        f"🟡 {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回データなし"
                        f"（標準ペース比 {diff_pt * 100:+.1f}pt・要注意）"
                    )
                elif pace_status == STATUS_ON_TRACK:
                    level = "ok"
                    headline = (
                        f"🟢 {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回データなし"
                        f"（標準ペース比 {diff_pt * 100:+.1f}pt・順調ペース）"
                    )
                else:
                    level = "info"
                    headline = (
                        f"⬜ {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回データなし"
                        "（標準ペース基準が 0% 以下のため判定不可）"
                    )
                detail = (
                    f"同一講座の過去回が無いため、完了済み他講座 {n_ref} 回の最終100%正規化・標準進捗カーブ S(p)【参考値：他講座】と"
                    f"経過割合を揃えて表示しています。{early_txt}（目標進捗一覧と同一基準・実申込数の他講座比較は行いません）"
                )
            else:
                level = "info"
                headline = (
                    f"⬜ {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回募集データはありません"
                    f"（最終達成率 {cross_ref.cur_achievement_rate * 100:.1f}%）"
                )
                detail = (
                    f"参考として、完了済み他講座 {n_ref} 回の最終100%正規化・標準進捗カーブ S(p)【参考値：他講座】と"
                    "経過割合を揃えて表示しています。"
                )

        return TermComparisonResult(
            mode="cross_course_reference",
            current=cur_series,
            previous=None,
            available_previous_terms=prev_candidates,
            common_day=cur_series.elapsed_days,
            total_days_diff=0,
            common_snapshot=None,
            final_snapshot=None,
            aligned_by_day_df=pd.DataFrame(),
            aligned_by_ratio_df=pd.DataFrame(),
            largest_drop=LargestSwingFact(available=False),
            cross_course_ref=cross_ref,
            conclusion_level=level,
            conclusion_headline=headline,
            conclusion_detail=detail,
        )

    # Case 3: 前回回も完了済み他講座もなし（または募集前）
    return TermComparisonResult(
        mode="no_comparison",
        current=cur_series,
        previous=None,
        available_previous_terms=prev_candidates,
        common_day=0,
        total_days_diff=0,
        common_snapshot=None,
        final_snapshot=None,
        aligned_by_day_df=pd.DataFrame(),
        aligned_by_ratio_df=pd.DataFrame(),
        largest_drop=LargestSwingFact(available=False),
        cross_course_ref=cross_ref,
        conclusion_level="info",
        conclusion_headline=f"⬜ {cur_series.course_name}（{cur_series.term_id}）：比較できる過去募集データがありません",
        conclusion_detail=(
            "同一講座の前回募集回および完了済み他講座のデータがまだ登録されていないため、比較グラフは表示できません。"
            if cur_series.term_state != "募集前"
            else f"募集開始予定日（{cur_series.recruitment_start}）前のため比較データがありません。"
        ),
    )
