"""キーイベント別ファネル分析（R-1）集計・ベンチマーク・量の視点ロジック。

docs/discussion_notes.md（2026-12-06 R-1 設計確定版）の合意仕様を厳密実装:
- 気づきの 3 軸: 「段階（①フォーム遷移 / ②申込完了）× 広がり（全チャネル共通 / 単一チャネル）× 量の変化（セッション急増・不足）」
- 全体ファネル第 3 段は申込システム実数【実測】と GA4 本申込【計測】を並置し、計測率と実申込÷フォーム遷移数【実測×GA4 複合】で
  真のフォーム離脱と計測障害を切り分け可能にする（実申込÷フォーム遷移数は期間合計・週次のみ、日次非表示）。
- 量の視点（D-2026A 対応）: 募集中講座は「必要日次セッション数【推定値】＝必要日次申込数 ÷ 全体実申込CVR」と
  直近 7 日平均日次セッション数（全チャネル合計）を併記し、全講座共通で完了回平均日次セッション数【参考値】も提示する。
- GA4 イベント回数とセッション数の差は「未遷移数（差分・概算）」として扱い、厳密なセッション単位離脱数と混同しない。
- 過去募集回ベンチマークは「構造が平常かどうか」の静的比較（±2.0pt 未満は同水準扱い、最低母数未満は比較対象外）。
  同一講座の前回募集回特定ロジック（find_previous_term）は R-3 でも再利用可能な共通インターフェースとする。
- 時系列は build_channel_series_by_granularity を再利用し、各点の分母件数・低母数フラグ（< 10）・
  7 日ローリング時の選択チャネル合計日次オーバーレイ・期間内最小 7 日間（②申込完了率）の事実メモを提供する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.analytics.channel_metrics import (
    _week_start_series,
    build_channel_series_by_granularity,
    safe_div,
)
from src.analytics.constants import (
    ALL_KNOWN_CHANNELS,
    FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT,
    FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    FUNNEL_MIN_DENOMINATOR_POINT,
    GRANULARITY_DAILY,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
)


# =============================================================================
# R-1 / R-3 共通：前回募集回・完了済み募集回の特定ロジック
# =============================================================================


def find_previous_term(master_df: pd.DataFrame, term_id: str) -> pd.Series | None:
    """同一講座（course_id）における直前の募集回を返す（R-1 / R-3 共通）。

    対象募集回より recruitment_start が早い同一 course_id のうち、最も新しい募集回を返す。
    存在しない場合は None を返す。
    """
    if master_df.empty or "term_id" not in master_df.columns:
        return None
    target_rows = master_df[master_df["term_id"] == term_id]
    if target_rows.empty:
        return None
    target = target_rows.iloc[0]
    course_id = str(target["course_id"])
    target_start = str(target["recruitment_start"])

    candidates = master_df[
        (master_df["course_id"] == course_id)
        & (master_df["term_id"] != term_id)
        & (master_df["recruitment_start"] < target_start)
    ]
    if candidates.empty:
        return None

    ordered = candidates.sort_values(
        by=["recruitment_start", "recruitment_end", "term_id"],
        ascending=[False, False, False],
    )
    return ordered.iloc[0]


def find_completed_terms(
    master_df: pd.DataFrame,
    reference_date: str,
    exclude_term_id: str | None = None,
) -> pd.DataFrame:
    """基準日時点で募集終了済み（recruitment_end <= reference_date）の募集回を返す。"""
    if master_df.empty:
        return master_df.copy()
    mask = master_df["recruitment_end"] <= str(reference_date)
    if exclude_term_id is not None:
        mask = mask & (master_df["term_id"] != str(exclude_term_id))
    return master_df[mask].sort_values(
        by=["recruitment_start", "term_id"],
        ascending=[True, True],
    ).reset_index(drop=True)


# =============================================================================
# データクラス
# =============================================================================


@dataclass(frozen=True)
class FunnelBenchmarkResult:
    """R-1 静的ベンチマーク（前回募集回 または 完了済み全講座平均【参考値】）。"""

    mode: str  # "previous_term" | "completed_all" | "none"
    label: str
    is_reference_cross_course: bool
    source_term_ids: tuple[str, ...]
    previous_term_id: str | None
    previous_term_name: str | None
    overall_sessions: int
    overall_form_start: int
    overall_submit: int
    overall_form_start_rate: float | None
    overall_submit_completion_rate: float | None
    overall_cvr: float | None
    channel_rates_df: pd.DataFrame


@dataclass(frozen=True)
class FunnelVolumeContext:
    """R-1 入口ボリューム（量の視点：D-2026A 対応）。"""

    term_id: str
    is_active_term: bool
    # 選択期間・全チャネル合計の日次セッション実績
    selected_period_avg_daily_sessions: float | None
    selected_period_active_days: int
    # 募集期間全体（基準日まで・全チャネル合計）ベースの直近 7 日平均と必要日次セッション数【推定値】
    recent_7d_daily_sessions: float | None
    recent_7d_days: int
    remaining_days: int | None
    required_daily_applications: float | None
    recent_7d_daily_applications: float | None
    term_overall_actual_cvr: float | None
    required_daily_sessions_estimate: float | None  # 【推定値】必要日次申込数 ÷ 全体実申込CVR
    daily_session_gap_estimate: float | None  # 直近7日平均 - 必要日次セッション【推定値】
    daily_session_sufficiency_ratio: float | None  # 直近7日平均 ÷ 必要日次セッション【推定値】
    # 完了済み他募集回の平均日次セッション数【参考値】
    completed_avg_daily_sessions: float | None
    completed_term_count: int
    recent_7d_window_end: str | None = None


@dataclass(frozen=True)
class WorstRollingWindowFact:
    """選択期間内で ②申込完了率が最も低かった 7 日間の事実メモ（案 A）。"""

    available: bool
    window_start: str | None = None
    window_end: str | None = None
    completion_rate: float | None = None
    period_avg_rate: float | None = None
    diff_pt: float | None = None
    form_start_sum: int = 0
    submit_sum: int = 0
    note: str = ""


@dataclass
class FunnelTimeseriesBundle:
    """上下 2 段連動グラフ用の時系列データ一式（分母・低母数フラグ・日次オーバーレイ付き）。"""

    channel_series_df: pd.DataFrame
    total_series_df: pd.DataFrame
    daily_total_overlay_df: pd.DataFrame
    period_avg: dict[str, float | None]


# =============================================================================
# 1. 静的ベンチマーク構築（前回募集回 / 完了済み全講座平均【参考値】）
# =============================================================================


def build_funnel_benchmark(
    master_df: pd.DataFrame,
    term_channel_summaries_df: pd.DataFrame,
    term_id: str,
    reference_date: str,
    mode: str = "auto",
) -> FunnelBenchmarkResult:
    """静的ベンチマーク（前回募集回 または 完了済み全講座平均【参考値】）を構築する。

    mode:
      - "auto": 同一講座の前回募集回があれば "previous_term"、なければ "none"
      - "previous_term": 同一講座の前回募集回（無ければ "none"）
      - "completed_all": 完了済み募集回（対象回自身を除く）の合算【参考値】
      - "none": 比較基準なし
    """
    prev_row = find_previous_term(master_df, term_id)
    prev_tid = str(prev_row["term_id"]) if prev_row is not None else None
    prev_tname = str(prev_row["term_name"]) if prev_row is not None else None

    empty_ch = pd.DataFrame(
        columns=[
            "channel_group",
            "bench_sessions",
            "bench_form_start",
            "bench_submit",
            "bench_form_start_rate",
            "bench_submit_completion_rate",
            "bench_channel_cvr",
        ]
    )

    resolved_mode = mode
    if resolved_mode == "auto":
        resolved_mode = "previous_term" if prev_tid is not None else "none"
    elif resolved_mode == "previous_term" and prev_tid is None:
        resolved_mode = "none"

    if resolved_mode == "none":
        return FunnelBenchmarkResult(
            mode="none",
            label="比較基準なし",
            is_reference_cross_course=False,
            source_term_ids=(),
            previous_term_id=prev_tid,
            previous_term_name=prev_tname,
            overall_sessions=0,
            overall_form_start=0,
            overall_submit=0,
            overall_form_start_rate=None,
            overall_submit_completion_rate=None,
            overall_cvr=None,
            channel_rates_df=empty_ch,
        )

    if resolved_mode == "previous_term":
        assert prev_tid is not None
        target_ids = (prev_tid,)
        label = f"前回募集回（{prev_tid}）"
        is_cross = False
    else:
        completed_df = find_completed_terms(
            master_df=master_df,
            reference_date=reference_date,
            exclude_term_id=term_id,
        )
        target_ids = tuple(str(t) for t in completed_df["term_id"])
        if not target_ids:
            return FunnelBenchmarkResult(
                mode="none",
                label="比較基準なし（完了済み他募集回なし）",
                is_reference_cross_course=False,
                source_term_ids=(),
                previous_term_id=prev_tid,
                previous_term_name=prev_tname,
                overall_sessions=0,
                overall_form_start=0,
                overall_submit=0,
                overall_form_start_rate=None,
                overall_submit_completion_rate=None,
                overall_cvr=None,
                channel_rates_df=empty_ch,
            )
        label = f"完了済み他募集回の合算平均（{len(target_ids)} 回）【参考値】"
        is_cross = True

    sub = (
        term_channel_summaries_df[term_channel_summaries_df["term_id"].isin(target_ids)].copy()
        if not term_channel_summaries_df.empty
        else pd.DataFrame(
            columns=["term_id", "course_id", "channel_group", "sessions", "form_start", "application_submit"]
        )
    )
    if sub.empty:
        return FunnelBenchmarkResult(
            mode="none",
            label=f"{label}（GA4 データ未登録）",
            is_reference_cross_course=is_cross,
            source_term_ids=target_ids,
            previous_term_id=prev_tid,
            previous_term_name=prev_tname,
            overall_sessions=0,
            overall_form_start=0,
            overall_submit=0,
            overall_form_start_rate=None,
            overall_submit_completion_rate=None,
            overall_cvr=None,
            channel_rates_df=empty_ch,
        )

    # 必ず合計同士で除算（募集回やチャネルの単純平均は禁止）
    ch_agg = (
        sub.groupby("channel_group", as_index=False)
        .agg(
            bench_sessions=("sessions", "sum"),
            bench_form_start=("form_start", "sum"),
            bench_submit=("application_submit", "sum"),
        )
        .sort_values("channel_group")
        .reset_index(drop=True)
    )
    ch_agg["bench_form_start_rate"] = [
        safe_div(f, s) for f, s in zip(ch_agg["bench_form_start"], ch_agg["bench_sessions"])
    ]
    ch_agg["bench_submit_completion_rate"] = [
        safe_div(a, f) for a, f in zip(ch_agg["bench_submit"], ch_agg["bench_form_start"])
    ]
    ch_agg["bench_channel_cvr"] = [
        safe_div(a, s) for a, s in zip(ch_agg["bench_submit"], ch_agg["bench_sessions"])
    ]

    tot_s = int(ch_agg["bench_sessions"].sum())
    tot_f = int(ch_agg["bench_form_start"].sum())
    tot_a = int(ch_agg["bench_submit"].sum())

    return FunnelBenchmarkResult(
        mode=resolved_mode,
        label=label,
        is_reference_cross_course=is_cross,
        source_term_ids=target_ids,
        previous_term_id=prev_tid,
        previous_term_name=prev_tname,
        overall_sessions=tot_s,
        overall_form_start=tot_f,
        overall_submit=tot_a,
        overall_form_start_rate=safe_div(tot_f, tot_s),
        overall_submit_completion_rate=safe_div(tot_a, tot_f),
        overall_cvr=safe_div(tot_a, tot_s),
        channel_rates_df=ch_agg,
    )


# =============================================================================
# 2. 量の視点（D-2026A 対応：必要日次セッション数【推定値】＋完了回平均【参考値】）
# =============================================================================


def compute_funnel_volume_context(
    term_id: str,
    selected_period_total_sessions: int,
    selected_period_ga4_days: int,
    term_all_ch_daily_sessions_df: pd.DataFrame,
    term_overall_actual_cvr: float | None,
    progress_row: pd.Series | None,
    completed_overall_summaries_df: pd.DataFrame,
    reference_date: str,
    term_recruitment_end: str | None = None,
) -> FunnelVolumeContext:
    """入口ボリュームの診断指標（量の視点）を算出する。

    - 募集中講座の必要日次セッション数【推定値】＝ 必要日次申込数（M-3） ÷ 募集期間全体の実申込 CVR
    - 比較対象となる直近 7 日平均日次セッション数は必ず全チャネル合計で、
      終点を基準日（min(recruitment_end, reference_date)）に固定した 7 日窓 [終点-6日, 終点] で算出する。
      窓内の取得が 0 日なら過去の値で代替せず算出不可（None）とする。
    """
    sel_avg = safe_div(selected_period_total_sessions, selected_period_ga4_days)

    # 終点を min(recruitment_end, reference_date) に固定した暦日 7 日窓で算出
    eff_rec_end_str = term_recruitment_end
    if eff_rec_end_str is None and progress_row is not None:
        raw_rec_end = progress_row.get("recruitment_end")
        if raw_rec_end is not None and not pd.isna(raw_rec_end):
            eff_rec_end_str = str(raw_rec_end)
    window_end_str = (
        min(str(eff_rec_end_str), str(reference_date))
        if eff_rec_end_str
        else str(reference_date)
    )
    window_end_dt = datetime.strptime(window_end_str, "%Y-%m-%d").date()
    window_start_str = (window_end_dt - timedelta(days=6)).strftime("%Y-%m-%d")

    recent_7d_sessions: float | None = None
    recent_7d_days = 0
    if not term_all_ch_daily_sessions_df.empty:
        rec_win = term_all_ch_daily_sessions_df[
            term_all_ch_daily_sessions_df["sessions"].notna()
            & (term_all_ch_daily_sessions_df["date"] >= window_start_str)
            & (term_all_ch_daily_sessions_df["date"] <= window_end_str)
        ]
        recent_7d_days = int(len(rec_win))
        if recent_7d_days > 0:
            recent_7d_sessions = safe_div(float(rec_win["sessions"].sum()), recent_7d_days)

    # 完了済み他募集回の平均日次セッション数【参考値】（各募集回の稼働日あたり日次セッションの平均）
    completed_avg: float | None = None
    completed_count = 0
    if not completed_overall_summaries_df.empty:
        valid_comp = completed_overall_summaries_df[
            (completed_overall_summaries_df["term_id"] != str(term_id))
            & (completed_overall_summaries_df["active_days"] > 0)
        ]
        if not valid_comp.empty:
            daily_means = valid_comp["sessions"].astype(float) / valid_comp["active_days"].astype(float)
            completed_avg = float(daily_means.mean())
            completed_count = int(len(valid_comp))

    is_active = False
    remaining_days: int | None = None
    req_daily_apps: float | None = None
    rec_7d_apps: float | None = None
    req_daily_sess: float | None = None
    sess_gap: float | None = None
    sess_suff: float | None = None

    if progress_row is not None:
        term_state = progress_row.get("term_state")
        if term_state is not None and not pd.isna(term_state):
            is_active = str(term_state) == "募集中"
        else:
            is_active = bool(progress_row.get("is_active", False))
        rem_val = progress_row.get("remaining_days")
        if rem_val is not None and not pd.isna(rem_val):
            remaining_days = int(rem_val)
        req_val = progress_row.get("required_daily_pace")
        if req_val is not None and not pd.isna(req_val):
            req_daily_apps = float(req_val)
        rec_app_val = progress_row.get("recent_7d_avg")
        if rec_app_val is not None and not pd.isna(rec_app_val):
            rec_7d_apps = float(rec_app_val)

        if is_active and req_daily_apps is not None:
            if req_daily_apps <= 0.0:
                req_daily_sess = 0.0
            elif term_overall_actual_cvr is not None and term_overall_actual_cvr > 0.0:
                req_daily_sess = req_daily_apps / term_overall_actual_cvr

            if req_daily_sess is not None and recent_7d_sessions is not None:
                sess_gap = recent_7d_sessions - req_daily_sess
                sess_suff = safe_div(recent_7d_sessions, req_daily_sess) if req_daily_sess > 0 else None

    return FunnelVolumeContext(
        term_id=str(term_id),
        is_active_term=is_active,
        selected_period_avg_daily_sessions=sel_avg,
        selected_period_active_days=int(selected_period_ga4_days),
        recent_7d_daily_sessions=recent_7d_sessions,
        recent_7d_days=recent_7d_days,
        remaining_days=remaining_days,
        required_daily_applications=req_daily_apps,
        recent_7d_daily_applications=rec_7d_apps,
        term_overall_actual_cvr=term_overall_actual_cvr,
        required_daily_sessions_estimate=req_daily_sess,
        daily_session_gap_estimate=sess_gap,
        daily_session_sufficiency_ratio=sess_suff,
        completed_avg_daily_sessions=completed_avg,
        completed_term_count=completed_count,
        recent_7d_window_end=window_end_str,
    )


# =============================================================================
# 3. チャネル別ファネル比較テーブル（M-2 非重複列に特化）
# =============================================================================


def _classify_benchmark_diff(
    diff_pt: float | None,
    cur_denom: int,
    bench_denom: int | None,
    has_benchmark: bool,
    min_denom: int = FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    flat_threshold: float = FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT,
) -> tuple[float | None, str]:
    """ベンチマーク差分（±pt）と水準ラベル（上昇 / 低下 / 同水準 / 母数不足 / —）を返す。"""
    if not has_benchmark or bench_denom is None:
        return None, "—"
    if cur_denom < min_denom or bench_denom < min_denom:
        return None, "母数不足"
    if diff_pt is None or pd.isna(diff_pt):
        return None, "—"
    # 浮動小数点誤差（例: 0.29 - 0.27 = 0.01999999999999999 < 0.02）を許容して厳密境界を保つ
    if abs(float(diff_pt)) + 1e-12 < flat_threshold:
        return float(diff_pt), "同水準"
    return float(diff_pt), ("上昇" if diff_pt > 0 else "低下")


def build_channel_funnel_table(
    channel_summary_df: pd.DataFrame,
    benchmark: FunnelBenchmarkResult | None = None,
    min_benchmark_denom: int = FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    flat_threshold_pt: float = FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT,
) -> pd.DataFrame:
    """R-1 チャネル別ファネル比較テーブルを構築する。

    M-2 と重複しない分析列（未遷移数・差分概算、セッション構成比 vs 本申込構成比ギャップ、
    過去ベンチマーク比 ±pt と同水準判定）を算出する。
    """
    cols = [
        "channel_group",
        "has_ga4_data",
        "sessions",
        "form_start",
        "application_submit",
        "untransitioned_lp",
        "untransitioned_form",
        "has_count_inversion",
        "sessions_share",
        "submit_share",
        "share_gap_pt",
        "form_start_rate",
        "submit_completion_rate",
        "channel_cvr",
        "bench_form_rate",
        "bench_form_diff_pt",
        "bench_form_level",
        "bench_submit_rate",
        "bench_submit_diff_pt",
        "bench_submit_level",
    ]
    if channel_summary_df.empty:
        return pd.DataFrame(columns=cols)

    df = channel_summary_df.copy()
    has_ga4_col = "has_ga4_data" in df.columns
    ga4_valid_df = df[df["has_ga4_data"].astype(bool)] if has_ga4_col else df
    tot_sessions = float(ga4_valid_df["sessions"].sum()) if not ga4_valid_df.empty else 0.0
    tot_submit = float(ga4_valid_df["application_submit"].sum()) if not ga4_valid_df.empty else 0.0

    has_bench = benchmark is not None and benchmark.mode != "none" and not benchmark.channel_rates_df.empty
    bench_map: dict[str, dict[str, object]] = {}
    if has_bench and benchmark is not None:
        for r in benchmark.channel_rates_df.itertuples(index=False):
            bench_map[str(r.channel_group)] = {
                "sessions": int(r.bench_sessions),
                "form_start": int(r.bench_form_start),
                "form_rate": r.bench_form_start_rate,
                "submit_rate": r.bench_submit_completion_rate,
            }

    rows: list[dict[str, object]] = []
    for r in df.itertuples(index=False):
        ch = str(r.channel_group)
        ch_has_ga4 = bool(getattr(r, "has_ga4_data", True))
        if not ch_has_ga4:
            rows.append(
                {
                    "channel_group": ch,
                    "has_ga4_data": False,
                    "sessions": None,
                    "form_start": None,
                    "application_submit": None,
                    "untransitioned_lp": None,
                    "untransitioned_form": None,
                    "has_count_inversion": False,
                    "sessions_share": None,
                    "submit_share": None,
                    "share_gap_pt": None,
                    "form_start_rate": None,
                    "submit_completion_rate": None,
                    "channel_cvr": None,
                    "bench_form_rate": None,
                    "bench_form_diff_pt": None,
                    "bench_form_level": "—",
                    "bench_submit_rate": None,
                    "bench_submit_diff_pt": None,
                    "bench_submit_level": "—",
                }
            )
            continue

        s = int(r.sessions)
        f = int(r.form_start)
        a = int(r.application_submit)

        # 未遷移数（差分・概算）：不整合データで負になっても丸めず検知フラグを立てる
        un_lp = s - f
        un_form = f - a
        has_inv = (un_lp < 0) or (un_form < 0)

        s_share = safe_div(s, tot_sessions)
        a_share = safe_div(a, tot_submit)
        share_gap = (
            (a_share - s_share)
            if (a_share is not None and s_share is not None)
            else None
        )

        f_rate = r.form_start_rate if not pd.isna(r.form_start_rate) else None
        sub_rate = r.submit_completion_rate if not pd.isna(r.submit_completion_rate) else None
        c_cvr = r.channel_cvr if not pd.isna(r.channel_cvr) else None

        b_info = bench_map.get(ch)
        if b_info is not None:
            b_f_rate = b_info["form_rate"]
            b_s_rate = b_info["submit_rate"]
            raw_f_diff = (
                (float(f_rate) - float(b_f_rate))
                if (f_rate is not None and b_f_rate is not None and not pd.isna(b_f_rate))
                else None
            )
            raw_s_diff = (
                (float(sub_rate) - float(b_s_rate))
                if (sub_rate is not None and b_s_rate is not None and not pd.isna(b_s_rate))
                else None
            )
            f_diff, f_lvl = _classify_benchmark_diff(
                raw_f_diff,
                cur_denom=s,
                bench_denom=int(b_info["sessions"]),
                has_benchmark=True,
                min_denom=min_benchmark_denom,
                flat_threshold=flat_threshold_pt,
            )
            s_diff, s_lvl = _classify_benchmark_diff(
                raw_s_diff,
                cur_denom=f,
                bench_denom=int(b_info["form_start"]),
                has_benchmark=True,
                min_denom=min_benchmark_denom,
                flat_threshold=flat_threshold_pt,
            )
        else:
            b_f_rate = None
            b_s_rate = None
            f_diff, f_lvl = None, "—"
            s_diff, s_lvl = None, "—"

        rows.append(
            {
                "channel_group": ch,
                "has_ga4_data": True,
                "sessions": s,
                "form_start": f,
                "application_submit": a,
                "untransitioned_lp": un_lp,
                "untransitioned_form": un_form,
                "has_count_inversion": has_inv,
                "sessions_share": s_share,
                "submit_share": a_share,
                "share_gap_pt": share_gap,
                "form_start_rate": f_rate,
                "submit_completion_rate": sub_rate,
                "channel_cvr": c_cvr,
                "bench_form_rate": b_f_rate,
                "bench_form_diff_pt": f_diff,
                "bench_form_level": f_lvl,
                "bench_submit_rate": b_s_rate,
                "bench_submit_diff_pt": s_diff,
                "bench_submit_level": s_lvl,
            }
        )

    out = pd.DataFrame(rows, columns=cols)
    # GA4 データありを優先し、セッション数降順（主力チャネルから視認しやすい順）
    out["_sort_sess"] = pd.to_numeric(out["sessions"], errors="coerce").fillna(-1.0)
    out = out.sort_values(
        by=["has_ga4_data", "_sort_sess", "channel_group"],
        ascending=[False, False, True],
    ).drop(columns=["_sort_sess"]).reset_index(drop=True)
    return out


# =============================================================================
# 4. 時系列バンドル（分母・低母数フラグ・日次薄点オーバーレイ付き）
# =============================================================================


def _compute_rolling_7d_sum(
    dates: pd.Series,
    vals: pd.Series,
    keep_mask: pd.Series,
) -> pd.Series:
    """暦日 7 日窓の合計値（分母件数確認・低母数判定用、欠損日は NaN 保持）。"""
    dt_idx = pd.to_datetime(dates)
    val_s = pd.Series(pd.to_numeric(vals, errors="coerce").to_numpy(dtype=float), index=dt_idx)
    rolled = val_s.rolling("7D", min_periods=1).sum().to_numpy(dtype=float)
    out = pd.Series(rolled, index=dates.index, dtype=float)
    return out.where(keep_mask.to_numpy(dtype=bool), np.nan)


def build_funnel_timeseries_bundle(
    channel_daily_df: pd.DataFrame,
    granularity: str = GRANULARITY_ROLLING_7D,
    hide_unassigned: bool = True,
    display_start_date: str | None = None,
    display_end_date: str | None = None,
    gap_dates: list[str] | None = None,
    min_denom_point: int = FUNNEL_MIN_DENOMINATOR_POINT,
) -> FunnelTimeseriesBundle:
    """R-1 上下 2 段連動グラフ用の時系列バンドルを構築する。

    - 選択期間の連続暦日軸（[display_start_date, display_end_date]）で全ソース欠損の中抜け日も NaN 保持し、
      折れ線が中抜け日を跨いで補間されないようにする。
    - 既存の build_channel_series_by_granularity を再利用し、M-2 との計算一致を保証する。
    - 各時点の分母件数（denom_sessions, denom_form_start）と低母数フラグ（< min_denom_point）を付与する。
    - 7 日ローリング時のラグ補正用として、選択チャネル合計の日次生値（daily_total_overlay_df）も返す。
    """
    # 連続暦日軸から全ソース欠損の中抜け日も gap_dates に補完する
    merged_gaps: set[str] = set(gap_dates or [])
    if not channel_daily_df.empty:
        existing_dates = set(channel_daily_df["date"].astype(str).unique())
        span_start = display_start_date or min(existing_dates)
        span_end = display_end_date or max(existing_dates)
        if span_start <= span_end:
            full_calendar = [
                d.strftime("%Y-%m-%d") for d in pd.date_range(span_start, span_end, freq="D")
            ]
            for d_str in full_calendar:
                if d_str not in existing_dates:
                    merged_gaps.add(d_str)
    merged_gap_list = sorted(merged_gaps)

    ch_series, tot_series, period_avg = build_channel_series_by_granularity(
        channel_daily_df=channel_daily_df,
        granularity=granularity,
        hide_unassigned=hide_unassigned,
        display_start_date=display_start_date,
        gap_dates=merged_gap_list,
    )

    empty_overlay = pd.DataFrame(
        columns=[
            "date",
            "denom_sessions",
            "denom_form_start",
            "form_start_rate",
            "submit_completion_rate",
            "is_low_n_form",
            "is_low_n_submit",
        ]
    )
    if channel_daily_df.empty:
        for df_t in (ch_series, tot_series):
            df_t["denom_sessions"] = np.nan
            df_t["denom_form_start"] = np.nan
            df_t["is_low_n_form"] = False
            df_t["is_low_n_submit"] = False
        return FunnelTimeseriesBundle(
            channel_series_df=ch_series,
            total_series_df=tot_series,
            daily_total_overlay_df=empty_overlay,
            period_avg=period_avg,
        )

    work = channel_daily_df.copy()
    if hide_unassigned and "Unassigned" in work["channel_group"].unique():
        non_u = work[work["channel_group"] != "Unassigned"]
        if not non_u.empty:
            work = non_u.copy()

    valid_ga4 = work[work["sessions"].notna()]
    gap_set = set(merged_gap_list)
    all_dates = sorted(set(work["date"].unique()) | gap_set)

    # 選択チャネル合計の日次集計（オーバーレイおよび合計分母の基準）
    if not valid_ga4.empty:
        tot_daily = (
            valid_ga4.groupby("date", as_index=False)
            .agg(
                sessions=("sessions", "sum"),
                form_start=("form_start", "sum"),
                application_submit=("application_submit", "sum"),
            )
            .sort_values("date")
            .reset_index(drop=True)
        )
        tot_daily = pd.merge(
            pd.DataFrame({"date": all_dates}),
            tot_daily,
            on="date",
            how="left",
        )
    else:
        tot_daily = pd.DataFrame(
            {
                "date": all_dates,
                "sessions": [np.nan] * len(all_dates),
                "form_start": [np.nan] * len(all_dates),
                "application_submit": [np.nan] * len(all_dates),
            }
        )

    # 選択チャネル合計の日次生値オーバーレイ（表示期間内のみ）
    overlay_src = (
        tot_daily[tot_daily["date"] >= display_start_date].copy()
        if display_start_date
        else tot_daily.copy()
    )
    overlay_df = pd.DataFrame(
        {
            "date": overlay_src["date"],
            "denom_sessions": overlay_src["sessions"],
            "denom_form_start": overlay_src["form_start"],
            "form_start_rate": [
                safe_div(f, s) if pd.notna(s) else np.nan
                for f, s in zip(overlay_src["form_start"], overlay_src["sessions"])
            ],
            "submit_completion_rate": [
                safe_div(a, f) if pd.notna(s) else np.nan
                for a, f, s in zip(
                    overlay_src["application_submit"],
                    overlay_src["form_start"],
                    overlay_src["sessions"],
                )
            ],
        }
    ).reset_index(drop=True)
    overlay_df["is_low_n_form"] = overlay_df["denom_sessions"].notna() & (
        overlay_df["denom_sessions"] < min_denom_point
    )
    overlay_df["is_low_n_submit"] = overlay_df["denom_form_start"].notna() & (
        overlay_df["denom_form_start"] < min_denom_point
    )

    # 粒度別の分母件数（チャネル別・合計）を算出して ch_series / tot_series へ結合
    if granularity == GRANULARITY_WEEKLY:
        scope = work[work["date"] >= display_start_date].copy() if display_start_date else work.copy()
        scope["week_start"] = _week_start_series(scope["date"])
        ch_denom_rows = []
        for (wk, ch), grp in scope.groupby(["week_start", "channel_group"], sort=True):
            g_ok = grp[grp["sessions"].notna()]
            ch_denom_rows.append(
                {
                    "date": str(wk),
                    "channel_group": str(ch),
                    "denom_sessions": float(g_ok["sessions"].sum()) if not g_ok.empty else np.nan,
                    "denom_form_start": float(g_ok["form_start"].sum()) if not g_ok.empty else np.nan,
                }
            )
        ch_denom_df = pd.DataFrame(ch_denom_rows) if ch_denom_rows else pd.DataFrame(
            columns=["date", "channel_group", "denom_sessions", "denom_form_start"]
        )

        tot_scope = overlay_src.copy()
        tot_scope["week_start"] = _week_start_series(tot_scope["date"])
        tot_denom_rows = []
        for wk, grp in tot_scope.groupby("week_start", sort=True):
            g_ok = grp[grp["sessions"].notna()]
            tot_denom_rows.append(
                {
                    "date": str(wk),
                    "denom_sessions": float(g_ok["sessions"].sum()) if not g_ok.empty else np.nan,
                    "denom_form_start": float(g_ok["form_start"].sum()) if not g_ok.empty else np.nan,
                }
            )
        tot_denom_df = pd.DataFrame(tot_denom_rows) if tot_denom_rows else pd.DataFrame(
            columns=["date", "denom_sessions", "denom_form_start"]
        )
    elif granularity == GRANULARITY_DAILY:
        scope = work[work["date"] >= display_start_date].copy() if display_start_date else work.copy()
        ch_denom_df = (
            scope[["date", "channel_group", "sessions", "form_start"]]
            .rename(columns={"sessions": "denom_sessions", "form_start": "denom_form_start"})
            .drop_duplicates(subset=["date", "channel_group"])
        )
        tot_denom_df = overlay_df[["date", "denom_sessions", "denom_form_start"]].copy()
    else:
        # GRANULARITY_ROLLING_7D: 暦日 7 日窓合計を分母件数とする
        ch_parts: list[pd.DataFrame] = []
        for ch, grp in work.sort_values(["channel_group", "date"]).groupby("channel_group", sort=False):
            keep = grp["sessions"].notna()
            part = pd.DataFrame(
                {
                    "date": grp["date"],
                    "channel_group": str(ch),
                    "denom_sessions": _compute_rolling_7d_sum(grp["date"], grp["sessions"], keep),
                    "denom_form_start": _compute_rolling_7d_sum(grp["date"], grp["form_start"], keep),
                }
            )
            if display_start_date:
                part = part[part["date"] >= display_start_date]
            ch_parts.append(part)
        ch_denom_df = (
            pd.concat(ch_parts, ignore_index=True)
            if ch_parts
            else pd.DataFrame(columns=["date", "channel_group", "denom_sessions", "denom_form_start"])
        )

        keep_tot = tot_daily["sessions"].notna()
        tot_denom_df = pd.DataFrame(
            {
                "date": tot_daily["date"],
                "denom_sessions": _compute_rolling_7d_sum(tot_daily["date"], tot_daily["sessions"], keep_tot),
                "denom_form_start": _compute_rolling_7d_sum(tot_daily["date"], tot_daily["form_start"], keep_tot),
            }
        )
        if display_start_date:
            tot_denom_df = tot_denom_df[tot_denom_df["date"] >= display_start_date].reset_index(drop=True)

    ch_out = pd.merge(ch_series, ch_denom_df, on=["date", "channel_group"], how="left")
    ch_out["is_low_n_form"] = ch_out["denom_sessions"].notna() & (
        ch_out["denom_sessions"] < min_denom_point
    )
    ch_out["is_low_n_submit"] = ch_out["denom_form_start"].notna() & (
        ch_out["denom_form_start"] < min_denom_point
    )

    tot_out = pd.merge(tot_series, tot_denom_df, on="date", how="left")
    tot_out["is_low_n_form"] = tot_out["denom_sessions"].notna() & (
        tot_out["denom_sessions"] < min_denom_point
    )
    tot_out["is_low_n_submit"] = tot_out["denom_form_start"].notna() & (
        tot_out["denom_form_start"] < min_denom_point
    )

    return FunnelTimeseriesBundle(
        channel_series_df=ch_out,
        total_series_df=tot_out,
        daily_total_overlay_df=overlay_df,
        period_avg=period_avg,
    )


# =============================================================================
# 5. 期間内で ②申込完了率が最も低かった 7 日間の事実メモ（案 A）
# =============================================================================


def find_lowest_completion_7d_window(
    channel_daily_df: pd.DataFrame,
    display_start_date: str,
    display_end_date: str | None = None,
    hide_unassigned: bool = True,
    min_form_start: int = FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    min_active_days: int = 5,
) -> WorstRollingWindowFact:
    """選択期間内で ②申込完了率（7 日合算）が最も低かった 7 日間を事実として抽出する。

    - しきい値アラート（O-1）とはせず、事実と期間平均比（±pt）の 1 行メモとして返す。
    - 選択期間の連続暦日軸 [display_start_date, display_end_date] 上の各暦日を終点として
      7 日窓 [終点-6日, 終点] を評価するため、終日が欠損していても有効日数条件（>= min_active_days）
      を満たす窓を見落とさない。
    """
    if channel_daily_df.empty:
        return WorstRollingWindowFact(
            available=False,
            note="対象期間の GA4 データがありません。",
        )

    work = channel_daily_df[channel_daily_df["date"] >= str(display_start_date)].copy()
    if display_end_date is not None:
        work = work[work["date"] <= str(display_end_date)].copy()
    if hide_unassigned and "Unassigned" in work["channel_group"].unique():
        non_u = work[work["channel_group"] != "Unassigned"]
        if not non_u.empty:
            work = non_u.copy()

    valid = work[work["sessions"].notna()]
    if valid.empty:
        return WorstRollingWindowFact(
            available=False,
            note="有効な GA4 データがありません。",
        )

    daily = (
        valid.groupby("date", as_index=False)
        .agg(
            form_start=("form_start", "sum"),
            application_submit=("application_submit", "sum"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    if len(daily) < min_active_days:
        return WorstRollingWindowFact(
            available=False,
            note="7 日間ローリングの最低値を確認するには 7 日以上の期間を選択してください。",
        )

    period_avg = safe_div(float(daily["application_submit"].sum()), float(daily["form_start"].sum()))
    start_bound = datetime.strptime(str(display_start_date), "%Y-%m-%d").date()
    end_bound_str = display_end_date or str(daily["date"].iloc[-1])
    end_bound = datetime.strptime(str(end_bound_str), "%Y-%m-%d").date()
    if (end_bound - start_bound).days + 1 < 7:
        return WorstRollingWindowFact(
            available=False,
            note="7 日間ローリングの最低値を確認するには 7 日以上の期間を選択してください。",
        )

    daily_map: dict[str, tuple[int, int]] = {
        str(r.date): (int(r.form_start), int(r.application_submit))
        for r in daily.itertuples(index=False)
    }

    best: tuple[float, str, str, int, int] | None = None
    cur_end = start_bound + timedelta(days=6)
    while cur_end <= end_bound:
        cur_start = cur_end - timedelta(days=6)
        active_cnt = 0
        f_sum = 0
        a_sum = 0
        for offset in range(7):
            d_str = (cur_start + timedelta(days=offset)).strftime("%Y-%m-%d")
            rec = daily_map.get(d_str)
            if rec is not None:
                active_cnt += 1
                f_sum += rec[0]
                a_sum += rec[1]
        if active_cnt >= min_active_days and f_sum >= min_form_start:
            rate = a_sum / float(f_sum)
            if best is None or rate < best[0]:
                best = (
                    rate,
                    cur_start.strftime("%Y-%m-%d"),
                    cur_end.strftime("%Y-%m-%d"),
                    f_sum,
                    a_sum,
                )
        cur_end += timedelta(days=1)

    if best is None:
        return WorstRollingWindowFact(
            available=False,
            note="7 日以上の連続窓（または十分なフォーム遷移件数）がないため、最小 7 日間を算出していません。",
        )

    rate, w_start_str, w_end_str, f_sum, a_sum = best
    diff_pt = (rate - period_avg) if period_avg is not None else None
    avg_txt = f"（期間平均 {period_avg * 100:.1f}% 比 {diff_pt * 100:+.1f}pt）" if (
        period_avg is not None and diff_pt is not None
    ) else ""
    note = (
        f"参考（事実）：選択期間内で ②申込完了率（7日合算）が最も低かった 7 日間は "
        f"{w_start_str}〜{w_end_str} の {rate * 100:.1f}%{avg_txt} "
        f"（フォーム遷移 {f_sum:,} 件 → GA4 本申込 {a_sum:,} 件）"
    )
    return WorstRollingWindowFact(
        available=True,
        window_start=w_start_str,
        window_end=w_end_str,
        completion_rate=rate,
        period_avg_rate=period_avg,
        diff_pt=diff_pt,
        form_start_sum=f_sum,
        submit_sum=a_sum,
        note=note,
    )
