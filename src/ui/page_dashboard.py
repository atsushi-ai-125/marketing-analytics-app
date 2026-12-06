"""画面 2：流入チャネル別時系列ダッシュボード（M-2）。

重要設計原則（合意事項 + M-5 検証後リファクタリング反映）:
- SQL プッシュダウン（選択講座・選択期間のみ取得）＋結果キャッシュ＋ `@st.fragment` 部分再描画＋
  日次詳細テーブル遅延描画により、50 万〜100 万行規模でも快適な応答性を確保する。
- 上部の共通フィルタ（①講座・②期間）の直下にセクション A（講座全体サマリー：全チャネル合計・実測ベース）を配置し、
  その下に「③ 流入チャネル絞り込み」「④ グラフの表示粒度（共通）」と変化の当たり付け・セクション B・C を配置する。
- 画面 2 共通の集計粒度切替（7 日ローリング合算［デフォルト］ / 週次集計 / 日次［詳細］）を 1 箇所に統合し、
  7 日ローリング合算は単純な日次率平均ではなく「直近 7 日合計分子 ÷ 直近 7 日合計分母（欠損日両側除外・欠損日空白保持）」で算出する。
- セクション B は「全体→個別」の 2 段階表示（セッション＝積み上げ面デフォルト、CVR＝選択チャネル合計太線＋期間平均点線＋薄めの個別線）とし、
  セクション C は主指標（GA4 本申込ベース CPA）と補助指標（媒体申告 CV ベース CPA）をタブで分離し期間平均点線と欠損縦帯を併記する。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.channel_metrics import (
    DashboardAnalysisResult,
    build_channel_series_by_granularity,
    build_paid_cpa_series_by_granularity,
    build_platform_cpa_series_by_granularity,
    compute_change_highlights,
)
from src.analytics.constants import (
    ALL_KNOWN_CHANNELS,
    BADGE_ACTUAL,
    BADGE_ACTUAL_X_GA4,
    BADGE_AD_ACTUAL,
    BADGE_CPA_GA4,
    BADGE_CPA_PLATFORM,
    BADGE_GA4,
    BADGE_MEASUREMENT_RATE,
    CHANNEL_COLOR_MAP,
    GRANULARITY_DAILY,
    GRANULARITY_LABELS,
    GRANULARITY_OPTIONS,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
    LABEL_MISSING,
    LABEL_NOT_APPLICABLE,
    LABEL_NOT_CALCULABLE,
    PLATFORM_COLOR_MAP,
)
from src.ui.components import (
    fmt_float,
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_pct_pt,
    get_active_db_path,
    get_shared_channels,
    get_shared_date_range,
    get_shared_granularity,
    get_shared_include_out,
    load_dashboard_analysis_cached,
    load_sidebar_context_cached,
    load_term_filter_meta_cached,
    render_conclusion_banner,
    render_empty_db_guide,
    render_page_guide,
    render_section_footer,
    render_section_header,
    sanitize_date_range_state,
    save_shared_channels,
    save_shared_date_range,
    save_shared_granularity,
    save_shared_include_out,
)

PAGE_ID_DASHBOARD = "dashboard"


def _str_to_date(val: str) -> date:
    return datetime.strptime(val, "%Y-%m-%d").date()


def _parse_date_range_selection(date_val: object) -> tuple[str | None, str | None]:
    """st.date_input の戻り値（2日タプル・1日タプル・単日・空タプル・None）を安全に解釈する。"""
    start_str: str | None = None
    end_str: str | None = None
    if isinstance(date_val, (tuple, list)):
        if len(date_val) == 2 and isinstance(date_val[0], date) and isinstance(date_val[1], date):
            start_str = date_val[0].strftime("%Y-%m-%d")
            end_str = date_val[1].strftime("%Y-%m-%d")
        elif len(date_val) == 1 and isinstance(date_val[0], date):
            start_str = end_str = date_val[0].strftime("%Y-%m-%d")
    elif isinstance(date_val, date):
        start_str = end_str = date_val.strftime("%Y-%m-%d")

    if start_str is not None and end_str is not None and start_str > end_str:
        start_str, end_str = end_str, start_str
    return start_str, end_str


def _format_cpa_cell(value: object, status: str) -> str:
    if value is None or pd.isna(value):
        return status
    return fmt_jpy(value)


def _add_missing_date_markers(fig: go.Figure, missing_dates: list[str]) -> None:
    """CPA 折れ線グラフ上に広告データ欠損日を灰色の縦帯＋ラベルで明示する（PDF 静止画対策）。"""
    for idx, d_str in enumerate(missing_dates):
        dt = datetime.strptime(d_str, "%Y-%m-%d")
        x0 = dt - timedelta(hours=12)
        x1 = dt + timedelta(hours=12)
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(148, 163, 184, 0.28)",
            line_width=1,
            line_dash="dot",
            line_color="#64748b",
            annotation_text="欠損" if idx < 5 else None,
            annotation_position="top",
            annotation_font_size=11,
            annotation_font_color="#475569",
        )


def _compute_safe_out_of_period_bounds(
    term_row: pd.Series,
    master_df: pd.DataFrame,
    lp_min_date: str | None,
    lp_max_date: str | None,
    eff_rec_end: str,
) -> tuple[str, str]:
    """同一 LP の別募集回と重ならない範囲で「募集期間外」の選択可能下限・上限日を算出する。"""
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])
    term_id = str(term_row["term_id"])
    lp = str(term_row["landing_page"])

    min_avail = min(rec_start, lp_min_date) if lp_min_date else rec_start
    max_avail = max(eff_rec_end, lp_max_date) if lp_max_date else eff_rec_end

    others = master_df[(master_df["landing_page"] == lp) & (master_df["term_id"] != term_id)]
    if not others.empty:
        prev_ends = [
            str(r.recruitment_end)
            for r in others.itertuples(index=False)
            if str(r.recruitment_end) < rec_start
        ]
        if prev_ends:
            prev_limit = (_str_to_date(max(prev_ends)) + timedelta(days=1)).strftime("%Y-%m-%d")
            min_avail = max(min_avail, min(prev_limit, rec_start))

        next_starts = [
            str(r.recruitment_start)
            for r in others.itertuples(index=False)
            if str(r.recruitment_start) > rec_end
        ]
        if next_starts:
            next_limit = (_str_to_date(min(next_starts)) - timedelta(days=1)).strftime("%Y-%m-%d")
            max_avail = min(max_avail, max(next_limit, eff_rec_end))

    return min_avail, max(min_avail, max_avail)


def _granularity_suffix(granularity: str, is_sessions: bool = False) -> str:
    if granularity == GRANULARITY_ROLLING_7D:
        return "（7日ローリング1日平均）" if is_sessions else "（7日ローリング合算）"
    if granularity == GRANULARITY_WEEKLY:
        return "（週次合計）" if is_sessions else "（週次合算）"
    return "（日次）"


def _split_contiguous_valid_segments(df: pd.DataFrame, value_col: str) -> list[pd.DataFrame]:
    """NaN（欠損日）を境目に連続した有効区間へ分割する（積み上げ面グラフの欠損跨ぎ防止用）。"""
    if df.empty:
        return []
    ordered = df.sort_values("date").reset_index(drop=True)
    valid = ordered[value_col].notna().tolist()
    segments: list[pd.DataFrame] = []
    seg_start: int | None = None
    for idx, is_ok in enumerate(valid):
        if is_ok and seg_start is None:
            seg_start = idx
        elif not is_ok and seg_start is not None:
            segments.append(ordered.iloc[seg_start:idx])
            seg_start = None
    if seg_start is not None:
        segments.append(ordered.iloc[seg_start:])
    return segments


def _has_isolated_valid_point(y_series: pd.Series) -> bool:
    """有効値が 1 点のみ、または前後に欠損が挟まれた孤立点がある場合に True を返す。"""
    valid = pd.to_numeric(y_series, errors="coerce").notna().tolist()
    n = len(valid)
    for idx, is_ok in enumerate(valid):
        if not is_ok:
            continue
        prev_ok = idx > 0 and valid[idx - 1]
        next_ok = idx + 1 < n and valid[idx + 1]
        if not prev_ok and not next_ok:
            return True
    return False


def render_page_dashboard(
    on_go_import: Callable[[], None],
    on_open_funnel: Callable[[str], None] | None = None,
) -> None:
    """画面 2：流入チャネル別時系列ダッシュボードを描画する。"""
    st.title("📈 流入チャネル別 時系列ダッシュボード")

    db_path = get_active_db_path()
    ctx = load_sidebar_context_cached(str(db_path))
    summary: dict[str, object] = ctx["summary"]  # type: ignore[assignment]
    if not summary.get("has_core_data"):
        render_empty_db_guide(on_go_import)
        return

    render_page_guide(
        summary="講座ごとの確定申込数・チャネル別推移・広告コスパ（CPA）を 1 画面で確認するダッシュボードです。",
        steps=[
            ("1. 講座全体の成績", "確定申込数と全体 CVR"),
            ("2. 直近の変化", "直近 7 日で悪化した指標の有無"),
            ("3. チャネル別の推移", "流入数と 3 段階申込率"),
            ("4. 広告コスパ (CPA)", "広告 1 件獲得あたりの費用"),
        ],
    )

    master_df: pd.DataFrame = ctx["master"]  # type: ignore[assignment]
    ref_date = str(summary["reference_date"])

    # --- 共通フィルター（① 講座 ・ ② 集計期間：全セクションに連動、R-1 と状態共有） ---
    term_ids = list(master_df["term_id"])
    term_labels = {
        str(r.term_id): f"{r.course_name} ({r.term_id}｜{r.recruitment_start}〜{r.recruitment_end})"
        for r in master_df.itertuples(index=False)
    }

    just_entered = st.session_state.get("last_rendered_page") != PAGE_ID_DASHBOARD
    st.session_state["last_rendered_page"] = PAGE_ID_DASHBOARD

    if "pending_term_id" in st.session_state:
        pending_tid = st.session_state.pop("pending_term_id")
        if pending_tid in term_ids:
            st.session_state["dashboard_term_select"] = pending_tid
            st.session_state["selected_term_id"] = pending_tid

    default_term = st.session_state.get("selected_term_id")
    if (
        just_entered
        or "dashboard_term_select" not in st.session_state
        or st.session_state["dashboard_term_select"] not in term_ids
    ):
        st.session_state["dashboard_term_select"] = (
            default_term if default_term in term_ids else term_ids[0]
        )

    start_str: str | None = None
    end_str: str | None = None

    with st.container(border=True, key="card_dash_filter_top"):
        f_col1, f_col2 = st.columns([3, 2])
        with f_col1:
            selected_term_id = st.selectbox(
                "① 講座（募集回）を選択",
                options=term_ids,
                format_func=lambda tid: term_labels[tid],
                key="dashboard_term_select",
            )
            st.session_state["selected_term_id"] = selected_term_id

        term_row = master_df[master_df["term_id"] == selected_term_id].iloc[0]
        course_id = str(term_row["course_id"])
        course_name = str(term_row["course_name"])
        lp = str(term_row["landing_page"])
        rec_start = str(term_row["recruitment_start"])
        rec_end = str(term_row["recruitment_end"])
        eff_rec_end = min(rec_end, ref_date) if rec_start <= ref_date else rec_end

        # インデックス検索で選択 LP・募集回のメタ情報のみ高速取得
        filter_meta = load_term_filter_meta_cached(
            str(db_path),
            course_id=course_id,
            term_id=selected_term_id,
            landing_page=lp,
            rec_start=rec_start,
            eff_rec_end=eff_rec_end,
        )
        lp_min_date: str | None = filter_meta["lp_min_date"]  # type: ignore[assignment]
        lp_max_date: str | None = filter_meta["lp_max_date"]  # type: ignore[assignment]
        lp_channels: list[str] = filter_meta["lp_channels"]  # type: ignore[assignment]
        common_max: str | None = filter_meta["common_max_date"]  # type: ignore[assignment]

        # 初期終了日は、GA4 と申込の両方が揃っている共通最新日に合わせる（電卓検算との一致優先）
        default_end = max(rec_start, eff_rec_end)
        if common_max and rec_start <= common_max <= default_end:
            default_end = common_max

        include_out_key = f"include_out_{selected_term_id}"
        if just_entered or include_out_key not in st.session_state:
            st.session_state[include_out_key] = get_shared_include_out(selected_term_id)
        include_out_current = bool(st.session_state.get(include_out_key, False))
        if include_out_current:
            min_avail, max_avail = _compute_safe_out_of_period_bounds(
                term_row=term_row,
                master_df=master_df,
                lp_min_date=lp_min_date,
                lp_max_date=lp_max_date,
                eff_rec_end=max(rec_start, eff_rec_end),
            )
        else:
            min_avail = rec_start
            max_avail = max(rec_start, eff_rec_end)

        date_key = f"date_range_{selected_term_id}_{include_out_current}"
        shared_range = get_shared_date_range(
            term_id=selected_term_id,
            include_out=include_out_current,
            min_avail=min_avail,
            max_avail=max_avail,
            default_start=rec_start,
            default_end=default_end,
        )
        sanitize_date_range_state(
            widget_key=date_key,
            min_avail=min_avail,
            max_avail=max_avail,
            fallback_range=shared_range,
            force_reset=just_entered,
        )

        with f_col2:
            date_val = st.date_input(
                "② 集計期間を選択",
                min_value=_str_to_date(min_avail),
                max_value=_str_to_date(max_avail),
                key=date_key,
            )
            start_str, end_str = _parse_date_range_selection(date_val)
            save_shared_date_range(selected_term_id, include_out_current, start_str, end_str)

        new_include_out = st.checkbox(
            "募集期間外のトラフィックも含めて期間選択可能にする（デフォルト OFF）",
            key=include_out_key,
            help="募集期間外は申込フォーム閉鎖中のため本申込 0 件です。同一 LP を使う別募集回の期間は混入防止のため自動で除外されます。",
        )
        save_shared_include_out(selected_term_id, bool(new_include_out))

    if start_str is None or end_str is None:
        st.info("集計期間が未選択です。上の **「② 集計期間を選択」** から開始日・終了日を選択してください。")
        return

    # セクション A 用カード（③ チャネル絞り込みより上に配置し「動かない」誤認を防ぐ）
    sec_a_container = st.container(border=True, key="card_dash_sec_a")

    # --- ③ 流入チャネル絞り込み ＋ ④ 共通の集計粒度切替（セクション B・C 共通） ---
    available_channels = sorted(
        set(lp_channels).union(set(ALL_KNOWN_CHANNELS))
        if lp_channels
        else set(ALL_KNOWN_CHANNELS),
        key=lambda c: ALL_KNOWN_CHANNELS.index(c) if c in ALL_KNOWN_CHANNELS else 999,
    )
    ch_key = f"channels_{selected_term_id}"
    if just_entered or ch_key not in st.session_state:
        st.session_state[ch_key] = get_shared_channels(selected_term_id, available_channels)

    gran_key = "dashboard_granularity_radio"
    if just_entered or gran_key not in st.session_state:
        shared_g = get_shared_granularity()
        st.session_state[gran_key] = (
            shared_g if shared_g in GRANULARITY_OPTIONS else GRANULARITY_ROLLING_7D
        )

    with st.container(border=True, key="card_dash_filter_channel"):
        ch_col, gr_col = st.columns([3, 2])
        with ch_col:
            selected_channels = st.multiselect(
                "③ 流入チャネルで絞り込み（下の変化サマリー・セクション B・C に連動）",
                options=available_channels,
                key=ch_key,
            )
            save_shared_channels(selected_term_id, selected_channels)
        with gr_col:
            granularity = st.radio(
                "④ グラフの表示粒度（セクション B・C 共通）",
                options=list(GRANULARITY_OPTIONS),
                format_func=lambda g: GRANULARITY_LABELS[g],
                horizontal=True,
                key=gran_key,
                help=(
                    "7 日ローリング合算は単純な日次率の平均ではなく「直近 7 日合計分子 ÷ 直近 7 日合計分母」で算出します"
                    "（欠損日は両側除外・欠損当日は空白保持）。"
                ),
            )
            save_shared_granularity(granularity)
        gran_caption_slot = st.empty()

    res = load_dashboard_analysis_cached(
        str(db_path),
        term_id=selected_term_id,
        start_date=start_str,
        end_date=end_str,
        selected_channels=tuple(selected_channels),
        reference_date=ref_date,
    )

    if granularity == GRANULARITY_ROLLING_7D:
        partial_note = (
            " ※先頭最大 6 日間は募集開始日以降の累積窓で算出しています。"
            if res.has_partial_rolling_head
            else " ※選択期間の開始日前（同募集回内・最大 6 日前）も含めて 7 日窓を算出しています。"
        )
        gran_caption_slot.caption(
            "表示中：**7 日ローリング合算** — CVR・CPA は「直近 7 日合計分子 ÷ 直近 7 日合計分母」（欠損日両側除外・欠損当日は空白保持）、"
            f"セッション数は共通稼働日基準の直近 7 日 1 日あたり平均で表示しています。{partial_note}"
        )
    elif granularity == GRANULARITY_WEEKLY:
        gran_caption_slot.caption(
            "表示中：**週次集計（月曜始まり）** — CVR・CPA は週合計分子 ÷ 週合計分母（欠損日両側除外）、セッション数は週合計で表示しています。"
        )
    else:
        gran_caption_slot.caption(
            "表示中：**日次（詳細）** — 各日の生値を表示しています（分母 0・欠損日は算出不可／欠損としてプロットしません）。"
        )

    period_label = f"{start_str}〜{end_str}"

    # =========================================================================
    # セクション A：講座全体サマリー（申込システム実数ベース・全チャネル合計）
    # =========================================================================
    with sec_a_container:
        if res.overall.includes_out_of_period:
            extra_msg = (
                f"（同一 LP の他募集回に属する {res.overall.excluded_other_term_ga4_days} 日分は混入防止のため自動除外済み）"
                if res.overall.excluded_other_term_ga4_days > 0
                else ""
            )
            st.warning(
                f"選択期間（{period_label}）に**募集期間外（{rec_start}〜{rec_end} の外）**が含まれています。"
                f"募集期間外は申込フォーム閉鎖中のため、CVR が低く表示されます。{extra_msg}"
            )

        render_section_header(
            title=f"1. 講座全体の成績（{course_name} / {selected_term_id}｜{period_label}｜全チャネル合計）",
            badges=[BADGE_ACTUAL, BADGE_ACTUAL_X_GA4, BADGE_AD_ACTUAL],
            box_variant="actual",
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        apps_display = (
            "未取得（—）"
            if res.overall.actual_applications is None
            else fmt_int(res.overall.actual_applications)
        )
        k1.metric(
            "実申込数",
            apps_display,
            help="申込システムの確定実数（真値）。申込 CSV 未登録の場合は未取得（—）と表示します。",
        )
        sess_display = (
            fmt_int(res.overall.total_sessions)
            if res.overall.has_ga4_data
            else "未取得（—）"
        )
        k2.metric(
            "合計セッション【GA4】",
            sess_display,
            help="選択期間・全流入チャネル合計の GA4 セッション数（LP 到達）。GA4 未取得の場合は未取得（—）と表示します。",
        )
        k3.metric(
            "全体実申込 CVR",
            fmt_pct(res.overall.overall_actual_cvr, 2, LABEL_NOT_CALCULABLE),
            help=(
                "計算式: 申込システム実数 ÷ GA4 合計セッション数（募集期間外セッションも含み、募集期間内の片側欠損日のみ除外）。"
                if res.overall.includes_out_of_period
                else "計算式: 申込システム実数 ÷ GA4 合計セッション数（両データ共通日で照合）。下のチャネル別 GA4 CVR とは定義が異なります。"
            ),
        )
        ad_cost_display = (
            LABEL_MISSING
            if res.overall.total_ad_cost_jpy is None
            else fmt_jpy(res.overall.total_ad_cost_jpy)
        )
        k4.metric(
            "総広告費",
            ad_cost_display,
            help="選択期間の広告実績合計費用。全稼働日が広告欠損・未登録の場合は欠損（—）と表示します。",
        )
        k5.metric(
            "GA4 計測率",
            fmt_pct(res.overall.ga4_measurement_rate, 1, LABEL_NOT_CALCULABLE),
            help="計算式: 期間累計 GA4 本申込数 ÷ 期間累計申込システム実数（両データ共通日で照合）。通常 85〜92% 程度になります。",
        )

        notes_a: list[str] = [
            "定義：全体実申込 CVR ＝ 実申込数 ÷ 合計セッション ／ GA4 計測率 ＝ GA4 本申込数 ÷ 実申込数"
        ]
        if res.overall.actual_applications is None:
            notes_a.append("⚠️ 選択期間の申込実績 CSV が未登録のため、実申込数・全体実申込 CVR・GA4 計測率は算出していません。")
        elif res.overall.date_mismatch_days > 0:
            if res.overall.includes_out_of_period:
                notes_a.append(
                    f"⚠️ GA4 と申込の対象日ズレ（{res.overall.date_mismatch_days} 日）を除外し、"
                    f"全体実申込 CVR は募集期間外セッションも含む整合集合、GA4 計測率は共通 {res.overall.common_days} 日分で算出しています。"
                )
            else:
                notes_a.append(
                    f"⚠️ GA4 と申込実績で対象日が一致しない日が {res.overall.date_mismatch_days} 日あるため、"
                    f"全体実申込 CVR・GA4 計測率は両データ共通 {res.overall.common_days} 日分で算出しています。"
                )
        elif res.overall.includes_out_of_period:
            notes_a.append(
                "ℹ️ 募集期間外を含む選択のため、全体実申込 CVR の分母には期間外セッション（申込 0 件前提）も含んでいます（GA4 計測率は共通日ベース）。"
            )
        if res.overall.total_ad_cost_jpy is None:
            notes_a.append("⚠️ 選択期間は広告データ欠損・未登録のため、総広告費は 0 補完せず「欠損（—）」としています。")
        elif res.overall.ad_cost_missing_days > 0:
            notes_a.append(f"⚠️ 総広告費は広告欠損日（{res.overall.ad_cost_missing_days} 日）を除いた集計値です。")
        if (
            res.overall.ga4_measurement_rate is not None
            and res.overall.ga4_measurement_rate > 1.0
        ):
            notes_a.append(
                "ℹ️ 短期間では計測タイミングのズレにより GA4 計測率が 100% を超える場合があります。"
            )
        render_section_footer(
            short_note="  \n".join(notes_a),
            popover_label="❓ 補足・定義",
            popover_md=(
                "- **データ元の分離**：本セクションの申込数・全体 CVR は申込システム確定実数（真値）ベース、下のチャネル別セクションは GA4 計測値ベースです（混同防止のため分離表示）。\n"
                "- **全チャネル合計固定**：下の「③ 流入チャネルで絞り込み」を変更しても、講座全体の確定成績としてここは変動しません。\n"
                "- **GA4 計測率**：Cookie 同意等の影響で、通常は 85〜92% 程度になります（週次内訳は下の折りたたみ参照）。"
            ),
        )

        _render_weekly_measurement_expander(res.overall.weekly_measurement_df)

    # =========================================================================
    # 変化の当たり付け（ミニ診断サマリー：直近 7 日 vs その前 7 日）
    # =========================================================================
    with st.container(border=True, key="card_dash_highlights"):
        _render_change_highlights(res, course_name, start_str, end_str, selected_channels)

    # =========================================================================
    # セクション B・C（それぞれ独立した白カード ＋ @st.fragment で部分再描画）
    # =========================================================================
    with st.container(border=True, key="card_dash_sec_b"):
        _render_section_b(
            res,
            course_name,
            period_label,
            granularity,
            on_open_funnel=(
                (lambda: on_open_funnel(selected_term_id)) if on_open_funnel is not None else None
            ),
        )

    with st.container(border=True, key="card_dash_sec_c"):
        _render_section_c_fragment(res, course_name, period_label, selected_channels, granularity)


@st.fragment
def _render_weekly_measurement_expander(weekly_df: pd.DataFrame) -> None:
    """週次 GA4 計測率テーブルを遅延描画するフラグメント。"""
    with st.expander(f"🔎 {BADGE_MEASUREMENT_RATE} 週次 GA4 計測率と日次ズレに関する補足", expanded=False):
        st.caption(
            "1 日単位では計測タイミングのズレやばらつきにより一時的に GA4 本申込数が申込システム実数を上回る（100% 超）日があります。"
            "誤読を防ぐため、計測率は両データが存在する共通日のみで週次・期間累計算出しています。"
        )
        if weekly_df.empty:
            st.write("表示対象の週次データがありません。")
            return
        if st.checkbox(
            "週次 GA4 計測率テーブルを表示する",
            value=False,
            key="dashboard_show_weekly_measurement_tbl",
        ):
            wk_disp = weekly_df.copy()
            wk_disp["週開始日"] = wk_disp["week_start"]
            wk_disp["共通日数"] = wk_disp["common_days"].map(lambda v: f"{int(v)} 日")
            wk_disp["片側欠損日"] = wk_disp["mismatch_days"].map(lambda v: f"{int(v)} 日")
            wk_disp["申込実数"] = wk_disp["actual_applications"].map(
                lambda v: "未取得（—）" if pd.isna(v) else fmt_int(v)
            )
            wk_disp["GA4本申込"] = wk_disp["ga4_submit"].map(
                lambda v: "未取得（—）" if pd.isna(v) else fmt_int(v)
            )
            wk_disp["週次GA4計測率"] = wk_disp["measurement_rate"].map(
                lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)
            )
            st.dataframe(
                wk_disp[
                    ["週開始日", "共通日数", "片側欠損日", "申込実数", "GA4本申込", "週次GA4計測率"]
                ],
                width="stretch",
                hide_index=True,
            )


def _render_change_highlights(
    res: DashboardAnalysisResult,
    course_name: str,
    start_date: str,
    end_date: str,
    selected_channels: list[str] | None = None,
) -> None:
    """選択期間内の直近変化から、最初に確認すべき箇所の当たりを付けるミニ診断カード。"""
    hl = compute_change_highlights(
        channel_daily_df=res.channel_daily_df,
        paid_cpa_daily_df=res.paid_cpa_daily_df,
        start_date=start_date,
        end_date=end_date,
        selected_channels=selected_channels,
    )
    render_section_header(
        title=f"2. 直近の変化チェック（{hl.comparison_label}｜{course_name}）",
        badges=[BADGE_GA4, BADGE_CPA_GA4],
        box_variant="ga4",
    )
    if not hl.available:
        st.caption(hl.headline_note)
        return

    comparable_map = [
        ("セッション", hl.sessions_change_pct is not None),
        ("①遷移率", hl.form_start_rate_diff_pt is not None),
        ("②完了率", hl.submit_completion_rate_diff_pt is not None),
        ("有料CPA", hl.paid_cpa_change_pct is not None),
    ]
    comp_ok_names = [name for name, ok in comparable_map if ok]
    comp_na_names = [name for name, ok in comparable_map if not ok]
    scope_suffix = (
        f"（比較済み：{'・'.join(comp_ok_names)} ／ 比較不可・対象外：{'・'.join(comp_na_names)}）"
        if comp_na_names
        else ""
    )

    if hl.headline_note.startswith("注目ポイント："):
        render_conclusion_banner(
            level="warning",
            headline=f"🟡 {hl.headline_note}",
            detail=f"比較期間：{hl.recent_range} vs {hl.prev_range}{scope_suffix}",
        )
    else:
        render_conclusion_banner(
            level="ok",
            headline=f"🟢 {hl.comparison_label}の比較可能指標で大きな悪化サインは検知されていません",
            detail=f"比較期間：{hl.recent_range} vs {hl.prev_range}{scope_suffix}",
        )

    h1, h2, h3, h4 = st.columns(4)
    sess_delta = (
        f"{hl.sessions_change_pct * 100:+.1f}%"
        if hl.sessions_change_pct is not None
        else None
    )
    h1.metric(
        "1日平均セッション",
        fmt_float(hl.recent_daily_sessions, 1, " /日"),
        delta=sess_delta,
        help=f"比較元（{hl.prev_range}）：{fmt_float(hl.prev_daily_sessions, 1, ' /日')}",
    )
    h2.metric(
        "① フォーム遷移率",
        fmt_pct(hl.recent_form_start_rate, 2, LABEL_NOT_CALCULABLE),
        delta=fmt_signed_pct_pt(hl.form_start_rate_diff_pt, 1)
        if hl.form_start_rate_diff_pt is not None
        else None,
        help=f"比較元（{hl.prev_range}）：{fmt_pct(hl.prev_form_start_rate, 2, LABEL_NOT_CALCULABLE)}",
    )
    h3.metric(
        "② 申込完了率",
        fmt_pct(hl.recent_submit_completion_rate, 2, LABEL_NOT_CALCULABLE),
        delta=fmt_signed_pct_pt(hl.submit_completion_rate_diff_pt, 1)
        if hl.submit_completion_rate_diff_pt is not None
        else None,
        help=f"比較元（{hl.prev_range}）：{fmt_pct(hl.prev_submit_completion_rate, 2, LABEL_NOT_CALCULABLE)}",
    )
    cpa_delta = (
        f"{hl.paid_cpa_diff_jpy:+,.0f}円 ({hl.paid_cpa_change_pct * 100:+.1f}%)"
        if hl.paid_cpa_diff_jpy is not None and hl.paid_cpa_change_pct is not None
        else None
    )
    h4.metric(
        "有料全体 主指標 CPA",
        fmt_jpy(hl.recent_paid_cpa, LABEL_NOT_CALCULABLE),
        delta=cpa_delta,
        delta_color="inverse",
        help=f"比較元（{hl.prev_range}）：{fmt_jpy(hl.prev_paid_cpa, LABEL_NOT_CALCULABLE)}（上昇は悪化・低下は改善）",
    )

    render_section_footer(
        short_note=f"比較期間：{hl.recent_range} vs {hl.prev_range}｜率は合計分子÷合計分母、CPA は欠損日両側除外",
        popover_label="❓ 判定基準",
        popover_md=(
            "- **注目ポイントの目安**：②申込完了率 -3.0pt 以下、①フォーム遷移率 -2.0pt 以下、有料 CPA +20% 以上、日次セッション -15% 以下の変化を自動ハイライトします。\n"
            "- **注意点**：直近 7 日間と直前 7 日間の比較のため、募集期間の中盤に起きた過去イベントは下の 7 日ローリンググラフで確認します。"
        ),
    )


def _render_section_b(
    res: DashboardAnalysisResult,
    course_name: str,
    period_label: str,
    granularity: str,
    on_open_funnel: Callable[[], None] | None = None,
) -> None:
    """セクション B：流入チャネル別アクセス・3 段階 CVR（すべて GA4 計測値）。

    グラフ 1（セッション）とグラフ 2（CVR）を個別の @st.fragment に分離し、
    片方の操作時にもう片方のグラフを再描画しない設計とする。
    """
    render_section_header(
        title=f"3. 流入チャネル別のアクセスと申込率（{course_name}｜{period_label}）",
        badges=[BADGE_GA4],
        box_variant="ga4",
    )

    if res.channel_daily_df.empty:
        st.warning("選択した条件に該当する GA4 データがありません。チャネルまたは期間を見直してください。")
        return

    ch_src_df = (
        res.rolling_channel_daily_df
        if granularity == GRANULARITY_ROLLING_7D and not res.rolling_channel_daily_df.empty
        else res.channel_daily_df
    )
    _render_section_b_sessions_fragment(
        ch_src_df, granularity, res.overall.start_date, res.calendar_gap_dates
    )
    _render_section_b_cvr_fragment(
        ch_src_df, granularity, res.overall.start_date, res.calendar_gap_dates
    )
    if on_open_funnel is not None:
        if st.button(
            "🔍 段階別に詳しく見る（ファネル分析へ）",
            key="dashboard_open_funnel_btn",
            help="選択中の講座・期間・チャネル・粒度のまま、R-1 ファネル分析画面（上下 2 段連動推移・構成比ギャップ・入口ボリューム診断）を開きます。",
        ):
            on_open_funnel()
            st.rerun()

    # -------------------------------------------------------------------------
    # チャネル別期間集計表（常設）＋ 日次詳細テーブル（遅延描画フラグメント）
    # -------------------------------------------------------------------------
    st.subheader(f"流入チャネル別 期間集計表 {BADGE_GA4}")
    ch_tbl = pd.DataFrame(
        {
            "流入チャネル": res.channel_summary_df["channel_group"],
            "セッション": res.channel_summary_df["sessions"].map(fmt_int),
            "フォーム遷移": res.channel_summary_df["form_start"].map(fmt_int),
            "本申込": res.channel_summary_df["application_submit"].map(fmt_int),
            "①フォーム遷移率": res.channel_summary_df["form_start_rate"].map(
                lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
            ),
            "②申込完了率": res.channel_summary_df["submit_completion_rate"].map(
                lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
            ),
            "③全体CVR": res.channel_summary_df["channel_cvr"].map(
                lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
            ),
            "広告費": [
                (LABEL_MISSING if pd.isna(c) and s == LABEL_MISSING else fmt_jpy(c))
                if is_p
                else LABEL_NOT_APPLICABLE
                for c, is_p, s in zip(
                    res.channel_summary_df["cost_jpy"],
                    res.channel_summary_df["is_paid"],
                    res.channel_summary_df["cpa_status"],
                )
            ],
            "主指標 CPA": [
                _format_cpa_cell(v, s)
                for v, s in zip(
                    res.channel_summary_df["cpa_ga4"],
                    res.channel_summary_df["cpa_status"],
                )
            ],
        }
    )
    st.dataframe(ch_tbl, width="stretch", hide_index=True)

    _render_channel_daily_expander_fragment(res.channel_daily_df)

    render_section_footer(
        short_note="本セクションの申込数・CVR はすべて GA4 計測値（申込システム実数より約 9〜14% 少）／ 率は対象窓の合計分子÷合計分母",
        popover_label="❓ 補足・定義",
        popover_md=(
            "- **1. 講座全体の成績との違い**：上の全体成績は申込システム確定実数ベース、ここは GA4 計測値ベースです（チャネル別比較・段階別離脱の特定用）。\n"
            "- **3 段階の定義**：①フォーム遷移率＝`form_start ÷ sessions` ／ ②申込完了率＝`application_submit ÷ form_start` ／ ③全体CVR＝`application_submit ÷ sessions`。\n"
            "- **単純平均の禁止**：期間集計・週次・7 日ローリングはいずれも対象窓の合計同士で除算しています。"
        ),
    )

    with st.expander("📘 CVR 2 系統の定義・使い分けリファレンス", expanded=False):
        st.markdown(
            """
            | 区分 | 指標名 | 計算式 | データ元 | 役割 |
            |---|---|---|---|---|
            | **セクション A** | 全体実申込 CVR `【実測×GA4複合】` | `申込システム実数 ÷ GA4合計セッション` | `applications_daily` ÷ `ga4_daily` | 目標達成・経営判断用の正確な全体効率 |
            | **セクション B** | ① フォーム遷移率 `【GA4計測値】` | `keyEvents_form_start ÷ sessions` | `ga4_daily` | LP〜申込ボタン押下の効率比較 |
            | **セクション B** | ② 申込完了率 `【GA4計測値】` | `keyEvents_application_submit ÷ keyEvents_form_start` | `ga4_daily` | フォーム遷移後の離脱・障害切り分け |
            | **セクション B** | ③ チャネル全体 CVR `【GA4計測値】` | `keyEvents_application_submit ÷ sessions` | `ga4_daily` | チャネル別のトータル効率比較 |

            ※ 期間集計・週次集計・7 日ローリング合算 CVR は日次 CVR の単純平均ではなく、すべて **`対象窓の合計分子 ÷ 対象窓の合計分母`** で算出しています。
            """
        )


@st.fragment
def _render_section_b_sessions_fragment(
    channel_daily_df: pd.DataFrame,
    granularity: str,
    display_start_date: str,
    gap_dates: list[str],
) -> None:
    """グラフ 1：流入チャネル別アクセス数（デフォルト：積み上げ面、任意で折れ線切替）。"""
    sess_mode = st.radio(
        "アクセス数グラフの表示形式",
        options=["積み上げ面（全体＋構成比・推奨）", "チャネル別折れ線"],
        horizontal=True,
        index=0,
        key="dashboard_sessions_chart_mode",
    )
    sess_series, _, _ = build_channel_series_by_granularity(
        channel_daily_df,
        granularity=granularity,
        hide_unassigned=False,
        display_start_date=display_start_date,
        gap_dates=gap_dates,
    )
    sess_y_label = (
        "週次合計セッション数"
        if granularity == GRANULARITY_WEEKLY
        else ("1日平均セッション数（7日窓）" if granularity == GRANULARITY_ROLLING_7D else "セッション数 (LP到達)")
    )
    sess_title = (
        f"流入チャネル別 アクセス数（セッション数）推移{_granularity_suffix(granularity, is_sessions=True)} {BADGE_GA4}"
    )

    ordered_channels = [
        ch for ch in ALL_KNOWN_CHANNELS if ch in set(sess_series["channel_group"].unique())
    ] + [
        ch for ch in sorted(sess_series["channel_group"].unique()) if ch not in ALL_KNOWN_CHANNELS
    ]

    if sess_mode.startswith("積み上げ面"):
        fig_sess = go.Figure()
        for ch in ordered_channels:
            sub = sess_series[sess_series["channel_group"] == ch].sort_values("date")
            color = CHANNEL_COLOR_MAP.get(ch, "#64748b")
            # 欠損日（NaN）の前後で連続区間へ分割し、積み上げ面が欠損日をまたがないように描画する
            segments = _split_contiguous_valid_segments(sub, "sessions")
            for seg_idx, seg in enumerate(segments):
                seg_mode = "lines+markers" if len(seg) == 1 else "lines"
                fig_sess.add_trace(
                    go.Scatter(
                        x=seg["date"],
                        y=seg["sessions"],
                        mode=seg_mode,
                        name=ch,
                        legendgroup=ch,
                        showlegend=(seg_idx == 0),
                        stackgroup=f"seg_{seg_idx}",
                        line=dict(width=0.8, color=color),
                        fillcolor=color,
                        connectgaps=False,
                        hovertemplate=f"{ch}: %{{y:,.1f}}<extra></extra>"
                        if granularity == GRANULARITY_ROLLING_7D
                        else f"{ch}: %{{y:,.0f}}<extra></extra>",
                    )
                )
        fig_sess.update_layout(
            title=dict(text=sess_title, x=0.0, xanchor="left"),
            xaxis_title="週開始日" if granularity == GRANULARITY_WEEKLY else None,
            yaxis_title=sess_y_label,
            hovermode="x unified",
            height=380,
            margin=dict(t=55, b=85, l=45, r=20),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.26 if granularity == GRANULARITY_WEEKLY else -0.18,
                xanchor="center",
                x=0.5,
                title_text="",
            ),
        )
    else:
        fig_sess = go.Figure()
        for ch in ordered_channels:
            sub = sess_series[sess_series["channel_group"] == ch].sort_values("date")
            need_markers = (granularity == GRANULARITY_WEEKLY) or _has_isolated_valid_point(sub["sessions"])
            fig_sess.add_trace(
                go.Scatter(
                    x=sub["date"],
                    y=sub["sessions"],
                    mode="lines+markers" if need_markers else "lines",
                    name=ch,
                    line=dict(color=CHANNEL_COLOR_MAP.get(ch, "#64748b"), width=2.0),
                    connectgaps=False,
                    hovertemplate=f"{ch}: %{{y:,.1f}}<extra></extra>"
                    if granularity == GRANULARITY_ROLLING_7D
                    else f"{ch}: %{{y:,.0f}}<extra></extra>",
                )
            )
        fig_sess.update_layout(
            title=dict(text=sess_title, x=0.0, xanchor="left"),
            xaxis_title="週開始日" if granularity == GRANULARITY_WEEKLY else None,
            yaxis_title=sess_y_label,
            hovermode="x unified",
            height=380,
            margin=dict(t=55, b=85, l=45, r=20),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.26 if granularity == GRANULARITY_WEEKLY else -0.18,
                xanchor="center",
                x=0.5,
                title_text="",
            ),
        )
    st.plotly_chart(fig_sess, width="stretch", config={"displaylogo": False})


@st.fragment
def _render_section_b_cvr_fragment(
    channel_daily_df: pd.DataFrame,
    granularity: str,
    display_start_date: str,
    gap_dates: list[str],
) -> None:
    """グラフ 2：3 段階 CVR 推移（選択チャネル合計太線 ＋ 期間平均点線 ＋ 個別チャネル補助線）。"""
    cvr_stage_map = {
        "① フォーム遷移率（LP→フォーム）": (
            "form_start_rate",
            "計算式：フォーム遷移数 ÷ セッション数（LP の訴求力・流入の質）",
        ),
        "② 申込完了率（フォーム→本申込）": (
            "submit_completion_rate",
            "計算式：GA4 本申込数 ÷ フォーム遷移数（フォーム画面での離脱・障害検知）",
        ),
        "③ チャネル全体 CVR（LP→本申込）": (
            "channel_cvr",
            "計算式：GA4 本申込数 ÷ セッション数（LP 到達から本申込完了までのトータル転換率）",
        ),
    }
    selected_cvr_label = st.radio(
        "表示する CVR の段階を選択（すべて GA4 計測値）",
        options=list(cvr_stage_map.keys()),
        horizontal=True,
        key="dashboard_cvr_stage_radio",
    )
    cvr_col, cvr_desc = cvr_stage_map[selected_cvr_label]

    opt_c1, opt_c2 = st.columns([2, 2])
    with opt_c1:
        hide_unassigned_cvr = st.checkbox(
            "少量チャネル（Unassigned）をグラフから除外（ノイズ軽減）",
            value=True,
            key="dashboard_hide_unassigned_cvr",
            help="Unassigned は分母が小さく日次 CVR が 0%〜100% に乱高下しやすいため、グラフ上のみ除外します（下の集計表には表示されます）。",
        )
    with opt_c2:
        show_individual_cvr = st.checkbox(
            "個別チャネル線を背景に重ねて表示",
            value=True,
            key="dashboard_show_individual_cvr",
            help="OFF にすると選択チャネル合計（太線）と期間平均点線のみ表示し、全体の異常変化に集中できます。",
        )

    cvr_series, cvr_total, cvr_period_avg = build_channel_series_by_granularity(
        channel_daily_df,
        granularity=granularity,
        hide_unassigned=hide_unassigned_cvr,
        display_start_date=display_start_date,
        gap_dates=gap_dates,
    )

    avg_val = cvr_period_avg.get(cvr_col)
    avg_txt = f" ／ 選択チャネル合計の期間平均：**{avg_val * 100:.2f}%**" if avg_val is not None else ""
    st.caption(
        f"{cvr_desc}{avg_txt} ／ ※太線（濃紺）が選択チャネル合計、点線が期間平均です。分母 0・欠損日はプロットしません。"
    )

    fig_cvr = go.Figure()
    n_ind_channels = int(cvr_series["channel_group"].nunique()) if not cvr_series.empty else 0
    # 1〜3 チャネルに絞り込んだ深掘り時は個別線を濃く太くし、4 本以上は薄めの補助線にしてノイズを抑制
    ind_width = 2.2 if n_ind_channels <= 3 else 1.3
    ind_opacity = 0.85 if n_ind_channels <= 3 else 0.40

    if show_individual_cvr and not cvr_series.empty:
        ind_channels = [
            ch for ch in ALL_KNOWN_CHANNELS if ch in set(cvr_series["channel_group"].unique())
        ] + [
            ch for ch in sorted(cvr_series["channel_group"].unique()) if ch not in ALL_KNOWN_CHANNELS
        ]
        for ch in ind_channels:
            sub = cvr_series[cvr_series["channel_group"] == ch].sort_values("date")
            y_pct = pd.to_numeric(sub[cvr_col], errors="coerce") * 100.0
            ind_mode = (
                "lines+markers"
                if (granularity == GRANULARITY_WEEKLY or _has_isolated_valid_point(y_pct))
                else "lines"
            )
            fig_cvr.add_trace(
                go.Scatter(
                    x=sub["date"],
                    y=y_pct,
                    mode=ind_mode,
                    name=ch,
                    opacity=ind_opacity,
                    line=dict(color=CHANNEL_COLOR_MAP.get(ch, "#64748b"), width=ind_width),
                    connectgaps=False,
                    hovertemplate=f"{ch}: %{{y:.1f}}%<extra></extra>",
                )
            )

    # 主役：選択チャネル合計（太線・濃紺）
    if not cvr_total.empty:
        tot_y_pct = pd.to_numeric(cvr_total[cvr_col], errors="coerce") * 100.0
        tot_mode = (
            "lines+markers"
            if (granularity == GRANULARITY_WEEKLY or _has_isolated_valid_point(tot_y_pct))
            else "lines"
        )
        fig_cvr.add_trace(
            go.Scatter(
                x=cvr_total["date"],
                y=tot_y_pct,
                mode=tot_mode,
                name="選択チャネル合計（全体）",
                line=dict(color="#0f172a", width=3.5),
                connectgaps=False,
                hovertemplate="選択チャネル合計: %{y:.1f}%<extra></extra>",
            )
        )

    # 基準線：期間平均の水平点線（背景付きラベルで折れ線との重なり時も可読性を確保）
    if avg_val is not None:
        avg_pct = avg_val * 100.0
        fig_cvr.add_hline(
            y=avg_pct,
            line_dash="dot",
            line_color="#475569",
            line_width=1.5,
            annotation_text=f"期間平均 {avg_pct:.1f}%",
            annotation_position="top right",
            annotation_font_color="#334155",
            annotation_font_size=11,
            annotation_bgcolor="rgba(255, 255, 255, 0.88)",
        )

    fig_cvr.update_layout(
        title=dict(
            text=f"流入チャネル別 {selected_cvr_label}{_granularity_suffix(granularity)} {BADGE_GA4}",
            x=0.0,
            xanchor="left",
        ),
        xaxis_title="週開始日" if granularity == GRANULARITY_WEEKLY else None,
        yaxis_title="CVR (%)",
        hovermode="x unified",
        height=400,
        margin=dict(t=55, b=90, l=45, r=20),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.26 if granularity == GRANULARITY_WEEKLY else -0.18,
            xanchor="center",
            x=0.5,
            title_text="",
        ),
    )
    st.plotly_chart(fig_cvr, width="stretch", config={"displaylogo": False})


@st.fragment
def _render_channel_daily_expander_fragment(channel_daily_df: pd.DataFrame) -> None:
    """チャネル別日次詳細テーブルを遅延描画するフラグメント。"""
    with st.expander("📋 チャネル別 日次詳細テーブル（GA4）を開く", expanded=False):
        if st.checkbox(
            f"チャネル別 日次詳細テーブル（{len(channel_daily_df):,} 行）を表示する",
            value=False,
            key="dashboard_show_channel_daily_tbl",
        ):
            d_tbl = pd.DataFrame(
                {
                    "日付": channel_daily_df["date"],
                    "流入チャネル": channel_daily_df["channel_group"],
                    "セッション": [
                        LABEL_MISSING if m else fmt_int(v)
                        for v, m in zip(
                            channel_daily_df["sessions"],
                            channel_daily_df["is_ga4_missing"],
                        )
                    ],
                    "フォーム遷移": [
                        LABEL_MISSING if m else fmt_int(v)
                        for v, m in zip(
                            channel_daily_df["form_start"],
                            channel_daily_df["is_ga4_missing"],
                        )
                    ],
                    "GA4本申込": [
                        LABEL_MISSING if m else fmt_int(v)
                        for v, m in zip(
                            channel_daily_df["application_submit"],
                            channel_daily_df["is_ga4_missing"],
                        )
                    ],
                    "①フォーム遷移率": channel_daily_df["form_start_rate"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                    "②申込完了率": channel_daily_df["submit_completion_rate"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                    "③全体CVR": channel_daily_df["channel_cvr"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                }
            )
            st.dataframe(d_tbl, width="stretch", hide_index=True)


@st.fragment
def _render_section_c_fragment(
    res: DashboardAnalysisResult,
    course_name: str,
    period_label: str,
    selected_channels: list[str] | None,
    granularity: str,
) -> None:
    """セクション C：広告 CPA 分析（主指標：チャネル別 ／ 補助指標：媒体別・部分再描画）。"""
    render_section_header(
        title=f"4. 広告の獲得コスト効率：CPA（{course_name}｜{period_label}）",
        badges=[BADGE_CPA_GA4, BADGE_CPA_PLATFORM],
        box_variant="cpa",
    )

    visible_missing_ad_dates = res.missing_ads.affected_dates_for_channels(selected_channels)
    ga4_missing_dates_in_paid = (
        sorted(res.paid_cpa_daily_df.loc[res.paid_cpa_daily_df["is_ga4_missing"], "date"].unique())
        if not res.paid_cpa_daily_df.empty and "is_ga4_missing" in res.paid_cpa_daily_df.columns
        else []
    )
    if visible_missing_ad_dates:
        st.warning(
            f"⚠️ **広告実績データの欠損日を検知しました**（対象日：`{', '.join(visible_missing_ad_dates)}`）。  \n"
            "ルールに従い 0 補完は行わず、日次・7日ローリングでは欠損日を **「欠損（—）／空白」** とし、"
            "期間集計・週次・7日ローリング合算 CPA は **欠損日の広告費（分子）と GA4 本申込数（分母）の両方を除外** して算出しています。"
        )
    if ga4_missing_dates_in_paid:
        st.warning(
            f"⚠️ **GA4 データの欠損日を検知しました**（対象日：`{', '.join(ga4_missing_dates_in_paid)}`）。  \n"
            "広告費は記録されていますが同日の GA4 データが欠損しているため、期間・ローリング CPA の算出からは両側除外しています。"
        )

    tab_main, tab_sub = st.tabs(
        [
            f"主指標：有料チャネル別 CPA {BADGE_CPA_GA4}",
            f"補助指標：広告媒体別 CPA (Google / Meta / X) {BADGE_CPA_PLATFORM}",
        ]
    )

    with tab_main:
        st.caption(
            "計算式: `広告費 ÷ GA4 有料本申込数`（Google広告 → Paid Search、Meta広告＋X広告 → Paid Social）。"
            "媒体間の重複カウントを避けて比較できる一方、GA4 計測漏れ（約 10%）のぶん CPA は実態よりやや高めに表示されます。"
        )
        if res.paid_cpa_daily_df.empty:
            st.info("選択中のチャネルまたは期間に有料広告チャネル（Paid Search / Paid Social）のデータがありません。")
        else:
            paid_src_df = (
                res.rolling_paid_cpa_daily_df
                if granularity == GRANULARITY_ROLLING_7D and not res.rolling_paid_cpa_daily_df.empty
                else res.paid_cpa_daily_df
            )
            cpa_main_plot, _, period_avg_main = build_paid_cpa_series_by_granularity(
                paid_src_df,
                granularity=granularity,
                display_start_date=res.overall.start_date,
                gap_dates=res.calendar_gap_dates,
            )
            has_valid_main_cpa = bool(cpa_main_plot["cpa_ga4"].notna().any())
            if not has_valid_main_cpa:
                st.info(
                    "選択期間は広告データ欠損（または GA4 本申込 0 件）のため、CPA 推移グラフを表示できません。"
                )
            else:
                fig_cpa_main = go.Figure()
                for ch, grp in cpa_main_plot.groupby("channel_group", sort=True):
                    sub = grp.sort_values("date")
                    need_markers = (granularity != GRANULARITY_ROLLING_7D) or _has_isolated_valid_point(sub["cpa_ga4"])
                    fig_cpa_main.add_trace(
                        go.Scatter(
                            x=sub["date"],
                            y=sub["cpa_ga4"],
                            mode="lines+markers" if need_markers else "lines",
                            name=str(ch),
                            line=dict(color=CHANNEL_COLOR_MAP.get(str(ch), "#64748b"), width=2.5),
                            connectgaps=False,
                            hovertemplate=f"{ch}: ¥%{{y:,.0f}}<extra></extra>",
                        )
                    )
                if period_avg_main is not None:
                    fig_cpa_main.add_hline(
                        y=period_avg_main,
                        line_dash="dot",
                        line_color="#475569",
                        line_width=1.5,
                        annotation_text=f"有料全体 期間平均 {fmt_jpy(period_avg_main)}",
                        annotation_position="top right",
                        annotation_font_color="#334155",
                        annotation_font_size=11,
                        annotation_bgcolor="rgba(255, 255, 255, 0.85)",
                    )
                marker_dates = sorted(
                    set(visible_missing_ad_dates)
                    | set(ga4_missing_dates_in_paid)
                    | set(res.calendar_gap_dates)
                )
                if marker_dates and granularity != GRANULARITY_WEEKLY:
                    _add_missing_date_markers(fig_cpa_main, marker_dates)
                fig_cpa_main.update_layout(
                    title=dict(
                        text=f"有料チャネル別 CPA 推移{_granularity_suffix(granularity)} {BADGE_CPA_GA4}",
                        x=0.0,
                        xanchor="left",
                    ),
                    xaxis_title="週開始日" if granularity == GRANULARITY_WEEKLY else None,
                    yaxis_title="CPA (円)",
                    hovermode="x unified",
                    height=375,
                    margin=dict(t=55, b=80, l=45, r=20),
                    legend=dict(
                        orientation="h",
                        yanchor="top",
                        y=-0.26 if granularity == GRANULARITY_WEEKLY else -0.18,
                        xanchor="center",
                        x=0.5,
                        title_text="",
                    ),
                )
                st.plotly_chart(fig_cpa_main, width="stretch", config={"displaylogo": False})

            paid_sum_tbl = pd.DataFrame(
                {
                    "有料チャネル": res.paid_cpa_summary_df["channel_group"],
                    "広告費合計（欠損日除外後）": res.paid_cpa_summary_df["cost_jpy"].map(fmt_jpy),
                    "GA4本申込（欠損日除外後）": res.paid_cpa_summary_df[
                        "cpa_denominator_ga4_submit"
                    ].map(fmt_int),
                    "除外した欠損日数": res.paid_cpa_summary_df["excluded_missing_days"].map(
                        lambda v: f"{int(v)} 日"
                    ),
                    "期間 CPA": [
                        _format_cpa_cell(v, s)
                        for v, s in zip(
                            res.paid_cpa_summary_df["cpa_ga4"],
                            res.paid_cpa_summary_df["cpa_status"],
                        )
                    ],
                }
            )
            st.dataframe(paid_sum_tbl, width="stretch", hide_index=True)

            with st.expander("📋 有料チャネル別 日次 CPA テーブルを開く", expanded=False):
                if st.checkbox(
                    f"有料チャネル別 日次 CPA テーブル（{len(res.paid_cpa_daily_df):,} 行）を表示する",
                    value=False,
                    key="dashboard_show_paid_cpa_daily_tbl",
                ):
                    paid_d_tbl = pd.DataFrame(
                        {
                            "日付": res.paid_cpa_daily_df["date"],
                            "有料チャネル": res.paid_cpa_daily_df["channel_group"],
                            "広告費": [
                                LABEL_MISSING if m else fmt_jpy(c)
                                for c, m in zip(
                                    res.paid_cpa_daily_df["cost_jpy"],
                                    res.paid_cpa_daily_df["is_ad_missing"],
                                )
                            ],
                            "GA4本申込": [
                                LABEL_MISSING if gm else fmt_int(v)
                                for v, gm in zip(
                                    res.paid_cpa_daily_df["application_submit"],
                                    res.paid_cpa_daily_df["is_ga4_missing"],
                                )
                            ],
                            "日次 CPA": [
                                _format_cpa_cell(v, s)
                                for v, s in zip(
                                    res.paid_cpa_daily_df["cpa_ga4"],
                                    res.paid_cpa_daily_df["cpa_status"],
                                )
                            ],
                        }
                    )
                    st.dataframe(paid_d_tbl, width="stretch", hide_index=True)

    with tab_sub:
        st.caption(
            "計算式: `広告費 ÷ 媒体申告 CV`。GA4 では分離できない **Meta 広告と X 広告の比較** に有効です。"
            "各媒体のアトリビューション重複・推定補完・クリック日基準集計などにより、媒体申告 CV は GA4 有料本申込より 1.12〜1.20 倍多く出やすく、"
            "主指標 CPA より安めに表示される点にご注意ください。"
        )
        if res.platform_daily_df.empty:
            st.info("選択中のチャネルまたは期間に広告媒体データがありません。")
        else:
            plat_src_df = (
                res.rolling_platform_daily_df
                if granularity == GRANULARITY_ROLLING_7D and not res.rolling_platform_daily_df.empty
                else res.platform_daily_df
            )
            cpa_sub_plot, _, period_avg_sub = build_platform_cpa_series_by_granularity(
                plat_src_df,
                granularity=granularity,
                display_start_date=res.overall.start_date,
                gap_dates=res.calendar_gap_dates,
            )
            has_valid_sub_cpa = bool(cpa_sub_plot["cpa_platform"].notna().any())
            if not has_valid_sub_cpa:
                st.info(
                    "選択期間は広告データ欠損（または媒体申告 CV 0 件）のため、媒体 CPA 推移グラフを表示できません。"
                )
            else:
                fig_cpa_sub = go.Figure()
                for plat, grp in cpa_sub_plot.groupby("platform", sort=True):
                    sub = grp.sort_values("date")
                    need_markers = (granularity != GRANULARITY_ROLLING_7D) or _has_isolated_valid_point(sub["cpa_platform"])
                    fig_cpa_sub.add_trace(
                        go.Scatter(
                            x=sub["date"],
                            y=sub["cpa_platform"],
                            mode="lines+markers" if need_markers else "lines",
                            name=str(plat),
                            line=dict(color=PLATFORM_COLOR_MAP.get(str(plat), "#64748b"), width=2.5),
                            connectgaps=False,
                            hovertemplate=f"{plat}: ¥%{{y:,.0f}}<extra></extra>",
                        )
                    )
                if period_avg_sub is not None:
                    fig_cpa_sub.add_hline(
                        y=period_avg_sub,
                        line_dash="dot",
                        line_color="#475569",
                        line_width=1.5,
                        annotation_text=f"全媒体 期間平均 {fmt_jpy(period_avg_sub)}",
                        annotation_position="top right",
                        annotation_font_color="#334155",
                        annotation_font_size=11,
                        annotation_bgcolor="rgba(255, 255, 255, 0.85)",
                    )
                sub_marker_dates = sorted(
                    set(visible_missing_ad_dates) | set(res.calendar_gap_dates)
                )
                if sub_marker_dates and granularity != GRANULARITY_WEEKLY:
                    _add_missing_date_markers(fig_cpa_sub, sub_marker_dates)
                fig_cpa_sub.update_layout(
                    title=dict(
                        text=f"広告媒体別 CPA 推移{_granularity_suffix(granularity)} {BADGE_CPA_PLATFORM}",
                        x=0.0,
                        xanchor="left",
                    ),
                    xaxis_title="週開始日" if granularity == GRANULARITY_WEEKLY else None,
                    yaxis_title="媒体 CPA (円)",
                    hovermode="x unified",
                    height=375,
                    margin=dict(t=55, b=80, l=45, r=20),
                    legend=dict(
                        orientation="h",
                        yanchor="top",
                        y=-0.26 if granularity == GRANULARITY_WEEKLY else -0.18,
                        xanchor="center",
                        x=0.5,
                        title_text="",
                    ),
                )
                st.plotly_chart(fig_cpa_sub, width="stretch", config={"displaylogo": False})

            plat_sum_tbl = pd.DataFrame(
                {
                    "広告媒体": res.platform_summary_df["platform"],
                    "対応チャネル": res.platform_summary_df["mapped_channel"],
                    "対象日数": res.platform_summary_df["recorded_days"].map(
                        lambda v: f"{int(v)} 日"
                    ),
                    "表示回数": res.platform_summary_df["impressions"].map(fmt_int),
                    "クリック数": res.platform_summary_df["clicks"].map(fmt_int),
                    "CTR": res.platform_summary_df["ctr"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                    "CPC": res.platform_summary_df["cpc"].map(
                        lambda v: fmt_jpy(v, LABEL_NOT_CALCULABLE)
                    ),
                    "広告費": res.platform_summary_df["cost_jpy"].map(fmt_jpy),
                    "媒体申告CV": res.platform_summary_df["platform_conversions"].map(fmt_int),
                    "期間 媒体CPA": [
                        _format_cpa_cell(v, s)
                        for v, s in zip(
                            res.platform_summary_df["cpa_platform"],
                            res.platform_summary_df["cpa_status"],
                        )
                    ],
                    "欠損日数": res.platform_summary_df["excluded_missing_days"].map(
                        lambda v: f"{int(v)} 日"
                    ),
                }
            )
            st.dataframe(plat_sum_tbl, width="stretch", hide_index=True)

            with st.expander("📋 広告媒体別 日次詳細テーブルを開く", expanded=False):
                if st.checkbox(
                    f"広告媒体別 日次詳細テーブル（{len(res.platform_daily_df):,} 行）を表示する",
                    value=False,
                    key="dashboard_show_platform_daily_tbl",
                ):
                    plat_d_tbl = pd.DataFrame(
                        {
                            "日付": res.platform_daily_df["date"],
                            "広告媒体": res.platform_daily_df["platform"],
                            "広告費": [
                                LABEL_MISSING if m else fmt_jpy(c)
                                for c, m in zip(
                                    res.platform_daily_df["cost_jpy"],
                                    res.platform_daily_df["is_ad_missing"],
                                )
                            ],
                            "クリック数": [
                                LABEL_MISSING if m else fmt_int(c)
                                for c, m in zip(
                                    res.platform_daily_df["clicks"],
                                    res.platform_daily_df["is_ad_missing"],
                                )
                            ],
                            "媒体申告CV": [
                                LABEL_MISSING if m else fmt_int(cv)
                                for cv, m in zip(
                                    res.platform_daily_df["platform_conversions"],
                                    res.platform_daily_df["is_ad_missing"],
                                )
                            ],
                            "日次 媒体CPA": [
                                _format_cpa_cell(v, s)
                                for v, s in zip(
                                    res.platform_daily_df["cpa_platform"],
                                    res.platform_daily_df["cpa_status"],
                                )
                            ],
                        }
                    )
                    st.dataframe(plat_d_tbl, width="stretch", hide_index=True)

    render_section_footer(
        short_note="非広告チャネルは CPA 対象外（—）／ 欠損日は分子・分母の両側除外（0 補完なし）",
        popover_label="❓ CPA 補足",
        popover_md=(
            "- **CPA の見方**：1 件の申込獲得にかかった広告費です。**低いほど効率が良く、高いほど悪化**を示します。\n"
            "- **主指標（GA4 本申込ベース）**：Paid Search（Google広告）／ Paid Social（Meta+X広告）。媒体間の重複カウントを避けて比較できます。\n"
            "- **補助指標（媒体申告 CV ベース）**：Google広告 / Meta広告 / X広告。GA4 で分離できない Meta vs X の比較に使います（媒体重複によりやや安めに出ます）。\n"
            "- **非広告チャネル**：Organic Search / Organic Social / Direct / Referral / Unassigned は広告費が発生しないため「対象外（—）」とします。"
        ),
    )
