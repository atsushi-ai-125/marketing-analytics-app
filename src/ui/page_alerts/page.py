"""Pull 画面：🔔 アラート・通知（O-1）。

Push 層（src/alerts/）の評価ロジック・履歴 DB（alert_history）をアプリ内から確認し、
ワンクリックで原因深掘り画面（ファネル分析／チャネル別ダッシュボード／目標進捗一覧）へ遷移できる。
"""

from __future__ import annotations

import json
from typing import Callable

import pandas as pd
import streamlit as st

from src.alerts.evaluator import evaluate_and_notify
from src.alerts.models import (
    AlertEvent,
    AlertRulesConfig,
    DELIVERY_STATUS_FAILED,
    MODE_ALL,
    MODE_DAILY,
    MODE_WEEKLY,
    RuleEvaluationCoverage,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    TARGET_PAGE_COMPARISON,
    TARGET_PAGE_DASHBOARD,
    TARGET_PAGE_FUNNEL,
    TARGET_PAGE_PROGRESS,
)
from src.alerts.notifier import SLACK_WEBHOOK_ENV_VAR
from src.analytics.constants import (
    BADGE_AD_ACTUAL,
    BADGE_CPA_GA4,
    BADGE_GA4,
    BADGE_REFERENCE_CURVE,
)
from src.db.repository import load_alert_history, update_alert_acknowledged
from src.ui.components import (
    clear_data_cache,
    format_pace_alert_threshold_note,
    get_active_db_path,
    load_alert_snapshot_cached,
    load_sidebar_context_cached,
    load_unacknowledged_alert_counts_cached,
    render_badge_html,
    render_conclusion_banner,
    render_empty_db_guide,
    render_missing_reference_date_guide,
    render_page_guide,
    render_section_footer,
    render_section_header,
)
from src.ui.page_alerts.helpers import (
    MODE_UI_LABELS,
    build_rules_summary_df,
    evaluate_alert_banner,
    format_delivery_mode,
    format_delivery_status,
    format_rule_label,
    format_severity_badge,
    get_deep_dive_button_label,
    has_slack_webhook_configured,
)


def _navigate_for_event(
    target_page: str,
    term_id: str,
    *,
    on_open_progress: Callable[[], None] | None,
    on_open_dashboard: Callable[[str], None] | None,
    on_open_funnel: Callable[[str], None] | None,
    on_open_comparison: Callable[[str], None] | None,
) -> None:
    if target_page == TARGET_PAGE_FUNNEL and on_open_funnel is not None:
        on_open_funnel(term_id)
    elif target_page == TARGET_PAGE_PROGRESS and on_open_progress is not None:
        on_open_progress()
    elif target_page == TARGET_PAGE_COMPARISON and on_open_comparison is not None:
        on_open_comparison(term_id)
    elif on_open_dashboard is not None:
        on_open_dashboard(term_id)


def _render_active_events_section(
    db_path_str: str,
    ref_date: str,
    evaluated_terms: list[str],
    events: list[AlertEvent],
    cfg: AlertRulesConfig,
    coverage: RuleEvaluationCoverage,
    *,
    on_open_progress: Callable[[], None] | None,
    on_open_dashboard: Callable[[str], None] | None,
    on_open_funnel: Callable[[str], None] | None,
    on_open_comparison: Callable[[str], None] | None,
) -> None:
    """セクション 1：現在検知中のアラート一覧と深掘り遷移導線。"""
    with st.container(border=True, key="card_alerts_active"):
        render_section_header(
            title=f"1. いま確認が必要な異常サイン（基準日 {ref_date}）",
            badges=[BADGE_GA4, BADGE_REFERENCE_CURVE, BADGE_CPA_GA4, BADGE_AD_ACTUAL],
            box_variant="actual",
        )

        crit_cnt = sum(1 for e in events if e.severity == SEVERITY_CRITICAL)
        warn_cnt = len(events) - crit_cnt
        unack_counts = load_unacknowledged_alert_counts_cached(db_path_str, ref_date)
        unack_total = int(unack_counts.get("critical", 0)) + int(unack_counts.get("warning", 0))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("監視対象（募集中）", f"{len(evaluated_terms)} 講座")
        c2.metric("🔴 緊急（即時対応）", f"{crit_cnt} 件")
        c3.metric("🟡 注意（週次確認）", f"{warn_cnt} 件")
        c4.metric(
            "⬜ 未確認（基準日）",
            f"{unack_total} 件",
            help="基準日の未確認アラートのユニーク件数（同一アラートの複数回プレビュー記録は重複を除いて集計）。",
        )

        if not events:
            if coverage.judged_checks == 0:
                st.info("判定材料（経過日数・母数・実績データ）が不足しているため、現時点で判定可能な項目がありません。")
            else:
                st.success(f"判定可能な {coverage.judged_checks} 項目で閾値を超える異常サインは検知されていません。")
        else:
            for idx, ev in enumerate(events):
                is_crit = ev.severity == SEVERITY_CRITICAL
                with st.container(border=True):
                    col_body, col_btn = st.columns([4.2, 1.5])
                    with col_body:
                        badge_html = render_badge_html(ev.metric_badge)
                        sev_prefix = "🔴 緊急" if is_crit else "🟡 注意"
                        rule_lbl = format_rule_label(ev.rule_id)
                        st.markdown(
                            f"**{sev_prefix}｜{ev.course_name}（`{ev.term_id}`）— {rule_lbl}** {badge_html}",
                            unsafe_allow_html=True,
                        )
                        st.markdown(ev.summary_text)
                        meta_parts = [f"対象: `{ev.scope_label}`", f"指標: `{ev.metric_name}`"]
                        if ev.detail.get("recent_range"):
                            meta_parts.append(f"直近窓: `{ev.detail['recent_range']}`")
                        if ev.detail.get("baseline_range"):
                            meta_parts.append(f"比較基準: `{ev.detail['baseline_range']}`")
                        st.caption(" ｜ ".join(meta_parts))
                        if ev.recommended_action:
                            st.caption(f"💡 推奨確認: {ev.recommended_action}")
                    with col_btn:
                        btn_label = get_deep_dive_button_label(ev.recommended_page)
                        if st.button(
                            btn_label,
                            key=f"alert_deepdive_{idx}_{ev.fingerprint}",
                            type="primary" if is_crit else "secondary",
                            width="stretch",
                        ):
                            _navigate_for_event(
                                ev.recommended_page,
                                ev.term_id,
                                on_open_progress=on_open_progress,
                                on_open_dashboard=on_open_dashboard,
                                on_open_funnel=on_open_funnel,
                                on_open_comparison=on_open_comparison,
                            )
                            st.rerun()

        if coverage.skipped_reasons:
            with st.expander(
                f"⬜ 判定保留となった項目（{coverage.skipped_checks} 件：母数・経過日数・データ不足）",
                expanded=False,
            ):
                for reason in coverage.skipped_reasons:
                    st.markdown(f"- {reason}")

        rules_df = build_rules_summary_df(cfg)
        by_rule = cfg.general.cooldown_days_critical_by_rule
        rules_md = (
            f"設定元: `{cfg.source_path}`  \n"
            f"緊急クールダウン（ルール別）: CVR `{by_rule.get('cvr_drop', cfg.general.cooldown_days_critical)}日` / "
            f"CPA `{by_rule.get('cpa_spike', cfg.general.cooldown_days_critical)}日` / "
            f"目標ペース `{by_rule.get('pace_deviation', cfg.general.cooldown_days_critical)}日`"
            f"（締切 {cfg.pace.critical_near_deadline_days}日以内は `{cfg.general.pace_near_deadline_cooldown_days}日`）  \n"
            f"注意クールダウン: `{cfg.general.cooldown_days_warning}日`（注意→緊急への昇格および別種 CPA 重大事象の初報は即時通知）\n\n"
            "※ 広告欠損日・GA4 欠損日は 0 補完せず両側除外し、母数・有効日数不足の窓は誤報防止のためスキップします。"
        )
        with st.expander("⚙️ 適用中の判定ルール・閾値一覧", expanded=False):
            st.dataframe(rules_df, width="stretch", hide_index=True)
        render_section_footer(
            short_note=(
                f"※ {format_pace_alert_threshold_note(cfg)} 欠損日は 0 補完せず両側除外しています。"
            ),
            popover_label="❓ クールダウン・設計前提",
            popover_md=rules_md,
        )


def _render_push_preview_section(db_path_str: str, ref_date: str, cfg: AlertRulesConfig) -> None:
    """セクション 2：Slack 通知のプレビュー・手動送信および管理者向け定期実行案内。"""
    with st.container(border=True, key="card_alerts_push"):
        render_section_header(
            title="2. Slack 通知プレビュー・手動実行",
            badges=[],
            box_variant="ga4",
        )

        slack_ready = has_slack_webhook_configured()
        c_mode, c_dry, c_send = st.columns([2.4, 1.8, 1.8])
        with c_mode:
            selected_mode = st.selectbox(
                "配信モード",
                options=[MODE_DAILY, MODE_WEEKLY, MODE_ALL],
                format_func=lambda m: MODE_UI_LABELS[m],
                key="alerts_manual_mode",
            )
        with c_dry:
            st.write("")
            run_dry = st.button(
                "👁️ プレビュー点検（ドライラン）",
                type="primary",
                width="stretch",
                key="alerts_run_dry_btn",
                help="Slack 未接続でも送信文面の生成と履歴記録（プレビュー）を安全に確認できます。",
            )
        with c_send:
            st.write("")
            run_slack = st.button(
                "📤 Slack へ実送信",
                disabled=not slack_ready,
                width="stretch",
                key="alerts_run_slack_btn",
                help=(
                    "Slack 連携設定（管理者設定）が完了している場合のみ有効になります。"
                    if not slack_ready
                    else "設定済み Slack 通知先へアラートを送信します。"
                ),
            )

        if not slack_ready:
            st.caption(
                "ℹ️ Slack 連携が未設定のため、現在はプレビュー（ドライラン）モードで文面と履歴記録を確認できます。"
            )

        if run_dry:
            res = evaluate_and_notify(
                db_path=db_path_str,
                reference_date=ref_date,
                mode=selected_mode,
                dry_run=True,
                persist_history=True,
            )
            st.session_state["last_alert_run_result"] = res
            clear_data_cache()
            st.rerun()

        if run_slack and slack_ready:
            res = evaluate_and_notify(
                db_path=db_path_str,
                reference_date=ref_date,
                mode=selected_mode,
                dry_run=False,
                persist_history=True,
            )
            st.session_state["last_alert_run_result"] = res
            clear_data_cache()
            st.rerun()

        last_res = st.session_state.get("last_alert_run_result")
        if last_res is not None and last_res.delivery is not None:
            deliv = last_res.delivery
            if deliv.delivery_status == DELIVERY_STATUS_FAILED:
                st.error(f"通知送信に失敗しました：{deliv.error_message}")
            else:
                st.success(
                    f"実行完了（基準日 {last_res.reference_date}｜モード `{last_res.mode}`｜"
                    f"配信状態 `{format_delivery_status(deliv.delivery_status)}`｜"
                    f"通知対象 {len(last_res.notifiable_events)} 件 / 抑止 {len(last_res.suppressed_events)} 件 / "
                    f"履歴のみ {len(last_res.recorded_only_events)} 件）"
                )
            st.text_area(
                "Slack 通知プレビュー文面（実送信と同一ロジックで生成）",
                value=deliv.preview_text,
                height=210,
                disabled=True,
                key="alerts_preview_textarea",
            )

        with st.expander("🛠️ 管理者向け：設定ファイル・定期実行コマンド・送信 JSON", expanded=False):
            st.markdown(
                f"- **設定ファイル**: `{cfg.source_path}`\n"
                f"- **Slack 連携用の環境変数**: `{SLACK_WEBHOOK_ENV_VAR}`（未設定時はドライランのみ有効）\n"
                "- **定期自動送信コマンド**（OS タスクスケジューラ / AWS EventBridge 向け）：\n\n"
                "```powershell\n"
                "# ドライラン（Slack 未設定でも検証可）\n"
                ".\\.venv\\Scripts\\python.exe -m src.alerts.cli --mode daily --dry-run\n\n"
                "# 日次本番（緊急のみ即時送信・SLACK_WEBHOOK_URL 必須）\n"
                ".\\.venv\\Scripts\\python.exe -m src.alerts.cli --mode daily\n\n"
                "# 週次まとめ（緊急＋注意を 1 通に集約）\n"
                ".\\.venv\\Scripts\\python.exe -m src.alerts.cli --mode weekly\n"
                "```"
            )
            if last_res is not None and last_res.delivery is not None:
                st.markdown("**直近プレビューの Slack Block Kit JSON**")
                st.code(
                    json.dumps(last_res.delivery.payload, ensure_ascii=False, indent=2),
                    language="json",
                )
        render_section_footer(
            short_note="※ 本番の定期自動送信は画面を起動せず定期バッチで実行できます（詳細は上の管理者向け折りたたみを参照）。",
        )


def _render_history_section(db_path_str: str) -> None:
    """セクション 3：検知・通知履歴（alert_history）の閲覧と確認済み管理。"""
    with st.container(border=True, key="card_alerts_history"):
        render_section_header(
            title="3. 検知・通知履歴と確認ステータス管理",
            badges=[],
            box_variant="cpa",
        )

        f1, f2, f3 = st.columns([1.5, 1.5, 1.5])
        with f1:
            sev_filter = st.selectbox(
                "重要度フィルタ",
                options=["all", SEVERITY_CRITICAL, SEVERITY_WARNING],
                format_func=lambda v: "すべて" if v == "all" else format_severity_badge(v),
                key="alerts_hist_sev",
            )
        with f2:
            only_unack = st.checkbox("未確認のみ表示", value=False, key="alerts_hist_unack")
        with f3:
            limit = st.selectbox("表示件数上限", options=[30, 100, 300], index=0, key="alerts_hist_limit")

        hist_df = load_alert_history(
            db_path=db_path_str,
            limit=int(limit),
            severity=None if sev_filter == "all" else sev_filter,
            only_unacknowledged=bool(only_unack),
        )

        if hist_df.empty:
            st.info("条件に一致するアラート履歴はまだありません。上の「👁️ プレビュー点検」または CLI 実行で履歴が記録されます。")
            return

        disp = pd.DataFrame(
            {
                "ID": hist_df["id"],
                "基準日": hist_df["reference_date"],
                "重要度": hist_df["severity"].map(format_severity_badge),
                "確認": hist_df["acknowledged"].map(lambda v: "✅ 確認済" if int(v) == 1 else "⬜ 未確認"),
                "講座・募集回": hist_df["course_name"] + " (" + hist_df["term_id"] + ")",
                "ルール": hist_df["rule_id"].map(format_rule_label),
                "概要": hist_df["summary_text"],
                "配信方式": hist_df["delivery_mode"].map(format_delivery_mode),
                "配信結果": hist_df["delivery_status"].map(format_delivery_status),
                "記録日時": hist_df["detected_at"],
            }
        )
        st.dataframe(disp, width="stretch", hide_index=True)

        # 確認済みフラグの切替操作
        id_options = [int(x) for x in hist_df["id"].tolist()]
        id_label_map = {
            int(r.id): f"ID {int(r.id)}｜{r.reference_date}｜{r.course_name} ({r.term_id})｜{format_rule_label(str(r.rule_id))}"
            for r in hist_df.itertuples(index=False)
        }
        c_sel, c_ack, c_unack = st.columns([3.2, 1.2, 1.2])
        with c_sel:
            target_id = st.selectbox(
                "確認ステータスを変更する履歴 ID",
                options=id_options,
                format_func=lambda i: id_label_map[i],
                key="alerts_ack_target_id",
            )
        with c_ack:
            st.write("")
            if st.button("✅ 確認済みにする", width="stretch", key="alerts_mark_ack_btn"):
                update_alert_acknowledged(int(target_id), True, db_path=db_path_str)
                clear_data_cache()
                st.rerun()
        with c_unack:
            st.write("")
            if st.button("↩️ 未確認に戻す", width="stretch", key="alerts_mark_unack_btn"):
                update_alert_acknowledged(int(target_id), False, db_path=db_path_str)
                clear_data_cache()
                st.rerun()


def render_page_alerts(
    on_go_import: Callable[[], None] | None = None,
    on_open_progress: Callable[[], None] | None = None,
    on_open_dashboard: Callable[[str], None] | None = None,
    on_open_funnel: Callable[[str], None] | None = None,
    on_open_comparison: Callable[[str], None] | None = None,
) -> None:
    """Pull 画面：🔔 アラート・通知ページを描画する。"""
    st.title("🔔 アラート・通知")
    render_page_guide(
        summary="募集中講座の「CVR 急落・目標ペース乖離・CPA 高騰」を自動検知し、通知プレビューと履歴確認、原因画面への深掘りを行えます。",
        steps=[
            ("① いまの異常", "緊急／注意のアラートを一覧把握"),
            ("② 深掘り連携", "ワンクリックで原因調査画面へ移動"),
            ("③ 通知＆履歴", "Slack プレビュー・確認済み管理"),
        ],
    )

    db_path = get_active_db_path()
    sidebar_ctx = load_sidebar_context_cached(str(db_path))
    summary: dict[str, object] = sidebar_ctx["summary"]  # type: ignore[assignment]
    if not summary.get("has_core_data"):
        if on_go_import is not None:
            render_empty_db_guide(on_go_import)
        else:
            st.info("データが未登録です。データ取り込み画面から CSV を投入してください。")
        return

    ref_date = summary.get("reference_date")
    if not ref_date:
        if on_go_import is not None:
            render_missing_reference_date_guide(on_go_import, summary)
        else:
            st.info("実績データ（基準日）が未登録です。")
        return

    ref_date_str = str(ref_date)
    snapshot = load_alert_snapshot_cached(str(db_path), ref_date_str)
    evaluated_terms: list[str] = snapshot["evaluated_terms"]  # type: ignore[assignment]
    events: list[AlertEvent] = snapshot["events"]  # type: ignore[assignment]
    cfg: AlertRulesConfig = snapshot["config"]  # type: ignore[assignment]
    coverage: RuleEvaluationCoverage = snapshot["coverage"]  # type: ignore[assignment]

    level, headline, detail = evaluate_alert_banner(ref_date_str, evaluated_terms, events, coverage)
    render_conclusion_banner(level=level, headline=headline, detail=detail)

    _render_active_events_section(
        str(db_path),
        ref_date_str,
        evaluated_terms,
        events,
        cfg,
        coverage,
        on_open_progress=on_open_progress,
        on_open_dashboard=on_open_dashboard,
        on_open_funnel=on_open_funnel,
        on_open_comparison=on_open_comparison,
    )
    _render_push_preview_section(str(db_path), ref_date_str, cfg)
    _render_history_section(str(db_path))
