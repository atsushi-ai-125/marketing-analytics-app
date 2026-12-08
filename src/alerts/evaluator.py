"""O-1 アラート評価・クールダウン判定・原子的送信予約・通知・履歴永続化（UI 非依存）。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

from src.alerts.config import load_alert_config
from src.alerts.detectors import detect_term_alerts_with_coverage
from src.alerts.models import (
    AlertEvaluationResult,
    AlertEvent,
    AlertRulesConfig,
    DELIVERY_MODE_DRY_RUN,
    DELIVERY_MODE_PULL_ONLY,
    DELIVERY_MODE_SLACK,
    DELIVERY_MODE_SUPPRESSED,
    DELIVERY_STATUS_PREVIEWED,
    DELIVERY_STATUS_RECORDED,
    DELIVERY_STATUS_SENDING,
    DELIVERY_STATUS_SENT,
    DELIVERY_STATUS_SKIPPED,
    MODE_DAILY,
    RULE_PACE_DEVIATION,
    RuleEvaluationCoverage,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    SuppressedAlert,
    VALID_MODES,
)
from src.alerts.notifier import AlertNotifier, DryRunNotifier, SlackWebhookNotifier
from src.analytics.service import run_dashboard_analysis, run_progress_analysis
from src.db.repository import (
    get_reference_date,
    insert_alert_history_records,
    insert_alert_history_records_in_conn,
    load_latest_notified_by_fingerprint,
    load_latest_notified_by_fingerprint_in_conn,
    update_alert_delivery_results,
)
from src.db.schema import DEFAULT_DB_PATH, get_write_transaction, init_db

_OMITTED_REASON = "Slack 1通あたり表示上限超過のため本文省略（アプリ内で確認・次回再評価対象）"


def _days_between(older_date: str, newer_date: str) -> int:
    d_old = datetime.strptime(older_date, "%Y-%m-%d").date()
    d_new = datetime.strptime(newer_date, "%Y-%m-%d").date()
    return (d_new - d_old).days


def _resolve_cooldown_days(ev: AlertEvent, config: AlertRulesConfig) -> int:
    """重要度・ルール種別・締切近接状態に応じたクールダウン日数を返す。"""
    if ev.severity != SEVERITY_CRITICAL:
        return int(config.general.cooldown_days_warning)
    is_near_deadline = False
    if ev.rule_id == RULE_PACE_DEVIATION:
        rem = ev.detail.get("remaining_days")
        if rem is not None and int(rem) <= config.pace.critical_near_deadline_days:
            is_near_deadline = True
    return config.general.resolve_critical_cooldown_days(
        ev.rule_id, is_near_deadline=is_near_deadline
    )


def _apply_mode_and_cooldown(
    events: Iterable[AlertEvent],
    *,
    mode: str,
    reference_date: str,
    config: AlertRulesConfig,
    latest_notified: dict[str, dict[str, str]],
) -> tuple[list[AlertEvent], list[SuppressedAlert], list[AlertEvent], list[str]]:
    """配信モード（daily/weekly/all）とルール別クールダウン・エスカレーションを適用して振り分ける。"""
    notifiable: list[AlertEvent] = []
    suppressed: list[SuppressedAlert] = []
    recorded_only: list[AlertEvent] = []
    escalated_fps: list[str] = []

    for ev in events:
        if mode == MODE_DAILY and ev.severity != SEVERITY_CRITICAL:
            recorded_only.append(ev)
            continue

        prev = latest_notified.get(ev.fingerprint)
        if prev is not None:
            prev_ref = prev["reference_date"]
            prev_sev = prev["severity"]
            days_diff = _days_between(prev_ref, reference_date)

            # エスカレーション: Warning -> Critical へ悪化した場合はクールダウン中でも即時通知
            if prev_sev == SEVERITY_WARNING and ev.severity == SEVERITY_CRITICAL:
                escalated_fps.append(ev.fingerprint)
                notifiable.append(ev)
                continue

            cooldown_days = _resolve_cooldown_days(ev, config)
            if cooldown_days > 0 and 0 <= days_diff < cooldown_days:
                suppressed.append(
                    SuppressedAlert(
                        event=ev,
                        reason=(
                            f"クールダウン抑止（前回通知基準日 {prev_ref} から {days_diff} 日経過"
                            f"／規定 {cooldown_days} 日未満）"
                        ),
                        last_reference_date=prev_ref,
                        last_severity=prev_sev,
                    )
                )
                continue

        notifiable.append(ev)

    return notifiable, suppressed, recorded_only, escalated_fps


def evaluate_alerts_with_coverage(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    reference_date: str | None = None,
    config: AlertRulesConfig | None = None,
    config_path: Path | str | None = None,
) -> tuple[str, list[str], list[AlertEvent], AlertRulesConfig, RuleEvaluationCoverage]:
    """DB 内の対象講座を横断評価し、基準日・対象講座・検知イベント・設定・判定カバレッジを返す。"""
    init_db(db_path)
    resolved_cfg = config if config is not None else load_alert_config(config_path)

    ref_date = str(reference_date) if reference_date is not None else get_reference_date(db_path)
    if ref_date is None:
        return "", [], [], resolved_cfg, RuleEvaluationCoverage()

    progress_df, curve_model = run_progress_analysis(db_path=db_path, reference_date=ref_date)
    if progress_df.empty:
        return ref_date, [], [], resolved_cfg, RuleEvaluationCoverage()

    if resolved_cfg.general.active_terms_only:
        target_df = progress_df[progress_df["term_state"] == "募集中"]
    else:
        target_df = progress_df[progress_df["term_state"] != "募集前"]

    evaluated_terms: list[str] = []
    all_events: list[AlertEvent] = []
    total_judged = 0
    all_skipped: list[str] = []

    for _, row in target_df.iterrows():
        term_id = str(row["term_id"])
        rec_start = str(row["recruitment_start"])
        rec_end = str(row["recruitment_end"])
        eff_end = min(rec_end, ref_date)
        if eff_end < rec_start:
            continue

        evaluated_terms.append(term_id)
        dash_res = run_dashboard_analysis(
            db_path=db_path,
            term_id=term_id,
            start_date=rec_start,
            end_date=eff_end,
            selected_channels=None,
            reference_date=ref_date,
        )
        term_events, term_cov = detect_term_alerts_with_coverage(
            dash_res,
            row,
            curve_model,
            reference_date=ref_date,
            config=resolved_cfg,
        )
        all_events.extend(term_events)
        total_judged += term_cov.judged_checks
        all_skipped.extend(term_cov.skipped_reasons)

    all_events.sort(key=lambda e: (-e.severity_rank, e.term_id, e.rule_id, e.scope_key))
    coverage = RuleEvaluationCoverage(
        judged_checks=total_judged,
        skipped_checks=len(all_skipped),
        skipped_reasons=tuple(all_skipped),
    )
    return ref_date, evaluated_terms, all_events, resolved_cfg, coverage


def evaluate_alerts_for_db(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    reference_date: str | None = None,
    config: AlertRulesConfig | None = None,
    config_path: Path | str | None = None,
) -> tuple[str, list[str], list[AlertEvent], AlertRulesConfig]:
    """後方互換 API：基準日・対象 term_id 群・全検知イベント・使用設定の 4 要素タプルを返す。"""
    ref_date, evaluated_terms, all_events, resolved_cfg, _ = evaluate_alerts_with_coverage(
        db_path=db_path,
        reference_date=reference_date,
        config=config,
        config_path=config_path,
    )
    return ref_date, evaluated_terms, all_events, resolved_cfg


def _resolve_delivered_fingerprints(
    notifiable: list[AlertEvent],
    delivery_status: str,
    delivered_fingerprints: tuple[str, ...],
    sent_count: int,
) -> set[str]:
    """実際に Slack 本文へ個別掲載できた fingerprint 集合を返す（カスタム Notifier 後方互換付き）。"""
    if delivery_status not in (DELIVERY_STATUS_SENT, DELIVERY_STATUS_PREVIEWED):
        return set()
    if delivered_fingerprints:
        return set(delivered_fingerprints)
    if sent_count >= len(notifiable):
        return {ev.fingerprint for ev in notifiable}
    return {ev.fingerprint for ev in notifiable[: max(sent_count, 0)]}


def evaluate_and_notify(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    reference_date: str | None = None,
    mode: str = MODE_DAILY,
    dry_run: bool = True,
    config: AlertRulesConfig | None = None,
    config_path: Path | str | None = None,
    notifier: AlertNotifier | None = None,
    persist_history: bool = True,
    enforce_cooldown_on_dry_run: bool = False,
) -> AlertEvaluationResult:
    """全募集中講座の異常検知 → 原子的送信予約 → 通知送信/プレビュー → 履歴確定を一気通貫で実行する。"""
    if mode not in VALID_MODES:
        raise ValueError(f"不正な配信モードです: {mode}（有効値: {', '.join(VALID_MODES)}）")

    ref_date, evaluated_terms, all_events, resolved_cfg, coverage = evaluate_alerts_with_coverage(
        db_path=db_path,
        reference_date=reference_date,
        config=config,
        config_path=config_path,
    )
    if not ref_date:
        return AlertEvaluationResult(
            reference_date="",
            mode=mode,
            evaluated_terms=(),
            all_events=(),
            notifiable_events=(),
            suppressed_events=(),
            recorded_only_events=(),
            escalated_fingerprints=(),
            delivery=None,
            config_source=resolved_cfg.source_path,
            coverage=coverage,
        )

    active_notifier: AlertNotifier
    if notifier is not None:
        active_notifier = notifier
    elif dry_run:
        active_notifier = DryRunNotifier()
    else:
        active_notifier = SlackWebhookNotifier()

    is_live_push = active_notifier.delivery_mode != DELIVERY_MODE_DRY_RUN
    if dry_run and enforce_cooldown_on_dry_run:
        cd_modes = (DELIVERY_MODE_SLACK, DELIVERY_MODE_DRY_RUN)
        cd_statuses = (DELIVERY_STATUS_SENT, DELIVERY_STATUS_SENDING, DELIVERY_STATUS_PREVIEWED)
    else:
        cd_modes = (DELIVERY_MODE_SLACK,)
        cd_statuses = (DELIVERY_STATUS_SENT, DELIVERY_STATUS_SENDING)

    reserved_pairs: list[tuple[int, AlertEvent]] = []

    if persist_history:
        # BEGIN IMMEDIATE の単一トランザクション内でクールダウン照会＋送信予約（sending）を原子的に実行し、
        # 手動送信と定期実行が重なった場合の二重送信を防止する。
        with get_write_transaction(db_path) as conn:
            latest_notified = load_latest_notified_by_fingerprint_in_conn(
                conn,
                delivery_modes=cd_modes,
                delivery_statuses=cd_statuses,
                max_reference_date=ref_date,
            )
            notifiable, suppressed, recorded_only, escalated_fps = _apply_mode_and_cooldown(
                all_events,
                mode=mode,
                reference_date=ref_date,
                config=resolved_cfg,
                latest_notified=latest_notified,
            )
            if is_live_push and notifiable:
                reserve_recs = [
                    ev.to_history_record(
                        delivery_mode=active_notifier.delivery_mode,
                        delivery_status=DELIVERY_STATUS_SENDING,
                    )
                    for ev in notifiable
                ]
                reserved_ids = insert_alert_history_records_in_conn(conn, reserve_recs)
                reserved_pairs = list(zip(reserved_ids, notifiable))

            side_recs: list[dict[str, object]] = [
                ev.to_history_record(
                    delivery_mode=DELIVERY_MODE_PULL_ONLY,
                    delivery_status=DELIVERY_STATUS_RECORDED,
                )
                for ev in recorded_only
            ]
            side_recs.extend(
                sup.event.to_history_record(
                    delivery_mode=DELIVERY_MODE_SUPPRESSED,
                    delivery_status=DELIVERY_STATUS_SKIPPED,
                    delivery_error=sup.reason,
                )
                for sup in suppressed
            )
            if side_recs:
                insert_alert_history_records_in_conn(conn, side_recs)
    else:
        latest_notified = load_latest_notified_by_fingerprint(
            db_path=db_path,
            delivery_modes=cd_modes,
            delivery_statuses=cd_statuses,
            max_reference_date=ref_date,
        )
        notifiable, suppressed, recorded_only, escalated_fps = _apply_mode_and_cooldown(
            all_events,
            mode=mode,
            reference_date=ref_date,
            config=resolved_cfg,
            latest_notified=latest_notified,
        )

    # 外部 HTTP 通信は DB ロック解放後に実行
    delivery = active_notifier.send(
        notifiable,
        mode=mode,
        reference_date=ref_date,
        escalated_fingerprints=escalated_fps,
    )

    if persist_history and notifiable:
        delivered_set = _resolve_delivered_fingerprints(
            notifiable,
            delivery.delivery_status,
            delivery.delivered_fingerprints,
            delivery.sent_count,
        )
        if is_live_push and reserved_pairs:
            updates: list[tuple[int, str, str, str | None]] = []
            for row_id, ev in reserved_pairs:
                if delivery.delivery_status == DELIVERY_STATUS_SENT:
                    if ev.fingerprint in delivered_set:
                        updates.append((row_id, delivery.delivery_mode, DELIVERY_STATUS_SENT, None))
                    else:
                        # 本文から省略された 16 件目以降はクールダウン対象外（recorded）として残す
                        updates.append(
                            (row_id, DELIVERY_MODE_PULL_ONLY, DELIVERY_STATUS_RECORDED, _OMITTED_REASON)
                        )
                else:
                    updates.append(
                        (row_id, delivery.delivery_mode, delivery.delivery_status, delivery.error_message)
                    )
            update_alert_delivery_results(updates, db_path=db_path)
        else:
            dry_recs: list[dict[str, object]] = []
            for ev in notifiable:
                if delivery.delivery_status == DELIVERY_STATUS_PREVIEWED and ev.fingerprint not in delivered_set:
                    dry_recs.append(
                        ev.to_history_record(
                            delivery_mode=DELIVERY_MODE_PULL_ONLY,
                            delivery_status=DELIVERY_STATUS_RECORDED,
                            delivery_error=_OMITTED_REASON,
                        )
                    )
                else:
                    dry_recs.append(
                        ev.to_history_record(
                            delivery_mode=delivery.delivery_mode,
                            delivery_status=delivery.delivery_status,
                            delivery_error=delivery.error_message,
                        )
                    )
            insert_alert_history_records(dry_recs, db_path=db_path)

    return AlertEvaluationResult(
        reference_date=ref_date,
        mode=mode,
        evaluated_terms=tuple(evaluated_terms),
        all_events=tuple(all_events),
        notifiable_events=tuple(notifiable),
        suppressed_events=tuple(suppressed),
        recorded_only_events=tuple(recorded_only),
        escalated_fingerprints=tuple(escalated_fps),
        delivery=delivery,
        config_source=resolved_cfg.source_path,
        coverage=coverage,
    )
