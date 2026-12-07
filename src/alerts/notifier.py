"""O-1 通知インターフェース（AlertNotifier Protocol / Slack Incoming Webhook / DryRun プレビュー）。

外部ライブラリ不要（Python 標準 urllib.request のみ）で Slack Block Kit 形式の通知を行う。
Webhook URL は環境変数 SLACK_WEBHOOK_URL のみから取得し、SSRF 対策の検証を行い、
ログ・DB・例外文へ機密 URL を一切露出させない。
"""

from __future__ import annotations

import json
import os
from typing import Any, Protocol, Sequence
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from src.alerts.models import (
    AlertEvent,
    DELIVERY_MODE_DRY_RUN,
    DELIVERY_MODE_SLACK,
    DELIVERY_STATUS_FAILED,
    DELIVERY_STATUS_PREVIEWED,
    DELIVERY_STATUS_SENT,
    DELIVERY_STATUS_SKIPPED,
    DeliveryResult,
    MODE_DAILY,
    MODE_WEEKLY,
    RULE_LABELS,
    SEVERITY_CRITICAL,
)

SLACK_WEBHOOK_ENV_VAR = "SLACK_WEBHOOK_URL"
APP_BASE_URL_ENV_VAR = "MARKETING_APP_BASE_URL"
MAX_SLACK_DETAIL_EVENTS = 15


class AlertNotifier(Protocol):
    """将来の Email / AWS SNS / Teams 追加を見据えた通知インターフェース。"""

    delivery_mode: str

    def send(
        self,
        events: Sequence[AlertEvent],
        *,
        mode: str,
        reference_date: str,
        escalated_fingerprints: Sequence[str] = (),
    ) -> DeliveryResult: ...


def validate_slack_webhook_url(url: str) -> str:
    """Slack Incoming Webhook URL の安全性（HTTPS・hooks.slack.com 固定）を検証する。

    エラーメッセージには機密 URL 本体を絶対に含めない。
    """
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError(
            f"Slack Webhook URL が未設定です。環境変数 {SLACK_WEBHOOK_ENV_VAR} を設定するか、"
            "ドライラン（--dry-run）で実行してください。"
        )
    parsed = urllib_parse.urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError("Slack Webhook URL は https:// スキームである必要があります。")
    if (parsed.hostname or "").lower() != "hooks.slack.com":
        raise ValueError("Slack Webhook URL のホストは hooks.slack.com のみ許可されています。")
    if not parsed.path.startswith("/services/") or len(parsed.path) <= len("/services/"):
        raise ValueError("Slack Webhook URL のパス形式（/services/...）が不正です。")
    return cleaned


def build_slack_payload(
    events: Sequence[AlertEvent],
    *,
    mode: str,
    reference_date: str,
    escalated_fingerprints: Sequence[str] = (),
    app_base_url: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Slack Incoming Webhook 用の Block Kit JSON と人間可読プレビュー文字列を生成する。"""
    resolved_base_url = (
        app_base_url if app_base_url is not None else os.getenv(APP_BASE_URL_ENV_VAR, "")
    ).strip()
    escalated_set = set(escalated_fingerprints)

    crit_cnt = sum(1 for e in events if e.severity == SEVERITY_CRITICAL)
    warn_cnt = len(events) - crit_cnt

    if mode == MODE_WEEKLY:
        mode_title = "週次アラートダイジェスト"
    elif mode == MODE_DAILY:
        mode_title = "日次緊急アラート（Critical）"
    else:
        mode_title = "アラート点検レポート"

    header_text = f"マーケ数値管理App｜{mode_title}（基準日: {reference_date}）"
    summary_line = (
        f"検知件数: Critical {crit_cnt} 件 / Warning {warn_cnt} 件（合計 {len(events)} 件）"
    )

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": header_text[:150], "emoji": True},
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*{summary_line}*"},
        },
        {"type": "divider"},
    ]
    preview_lines: list[str] = [
        f"=== {header_text} ===",
        summary_line,
        "",
    ]

    if not events:
        empty_msg = "現時点で通知対象の異常は検知されていません。"
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": empty_msg}})
        preview_lines.append(empty_msg)
    else:
        shown = list(events[:MAX_SLACK_DETAIL_EVENTS])
        for ev in shown:
            icon = "🔴 [Critical]" if ev.severity == SEVERITY_CRITICAL else "🟡 [Warning]"
            esc_tag = " 【悪化昇格】" if ev.fingerprint in escalated_set else ""
            rule_label = RULE_LABELS.get(ev.rule_id, ev.rule_id)
            title_line = f"{icon}{esc_tag} *{ev.course_name}（{ev.term_id}）*｜{rule_label}"
            meta_line = f"対象: `{ev.scope_label}` ／ 指標: `{ev.metric_name}` {ev.metric_badge}"
            action_line = f"確認ポイント: {ev.recommended_action}" if ev.recommended_action else ""
            body_parts = [title_line, ev.summary_text, meta_line]
            if action_line:
                body_parts.append(action_line)
            blocks.append(
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": "\n".join(body_parts)},
                }
            )
            preview_lines.append(f"{icon}{esc_tag} {ev.course_name} ({ev.term_id}) | {rule_label}")
            preview_lines.append(f"  - 概要: {ev.summary_text}")
            preview_lines.append(f"  - 区分: {ev.metric_name} {ev.metric_badge} / スコープ: {ev.scope_label}")
            if action_line:
                preview_lines.append(f"  - {action_line}")
            preview_lines.append("")

        omitted = len(events) - len(shown)
        if omitted > 0:
            omit_msg = f"※ 他 {omitted} 件のアラートがあります。アプリ内の「🔔 アラート・通知」画面で全件をご確認ください。"
            blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": omit_msg}]})
            preview_lines.append(omit_msg)

    if resolved_base_url:
        link_line = f"詳細・深掘り画面: <{resolved_base_url}|マーケ数値管理App を開く>"
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": link_line}]})
        preview_lines.append(f"アプリ URL: {resolved_base_url}")

    payload: dict[str, Any] = {
        "text": f"{header_text} - {summary_line}",
        "blocks": blocks,
    }
    return payload, "\n".join(preview_lines).strip()


class DryRunNotifier:
    """外部通信を行わずに Slack 送信ペイロードとプレビューを生成する検証用 Notifier。"""

    delivery_mode: str = DELIVERY_MODE_DRY_RUN

    def __init__(self, *, app_base_url: str | None = None) -> None:
        self.app_base_url = app_base_url

    def send(
        self,
        events: Sequence[AlertEvent],
        *,
        mode: str,
        reference_date: str,
        escalated_fingerprints: Sequence[str] = (),
    ) -> DeliveryResult:
        payload, preview_text = build_slack_payload(
            events,
            mode=mode,
            reference_date=reference_date,
            escalated_fingerprints=escalated_fingerprints,
            app_base_url=self.app_base_url,
        )
        delivered_fps = tuple(e.fingerprint for e in events[:MAX_SLACK_DETAIL_EVENTS])
        return DeliveryResult(
            delivery_mode=self.delivery_mode,
            delivery_status=DELIVERY_STATUS_PREVIEWED if delivered_fps else DELIVERY_STATUS_SKIPPED,
            sent_count=len(delivered_fps),
            payload=payload,
            preview_text=preview_text,
            error_message=None,
            delivered_fingerprints=delivered_fps,
        )


class SlackWebhookNotifier:
    """Slack Incoming Webhook へ標準 urllib.request で Block Kit JSON を POST する Notifier。"""

    delivery_mode: str = DELIVERY_MODE_SLACK

    def __init__(
        self,
        webhook_url: str | None = None,
        *,
        timeout_seconds: float = 10.0,
        app_base_url: str | None = None,
    ) -> None:
        raw_url = webhook_url if webhook_url is not None else os.getenv(SLACK_WEBHOOK_ENV_VAR, "")
        self._webhook_url = validate_slack_webhook_url(raw_url)
        self.timeout_seconds = float(timeout_seconds)
        self.app_base_url = app_base_url

    def send(
        self,
        events: Sequence[AlertEvent],
        *,
        mode: str,
        reference_date: str,
        escalated_fingerprints: Sequence[str] = (),
    ) -> DeliveryResult:
        payload, preview_text = build_slack_payload(
            events,
            mode=mode,
            reference_date=reference_date,
            escalated_fingerprints=escalated_fingerprints,
            app_base_url=self.app_base_url,
        )
        if not events:
            return DeliveryResult(
                delivery_mode=self.delivery_mode,
                delivery_status=DELIVERY_STATUS_SKIPPED,
                sent_count=0,
                payload=payload,
                preview_text=preview_text,
                error_message=None,
            )

        delivered_fps = tuple(e.fingerprint for e in events[:MAX_SLACK_DETAIL_EVENTS])
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib_request.Request(
            self._webhook_url,
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_seconds) as resp:
                status_code = int(getattr(resp, "status", 200))
                if 200 <= status_code < 300:
                    return DeliveryResult(
                        delivery_mode=self.delivery_mode,
                        delivery_status=DELIVERY_STATUS_SENT,
                        sent_count=len(delivered_fps),
                        payload=payload,
                        preview_text=preview_text,
                        error_message=None,
                        delivered_fingerprints=delivered_fps,
                    )
                return DeliveryResult(
                    delivery_mode=self.delivery_mode,
                    delivery_status=DELIVERY_STATUS_FAILED,
                    sent_count=0,
                    payload=payload,
                    preview_text=preview_text,
                    error_message=f"Slack Webhook が異常ステータス HTTP {status_code} を返しました。",
                )
        except urllib_error.HTTPError as exc:
            return DeliveryResult(
                delivery_mode=self.delivery_mode,
                delivery_status=DELIVERY_STATUS_FAILED,
                sent_count=0,
                payload=payload,
                preview_text=preview_text,
                error_message=f"Slack Webhook 送信失敗（HTTP {exc.code}）",
            )
        except urllib_error.URLError as exc:
            reason_type = type(exc.reason).__name__ if exc.reason is not None else "URLError"
            return DeliveryResult(
                delivery_mode=self.delivery_mode,
                delivery_status=DELIVERY_STATUS_FAILED,
                sent_count=0,
                payload=payload,
                preview_text=preview_text,
                error_message=f"Slack Webhook への接続に失敗しました（{reason_type}）",
            )
        except TimeoutError:
            return DeliveryResult(
                delivery_mode=self.delivery_mode,
                delivery_status=DELIVERY_STATUS_FAILED,
                sent_count=0,
                payload=payload,
                preview_text=preview_text,
                error_message=f"Slack Webhook 送信がタイムアウトしました（{self.timeout_seconds:.0f}秒）",
            )
        except Exception as exc:  # pragma: no cover - 想定外通信エラーの安全捕捉
            return DeliveryResult(
                delivery_mode=self.delivery_mode,
                delivery_status=DELIVERY_STATUS_FAILED,
                sent_count=0,
                payload=payload,
                preview_text=preview_text,
                error_message=f"Slack Webhook 送信中に予期しないエラーが発生しました（{type(exc).__name__}）",
            )
