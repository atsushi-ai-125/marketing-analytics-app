"""O-2 インサイト要約パネル用のキャッシュ読込・表示データ統合レイヤー。

保存済み要約は単一読み取りトランザクション（O(1) 独立世代チェック）で高速取得し、
未保存時のみ軽量な決定論プレビューを DB 非書込・Bedrock 非呼出で生成して返す。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from src.db.repository import resolve_alert_config_path
from src.insights import (
    CURRENT_CONFIG_VERSION,
    CURRENT_PROMPT_VERSION,
    DETERMINISTIC_MODEL_ID,
    ENGINE_DETERMINISTIC,
    GENERATION_MODE_DETERMINISTIC,
    InsightConfig,
    InsightView,
    build_fact_pack,
    generate_insight_for_pack,
    get_saved_insight,
)
from src.ui.components.cache import get_db_version_token


@dataclass(frozen=True)
class InsightDisplayData:
    """UI 描画に用いる統一表示データ（保存済みレコードまたは未保存決定論プレビュー）。"""

    scope_type: str
    scope_key: str
    reference_date: str
    severity: str
    generation_mode: str
    model_id: str
    prompt_version: str
    config_version: str
    is_unsaved_preview: bool
    is_fresh: bool
    stale_reasons: tuple[str, ...]
    created_at: str | None
    latency_ms: int
    input_tokens: int
    output_tokens: int
    retry_count: int
    fallback_reason: str | None
    rendered: dict[str, Any]
    verification: dict[str, Any]
    fact_pack: dict[str, Any]


def _get_alert_cfg_token() -> tuple[str, int]:
    cfg_path = resolve_alert_config_path()
    try:
        mtime = cfg_path.stat().st_mtime_ns if cfg_path.exists() else 0
    except OSError:
        mtime = 0
    return (str(cfg_path), mtime)


@st.cache_data(show_spinner=False, max_entries=64)
def _load_saved_insight_impl(
    db_path_str: str,
    scope_type: str,
    scope_key: str,
    reference_date: str,
    db_version: tuple[int, int, int, int, int],
    cfg_token: tuple[str, int],
) -> InsightView:
    _ = (db_version, cfg_token)
    return get_saved_insight(
        Path(db_path_str),
        scope_type=scope_type,
        scope_key=scope_key,
        reference_date=reference_date,
    )


def load_saved_insight_cached(
    db_path_str: str,
    scope_type: str,
    scope_key: str,
    reference_date: str,
) -> InsightView:
    """保存済み要約と O(1) 独立鮮度判定をキャッシュ付きで取得する。"""
    return _load_saved_insight_impl(
        db_path_str,
        scope_type,
        scope_key,
        reference_date,
        get_db_version_token(db_path_str),
        _get_alert_cfg_token(),
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _load_unsaved_preview_impl(
    db_path_str: str,
    scope_type: str,
    scope_key: str,
    reference_date: str,
    source_generation: str,
    prompt_version: str,
    config_version: str,
) -> dict[str, Any]:
    _ = (source_generation, prompt_version, config_version)
    pack = build_fact_pack(
        Path(db_path_str),
        scope_type=scope_type,
        scope_key=scope_key,
        reference_date=reference_date,
    )
    cfg = InsightConfig(engine=ENGINE_DETERMINISTIC)
    gen_res = generate_insight_for_pack(pack, cfg, engine=ENGINE_DETERMINISTIC)
    if gen_res.verification.rendered is None:
        raise RuntimeError("決定論プレビューの描画構造生成に失敗しました。")
    return {
        "severity": gen_res.verification.rendered.severity,
        "generation_mode": GENERATION_MODE_DETERMINISTIC,
        "model_id": DETERMINISTIC_MODEL_ID,
        "latency_ms": gen_res.latency_ms,
        "rendered": gen_res.verification.rendered.to_dict(),
        "verification": gen_res.verification.to_dict(),
        "fact_pack": pack.to_prompt_dict(),
    }


def resolve_insight_display_data(
    db_path: Path | str,
    *,
    scope_type: str,
    scope_key: str,
    reference_date: str,
) -> InsightDisplayData:
    """保存済みレコードを優先取得し、未保存時は軽量な決定論プレビューを返す（描画中の DB 書込なし）。"""
    db_str = str(db_path)
    view = load_saved_insight_cached(db_str, scope_type, scope_key, reference_date)

    if view.record is not None:
        rec = view.record
        return InsightDisplayData(
            scope_type=rec.scope_type,
            scope_key=rec.scope_key,
            reference_date=rec.reference_date,
            severity=rec.severity,
            generation_mode=rec.generation_mode,
            model_id=rec.model_id,
            prompt_version=rec.prompt_version,
            config_version=rec.config_version,
            is_unsaved_preview=False,
            is_fresh=view.is_fresh,
            stale_reasons=view.stale_reasons,
            created_at=rec.created_at,
            latency_ms=rec.latency_ms,
            input_tokens=rec.input_tokens,
            output_tokens=rec.output_tokens,
            retry_count=rec.retry_count,
            fallback_reason=rec.fallback_reason,
            rendered=rec.rendered_dict(),
            verification=rec.verification_dict(),
            fact_pack=rec.fact_pack_dict(),
        )

    preview = _load_unsaved_preview_impl(
        db_str,
        scope_type,
        scope_key,
        reference_date,
        view.current_source_generation,
        CURRENT_PROMPT_VERSION,
        CURRENT_CONFIG_VERSION,
    )
    return InsightDisplayData(
        scope_type=scope_type,
        scope_key=scope_key,
        reference_date=reference_date,
        severity=str(preview["severity"]),
        generation_mode=str(preview["generation_mode"]),
        model_id=str(preview["model_id"]),
        prompt_version=CURRENT_PROMPT_VERSION,
        config_version=CURRENT_CONFIG_VERSION,
        is_unsaved_preview=True,
        is_fresh=True,
        stale_reasons=(),
        created_at=None,
        latency_ms=int(preview["latency_ms"]),
        input_tokens=0,
        output_tokens=0,
        retry_count=0,
        fallback_reason=None,
        rendered=preview["rendered"],
        verification=preview["verification"],
        fact_pack=preview["fact_pack"],
    )
