"""Amazon Bedrock Converse API（Tool Use）連携クライアントおよびエラー分類・フォールバック。

Nova Lite / Micro v1 は Bedrock Structured Outputs 非対応のため、
Converse API の toolConfig + toolChoice（強制ツール呼び出し）+ temperature=0.0 を用い、
Python 側の verify_insight_payload() で全 8 項目を厳格検証する。
"""

from __future__ import annotations

import time
from typing import Any, Callable

from src.insights.fallback import generate_deterministic_insight
from src.insights.models import (
    DETERMINISTIC_MODEL_ID,
    FactPack,
    GENERATION_MODE_BEDROCK,
    GENERATION_MODE_TEMPLATE,
    InsightConfig,
    InsightGenerationResult,
)
from src.insights.prompt_builder import (
    SYSTEM_PROMPT,
    TOOL_NAME,
    build_insight_tool_config,
    build_slim_fact_pack_dict,
    build_user_prompt,
)
from src.insights.verifier import verify_insight_payload

_AUTH_OR_CONFIG_EXC_NAMES = frozenset(
    {
        "NoCredentialsError",
        "PartialCredentialsError",
        "TokenRetrievalError",
        "UnauthorizedSSOTokenError",
        "SSOError",
        "ProfileNotFound",
        "NoRegionError",
        "EndpointResolutionError",
    }
)
_AUTH_OR_CONFIG_ERROR_CODES = frozenset(
    {
        "AccessDeniedException",
        "UnrecognizedClientException",
        "ExpiredTokenException",
        "InvalidSignatureException",
        "ValidationException",
        "ResourceNotFoundException",
    }
)
_TRANSIENT_EXC_NAMES = frozenset(
    {
        "ReadTimeoutError",
        "ConnectTimeoutError",
        "EndpointConnectionError",
        "ConnectionClosedError",
    }
)
_TRANSIENT_ERROR_CODES = frozenset(
    {
        "ThrottlingException",
        "ServiceUnavailableException",
        "InternalServerException",
        "ModelTimeoutException",
    }
)

__all__ = [
    "SYSTEM_PROMPT",
    "TOOL_NAME",
    "build_insight_tool_config",
    "build_slim_fact_pack_dict",
    "build_user_prompt",
    "generate_insight_with_bedrock",
]


def _create_bedrock_runtime_client(config: InsightConfig) -> Any:
    """boto3 bedrock-runtime クライアントを遅延 import で生成する（SDK 側リトライは無効化）。"""
    import boto3
    from botocore.config import Config as BotoConfig

    session_kwargs: dict[str, Any] = {"region_name": config.region_name}
    if config.profile_name:
        session_kwargs["profile_name"] = config.profile_name
    session = boto3.Session(**session_kwargs)
    boto_cfg = BotoConfig(
        connect_timeout=config.connect_timeout_sec,
        read_timeout=config.read_timeout_sec,
        retries={"total_max_attempts": 1},
    )
    return session.client("bedrock-runtime", config=boto_cfg)


def _classify_exception(exc: Exception) -> tuple[str, str]:
    """例外を (分類: 'auth_config' | 'transient' | 'other', 機密非含有の短いエラーコード) へ分類する。"""
    exc_name = type(exc).__name__
    if isinstance(exc, ImportError):
        return "auth_config", "boto3_not_installed"

    err_code = ""
    resp = getattr(exc, "response", None)
    if isinstance(resp, dict):
        err_info = resp.get("Error")
        if isinstance(err_info, dict) and err_info.get("Code"):
            err_code = str(err_info["Code"])

    if exc_name in _AUTH_OR_CONFIG_EXC_NAMES or err_code in _AUTH_OR_CONFIG_ERROR_CODES:
        return "auth_config", err_code or exc_name
    if exc_name in _TRANSIENT_EXC_NAMES or err_code in _TRANSIENT_ERROR_CODES:
        return "transient", err_code or exc_name
    return "other", err_code or exc_name


def _extract_tool_use(response: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None, str]:
    """Converse API 応答から (tool_use_id, tool_input, stop_reason) を抽出する。"""
    stop_reason = str(response.get("stopReason") or "")
    msg = response.get("output", {}).get("message", {})
    content = msg.get("content", [])
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and "toolUse" in block:
                tu = block["toolUse"]
                if isinstance(tu, dict) and tu.get("name") == TOOL_NAME:
                    tid = str(tu.get("toolUseId") or "tool_use_1")
                    raw_in = tu.get("input")
                    return tid, (raw_in if isinstance(raw_in, dict) else None), stop_reason
    return None, None, stop_reason


def _fallback_result(
    fact_pack: FactPack,
    config: InsightConfig,
    *,
    fallback_reason: str,
    latency_ms: int,
    input_tokens: int,
    output_tokens: int,
    first_attempt_latency_ms: int,
    first_attempt_input_tokens: int,
    first_attempt_output_tokens: int,
    retry_count: int,
    transient_retry_count: int,
    first_attempt_payload: dict[str, Any] | None = None,
    first_attempt_verification: Any | None = None,
    llm_payload: dict[str, Any] | None = None,
    llm_verification: Any | None = None,
) -> InsightGenerationResult:
    """決定論テンプレート要約を生成し、LLM 初回・最終検証結果とメタ情報を分離保持して返す。"""
    fb_payload, fb_ver = generate_deterministic_insight(fact_pack)
    return InsightGenerationResult(
        fact_pack=fact_pack,
        summary_payload=fb_payload,
        verification=fb_ver,
        generation_mode=GENERATION_MODE_TEMPLATE,
        model_id=DETERMINISTIC_MODEL_ID,
        requested_model_id=config.model_id,
        prompt_version=config.prompt_version,
        config_version=config.config_version,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        first_attempt_latency_ms=first_attempt_latency_ms,
        first_attempt_input_tokens=first_attempt_input_tokens,
        first_attempt_output_tokens=first_attempt_output_tokens,
        retry_count=retry_count,
        transient_retry_count=transient_retry_count,
        first_pass_succeeded=False,
        fallback_reason=fallback_reason,
        first_attempt_payload=first_attempt_payload,
        first_attempt_verification=first_attempt_verification,
        llm_payload=llm_payload,
        llm_verification=llm_verification,
    )


def _invoke_with_transient_retry(
    *,
    runtime_client: Any,
    request_kwargs: dict[str, Any],
    max_transient_retries: int,
    sleep_fn: Callable[[float], None],
    backoff_sec: float,
) -> tuple[dict[str, Any] | None, int, str | None]:
    """一時通信障害・スロットリングのみ最大 max_transient_retries 回再試行して converse() を呼ぶ。"""
    transient_used = 0
    while True:
        try:
            resp = runtime_client.converse(**request_kwargs)
            return resp, transient_used, None
        except Exception as exc:  # noqa: BLE001
            category, code = _classify_exception(exc)
            if category == "transient" and transient_used < max_transient_retries:
                transient_used += 1
                sleep_fn(backoff_sec)
                continue
            return None, transient_used, f"bedrock_{category}_error:{code}"


def generate_insight_with_bedrock(
    fact_pack: FactPack,
    config: InsightConfig | None = None,
    *,
    client: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    transient_backoff_sec: float = 1.5,
) -> InsightGenerationResult:
    """Amazon Bedrock Converse Tool Use で要約を生成し、検証失敗・障害時は安全にフォールバックする。"""
    cfg = config if config is not None else InsightConfig.from_env()
    t0 = time.perf_counter()

    try:
        runtime_client = client if client is not None else _create_bedrock_runtime_client(cfg)
    except Exception as exc:  # noqa: BLE001
        category, code = _classify_exception(exc)
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        return _fallback_result(
            fact_pack,
            cfg,
            fallback_reason=f"bedrock_{category}_error:{code}",
            latency_ms=elapsed_ms,
            input_tokens=0,
            output_tokens=0,
            first_attempt_latency_ms=elapsed_ms,
            first_attempt_input_tokens=0,
            first_attempt_output_tokens=0,
            retry_count=0,
            transient_retry_count=0,
        )

    tool_config = build_insight_tool_config(fact_pack)
    user_prompt = build_user_prompt(fact_pack)
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": user_prompt}]}]

    total_in_tokens = 0
    total_out_tokens = 0
    first_lat_ms = 0
    first_in_tokens = 0
    first_out_tokens = 0
    first_payload: dict[str, Any] | None = None
    first_verification: Any | None = None
    validation_retries = 0
    total_transient_retries = 0
    last_reason = "bedrock_validation_failed"
    last_llm_payload: dict[str, Any] | None = None
    last_llm_verification: Any | None = None

    for attempt in range(cfg.max_validation_retries + 1):
        attempt_t0 = time.perf_counter()
        request_kwargs: dict[str, Any] = {
            "modelId": cfg.model_id,
            "system": [{"text": SYSTEM_PROMPT}],
            "messages": messages,
            "toolConfig": tool_config,
            "inferenceConfig": {
                "temperature": cfg.temperature,
                "maxTokens": cfg.max_tokens,
            },
        }
        resp, t_used, err_reason = _invoke_with_transient_retry(
            runtime_client=runtime_client,
            request_kwargs=request_kwargs,
            max_transient_retries=cfg.max_transient_retries,
            sleep_fn=sleep_fn,
            backoff_sec=transient_backoff_sec,
        )
        attempt_lat_ms = int(round((time.perf_counter() - attempt_t0) * 1000))
        total_transient_retries += t_used
        if resp is None or err_reason is not None:
            if attempt == 0:
                first_lat_ms = attempt_lat_ms
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            return _fallback_result(
                fact_pack,
                cfg,
                fallback_reason=err_reason or "bedrock_invocation_failed",
                latency_ms=elapsed_ms,
                input_tokens=total_in_tokens,
                output_tokens=total_out_tokens,
                first_attempt_latency_ms=first_lat_ms,
                first_attempt_input_tokens=first_in_tokens,
                first_attempt_output_tokens=first_out_tokens,
                retry_count=validation_retries,
                transient_retry_count=total_transient_retries,
                first_attempt_payload=first_payload,
                first_attempt_verification=first_verification,
                llm_payload=last_llm_payload,
                llm_verification=last_llm_verification,
            )

        usage = resp.get("usage", {})
        cur_in = int(usage.get("inputTokens") or 0) if isinstance(usage, dict) else 0
        cur_out = int(usage.get("outputTokens") or 0) if isinstance(usage, dict) else 0
        total_in_tokens += cur_in
        total_out_tokens += cur_out
        if attempt == 0:
            first_lat_ms = attempt_lat_ms
            first_in_tokens = cur_in
            first_out_tokens = cur_out

        tool_use_id, tool_input, stop_reason = _extract_tool_use(resp)
        feedback_msg = ""
        if stop_reason in ("guardrail_intervened", "content_filtered"):
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            return _fallback_result(
                fact_pack,
                cfg,
                fallback_reason=f"bedrock_blocked:{stop_reason}",
                latency_ms=elapsed_ms,
                input_tokens=total_in_tokens,
                output_tokens=total_out_tokens,
                first_attempt_latency_ms=first_lat_ms,
                first_attempt_input_tokens=first_in_tokens,
                first_attempt_output_tokens=first_out_tokens,
                retry_count=validation_retries,
                transient_retry_count=total_transient_retries,
                first_attempt_payload=first_payload,
                first_attempt_verification=first_verification,
                llm_payload=None,
                llm_verification=None,
            )
        if stop_reason == "max_tokens":
            last_reason = "bedrock_truncated:max_tokens"
            last_llm_payload = None
            last_llm_verification = None
            feedback_msg = "出力が max_tokens で途中終了しました。各項目をさらに簡潔にし、emit_marketing_insight ツールを完結させてください。"
        elif stop_reason != "tool_use":
            last_reason = f"bedrock_unexpected_stop:{stop_reason or 'empty'}"
            last_llm_payload = None
            last_llm_verification = None
            feedback_msg = "emit_marketing_insight ツール呼び出し（tool_use）で完結した構造化 JSON を出力してください。"
        elif tool_input is None:
            last_reason = "bedrock_missing_tool_use"
            last_llm_payload = None
            last_llm_verification = None
            feedback_msg = "emit_marketing_insight ツール呼び出し形式で有効な JSON オブジェクトを出力してください。"
        else:
            ver = verify_insight_payload(fact_pack, tool_input)
            if attempt == 0:
                first_payload = tool_input
                first_verification = ver
            last_llm_payload = tool_input
            last_llm_verification = ver
            if ver.passed:
                elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
                return InsightGenerationResult(
                    fact_pack=fact_pack,
                    summary_payload=tool_input,
                    verification=ver,
                    generation_mode=GENERATION_MODE_BEDROCK,
                    model_id=cfg.model_id,
                    requested_model_id=cfg.model_id,
                    prompt_version=cfg.prompt_version,
                    config_version=cfg.config_version,
                    latency_ms=elapsed_ms,
                    input_tokens=total_in_tokens,
                    output_tokens=total_out_tokens,
                    first_attempt_latency_ms=first_lat_ms,
                    first_attempt_input_tokens=first_in_tokens,
                    first_attempt_output_tokens=first_out_tokens,
                    retry_count=validation_retries,
                    transient_retry_count=total_transient_retries,
                    first_pass_succeeded=(attempt == 0),
                    fallback_reason=None,
                    first_attempt_payload=first_payload,
                    first_attempt_verification=first_verification,
                    llm_payload=tool_input,
                    llm_verification=ver,
                )
            err_codes = ",".join(dict.fromkeys(e.code for e in ver.errors[:3]))
            last_reason = f"bedrock_validation_failed:{err_codes}"
            feedback_msg = ver.to_retry_feedback()

        if attempt >= cfg.max_validation_retries:
            break

        validation_retries += 1
        assistant_msg = resp.get("output", {}).get("message")
        has_assistant_content = isinstance(assistant_msg, dict) and bool(assistant_msg.get("content"))
        if has_assistant_content and tool_use_id is not None:
            messages.append(assistant_msg)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": tool_use_id,
                                "status": "error",
                                "content": [{"text": feedback_msg}],
                            }
                        }
                    ],
                }
            )
        elif has_assistant_content:
            messages.append(assistant_msg)
            messages.append({"role": "user", "content": [{"text": feedback_msg}]})
        else:
            messages = [
                {
                    "role": "user",
                    "content": [{"text": f"{user_prompt}\n\n【修正指示】\n{feedback_msg}"}],
                }
            ]

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return _fallback_result(
        fact_pack,
        cfg,
        fallback_reason=last_reason,
        latency_ms=elapsed_ms,
        input_tokens=total_in_tokens,
        output_tokens=total_out_tokens,
        first_attempt_latency_ms=first_lat_ms,
        first_attempt_input_tokens=first_in_tokens,
        first_attempt_output_tokens=first_out_tokens,
        retry_count=validation_retries,
        transient_retry_count=total_transient_retries,
        first_attempt_payload=first_payload,
        first_attempt_verification=first_verification,
        llm_payload=last_llm_payload,
        llm_verification=last_llm_verification,
    )
