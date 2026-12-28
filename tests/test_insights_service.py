"""O-2 PR 4（SQLite 永続保存・独立鮮度管理・排他制御・ヘッドレスサービス・generate CLI）の単体テスト。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.db.repository import (
    compute_source_generation,
    insert_alert_history_records,
    load_insight_summaries_for_date,
    load_insight_summary,
    log_import,
    update_alert_acknowledged,
    upsert_applications_daily,
    upsert_course_master,
)
from src.db.schema import init_db
from src.insights import (
    CURRENT_CONFIG_VERSION,
    CURRENT_PROMPT_VERSION,
    DEFAULT_BEDROCK_MODEL_ID,
    DETERMINISTIC_MODEL_ID,
    ENGINE_BEDROCK,
    ENGINE_DETERMINISTIC,
    FactPack,
    GENERATION_MODE_BEDROCK,
    GENERATION_MODE_DETERMINISTIC,
    GENERATION_MODE_TEMPLATE,
    InsightConfig,
    OVERALL_SCOPE_KEY,
    SCOPE_OVERALL,
    SCOPE_TERM,
    build_deterministic_payload,
    generate_and_save_insight,
    generate_batch_insights,
    generate_insight_for_pack,
    get_saved_insight,
)
from src.insights.cli import main as cli_main
from tests.test_insights import _seed_baseline_completed_terms, _seed_term_data
from tests.test_insights_bedrock import _FakeClientError, _SequenceBedrockClient, _converse_tool_response


def _seed_service_db(db_path: Path) -> Path:
    """完了回2件＋募集中遅れ回1件＋募集前1件を含む合成 DB を作成する。"""
    _seed_baseline_completed_terms(db_path)
    _seed_term_data(
        db_path,
        course_id="D1",
        course_name="実践講座",
        term_id="D1-2026A",
        landing_page="/lp/d1",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=1000,
        ad_budget_jpy=400000,
        daily_apps=8,
        paid_sessions=60,
        organic_sessions=90,
        daily_ad_cost=8000,
    )
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "course_id": "F1",
                    "course_name": "未来講座",
                    "landing_page": "/lp/f1",
                    "term_id": "F1-2026W",
                    "term_name": "未来講座 F1-2026W",
                    "recruitment_start": "2026-09-01",
                    "recruitment_end": "2026-09-30",
                    "course_start": "2026-10-01",
                    "target_applications": 200,
                    "ad_budget_jpy": 0,
                }
            ]
        ),
        db_path,
    )
    return db_path


def test_save_insight_preserves_source_generation_and_reports_fresh(tmp_path: Path) -> None:
    """要約保存直後に source_generation が変化せず、is_fresh == True で高速読込できる。"""
    db_path = _seed_service_db(tmp_path / "fresh.db")
    cfg_toml = tmp_path / "alert_rules.toml"
    cfg_toml.write_text("[thresholds]\npace_warning = 0.90\n", encoding="utf-8")

    gen_before = compute_source_generation(db_path, alert_config_path=cfg_toml)
    view_before = get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml)
    assert view_before.record is None
    assert view_before.is_fresh is False
    assert view_before.stale_reasons == ("not_saved",)

    run = generate_and_save_insight(
        db_path,
        scope_type=SCOPE_OVERALL,
        scope_key=OVERALL_SCOPE_KEY,
        reference_date="2026-06-20",
        alert_config_path=cfg_toml,
    )
    assert run.saved is True
    assert run.save_reason == "saved"
    assert run.is_fresh is True
    assert run.record.generation_mode == GENERATION_MODE_DETERMINISTIC
    assert run.record.model_id == DETERMINISTIC_MODEL_ID
    assert run.record.fallback_reason is None

    # 要約保存自体では source_generation が一切変わらない
    gen_after = compute_source_generation(db_path, alert_config_path=cfg_toml)
    assert gen_after == gen_before

    view_after = get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml)
    assert view_after.is_fresh is True
    assert view_after.stale_reasons == ()
    assert view_after.record is not None
    assert view_after.record.fact_pack_hash == run.record.fact_pack_hash
    assert view_after.record.rendered_dict()["headline"]["evidence_texts"]
    assert view_after.record.verification_dict()["passed"] is True
    assert view_after.record.fact_pack_dict()["scope_key"] == OVERALL_SCOPE_KEY


def test_freshness_invalidates_on_reimport_master_edit_toml_change_alert_ack_and_version(tmp_path: Path) -> None:
    """同一基準日再取込・R-2 目標変更・TOML 変更・アラート既読化・版変更のすべてで is_fresh == False になる。"""
    db_path = _seed_service_db(tmp_path / "stale.db")
    cfg_toml = tmp_path / "alert_rules.toml"
    cfg_toml.write_text("[thresholds]\npace_warning = 0.90\n", encoding="utf-8")

    # 1) 保存して最新を確認
    r1 = generate_and_save_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml)
    assert r1.saved is True
    assert get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml).is_fresh is True

    # 2) プロンプト版・設定版の変更検知
    v_prompt = get_saved_insight(
        db_path,
        reference_date="2026-06-20",
        alert_config_path=cfg_toml,
        prompt_version="o2-v9.9",
    )
    assert v_prompt.is_fresh is False
    assert "prompt_version_changed" in v_prompt.stale_reasons

    v_cfg = get_saved_insight(
        db_path,
        reference_date="2026-06-20",
        alert_config_path=cfg_toml,
        config_version="o2-cfg-v9",
    )
    assert v_cfg.is_fresh is False
    assert "config_version_changed" in v_cfg.stale_reasons

    # 3) 同一基準日の CSV 再取込（申込件数更新＋import_logs 追記）
    upsert_applications_daily(
        pd.DataFrame([{"date": "2026-06-20", "course_id": "D1", "term_id": "D1-2026A", "applications": 9}]),
        db_path,
    )
    log_import("applications", "reimport.csv", 1, "success", [], db_path)
    v_reimport = get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml)
    assert v_reimport.is_fresh is False
    assert "source_generation_changed" in v_reimport.stale_reasons

    # 再生成して fresh へ戻す
    generate_and_save_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml)
    assert get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml).is_fresh is True

    # 4) R-2 目標変更（course_master の target_applications 変更）
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "course_id": "D1",
                    "course_name": "実践講座",
                    "landing_page": "/lp/d1",
                    "term_id": "D1-2026A",
                    "term_name": "実践講座 D1-2026A",
                    "recruitment_start": "2026-06-01",
                    "recruitment_end": "2026-06-30",
                    "course_start": "2026-07-01",
                    "target_applications": 1200,
                    "ad_budget_jpy": 400000,
                }
            ]
        ),
        db_path,
    )
    assert get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml).is_fresh is False

    # 再生成して fresh へ戻す
    generate_and_save_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml)
    assert get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml).is_fresh is True

    # 5) alert_rules.toml の変更
    cfg_toml.write_text("[thresholds]\npace_warning = 0.85\n", encoding="utf-8")
    assert get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml).is_fresh is False

    # 再生成して fresh へ戻す
    generate_and_save_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml)
    assert get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml).is_fresh is True

    # 6) alert_history の登録および既読化（acknowledged 更新）
    ids = insert_alert_history_records(
        [
            {
                "detected_at": "2026-06-20T10:00:00+09:00",
                "reference_date": "2026-06-20",
                "fingerprint": "fp_test_1",
                "rule_id": "pace_critical",
                "severity": "critical",
                "term_id": "D1-2026A",
                "course_name": "実践講座",
                "scope_label": "実践講座（D1-2026A）",
                "metric_name": "進捗指数",
                "metric_badge": "参考基準",
                "current_value": 0.5,
                "baseline_value": 0.9,
                "summary_text": "遅延テスト",
                "detail_json": "{}",
                "delivery_mode": "dry_run",
                "delivery_status": "skipped_dry_run",
                "delivery_error": None,
                "acknowledged": 0,
            }
        ],
        db_path,
    )
    assert get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml).is_fresh is False
    generate_and_save_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml)
    assert get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml).is_fresh is True

    update_alert_acknowledged(ids[0], True, db_path)
    assert get_saved_insight(db_path, reference_date="2026-06-20", alert_config_path=cfg_toml).is_fresh is False


def test_concurrency_guard_skips_stale_generation_and_older_timestamp_without_locking_during_generation(
    tmp_path: Path,
) -> None:
    """生成中は DB ロックを保持せず、生成中に元データが更新された場合や古い時刻の到着で上書きされない。"""
    db_path = _seed_service_db(tmp_path / "concurrency.db")
    cfg_toml = tmp_path / "alert_rules.toml"
    cfg_toml.write_text("[thresholds]\npace_warning = 0.90\n", encoding="utf-8")

    # 既存レコードを保存しておく（created_at = 12:00:00）
    initial = generate_and_save_insight(
        db_path,
        reference_date="2026-06-20",
        alert_config_path=cfg_toml,
        created_at="2026-06-20T12:00:00+09:00",
    )
    assert initial.saved is True

    # 1) 同一世代でも古い created_at（11:59:00）の遅延到着は上書き拒否される
    older = generate_and_save_insight(
        db_path,
        reference_date="2026-06-20",
        alert_config_path=cfg_toml,
        created_at="2026-06-20T11:59:00+09:00",
    )
    assert older.saved is False
    assert older.save_reason == "newer_record_exists"
    stored_after_older = load_insight_summary(
        db_path, scope_type=SCOPE_OVERALL, scope_key=OVERALL_SCOPE_KEY, reference_date="2026-06-20"
    )
    assert stored_after_older is not None
    assert stored_after_older.created_at == "2026-06-20T12:00:00+09:00"

    # 2) 生成コールバック実行中に別トランザクションが DB を更新できる（＝生成中ロック非保持）
    #    かつ古い世代で生成された結果は保存がスキップされる
    def _mutating_generator(pack: FactPack, cfg: InsightConfig):
        upsert_applications_daily(
            pd.DataFrame([{"date": "2026-06-20", "course_id": "D1", "term_id": "D1-2026A", "applications": 99}]),
            db_path,
        )
        return generate_insight_for_pack(pack, cfg, engine=ENGINE_DETERMINISTIC)

    stale_run = generate_and_save_insight(
        db_path,
        reference_date="2026-06-20",
        alert_config_path=cfg_toml,
        generator_fn=_mutating_generator,
        created_at="2026-06-20T12:05:00+09:00",
    )
    assert stale_run.saved is False
    assert stale_run.save_reason == "stale_source_generation"
    assert stale_run.is_fresh is False

    # 保存済みレコードは古い世代の 12:05:00 で上書きされていない
    stored_final = load_insight_summary(
        db_path, scope_type=SCOPE_OVERALL, scope_key=OVERALL_SCOPE_KEY, reference_date="2026-06-20"
    )
    assert stored_final is not None
    assert stored_final.created_at == "2026-06-20T12:00:00+09:00"


def test_engine_opt_in_bedrock_vs_default_deterministic_and_empty_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """既定は deterministic（Bedrock 未呼出）、明示 engine='bedrock' で Bedrock 採用/フォールバック、空 DB 耐性。"""
    # 空 DB でも get_saved_insight がクラッシュしない
    empty_db = tmp_path / "empty.db"
    init_db(empty_db)
    empty_view = get_saved_insight(empty_db)
    assert empty_view.record is None
    assert empty_view.is_fresh is False
    assert empty_view.stale_reasons == ("no_reference_date",)

    # 環境変数が不正な場合は明示エラー
    monkeypatch.setenv("INSIGHT_DEFAULT_ENGINE", "unknown_engine")
    with pytest.raises(ValueError, match="INSIGHT_DEFAULT_ENGINE"):
        InsightConfig.from_env()
    monkeypatch.delenv("INSIGHT_DEFAULT_ENGINE", raising=False)

    db_path = _seed_service_db(tmp_path / "engines.db")

    # 1) 既定 deterministic 実行（boto3 / Bedrock には一切依存しない）
    r_det = generate_and_save_insight(
        db_path,
        scope_type=SCOPE_TERM,
        scope_key="D1-2026A",
        reference_date="2026-06-20",
    )
    assert r_det.saved is True
    assert r_det.record.generation_mode == GENERATION_MODE_DETERMINISTIC
    assert r_det.record.model_id == DETERMINISTIC_MODEL_ID

    # 2) 明示 engine='bedrock'（モック成功）
    def _make_ok_client() -> _SequenceBedrockClient:
        from src.insights.fact_pack import build_term_fact_pack

        pack = build_term_fact_pack(db_path, term_id="D1-2026A", reference_date="2026-06-20")
        return _SequenceBedrockClient([_converse_tool_response(build_deterministic_payload(pack), in_tokens=400, out_tokens=120)])

    r_br_ok = generate_and_save_insight(
        db_path,
        scope_type=SCOPE_TERM,
        scope_key="D1-2026A",
        reference_date="2026-06-20",
        engine=ENGINE_BEDROCK,
        client=_make_ok_client(),
    )
    assert r_br_ok.saved is True
    assert r_br_ok.record.generation_mode == GENERATION_MODE_BEDROCK
    assert r_br_ok.record.model_id == DEFAULT_BEDROCK_MODEL_ID
    assert r_br_ok.record.input_tokens == 400

    # 3) 明示 engine='bedrock'（権限エラー→テンプレートへ安全フォールバックして保存）
    r_br_fb = generate_and_save_insight(
        db_path,
        scope_type=SCOPE_TERM,
        scope_key="D1-2026A",
        reference_date="2026-06-20",
        engine=ENGINE_BEDROCK,
        client=_SequenceBedrockClient([_FakeClientError("AccessDeniedException", "denied")]),
    )
    assert r_br_fb.saved is True
    assert r_br_fb.record.generation_mode == GENERATION_MODE_TEMPLATE
    assert r_br_fb.record.fallback_reason == "bedrock_auth_config_error:AccessDeniedException"


def test_generate_batch_and_cli_active_only_dry_run_and_guards(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """generate CLI の --dry-run / --active-only / --scope all / 不正引数ガードを検証する。"""
    db_path = _seed_service_db(tmp_path / "cli_gen.db")

    # 1) --dry-run は DB へ一切保存しない
    rc_dry = cli_main(
        [
            "generate",
            "--db",
            str(db_path),
            "--reference-date",
            "2026-06-20",
            "--scope",
            "overall",
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    assert load_insight_summaries_for_date(db_path, reference_date="2026-06-20") == []
    out_dry = capsys.readouterr().out
    assert "status=dry_run" in out_dry

    # 2) --active-only は基準日時点で募集中の D1-2026A のみ生成・保存（終了回・未来回を除外）
    rc_act = cli_main(
        [
            "generate",
            "--db",
            str(db_path),
            "--reference-date",
            "2026-06-20",
            "--active-only",
        ]
    )
    assert rc_act == 0
    saved_act = load_insight_summaries_for_date(db_path, reference_date="2026-06-20")
    assert [(r.scope_type, r.scope_key) for r in saved_act] == [(SCOPE_TERM, "D1-2026A")]

    # 3) --scope all は __overall__ ＋全募集回を生成・保存
    batch = generate_batch_insights(db_path, reference_date="2026-06-20", scope="all")
    assert all(x.saved for x in batch)
    saved_all = load_insight_summaries_for_date(db_path, reference_date="2026-06-20")
    keys = [(r.scope_type, r.scope_key) for r in saved_all]
    assert (SCOPE_OVERALL, OVERALL_SCOPE_KEY) in keys
    assert (SCOPE_TERM, "D1-2026A") in keys
    assert (SCOPE_TERM, "F1-2026W") in keys
    assert saved_all[0].prompt_version == CURRENT_PROMPT_VERSION
    assert saved_all[0].config_version == CURRENT_CONFIG_VERSION

    # 4) 不正オプション組合せは実行前に拒否
    with pytest.raises(SystemExit):
        cli_main(["generate", "--db", str(db_path), "--scope", "overall", "--active-only"])
    with pytest.raises(SystemExit):
        cli_main(["generate", "--db", str(db_path), "--active-only", "--term-id", "D1-2026A"])
    with pytest.raises(SystemExit):
        cli_main(["generate", "--db", str(db_path), "--scope", "overall", "--term-id", "D1-2026A"])


def test_codex_pr4_regression_reverse_completion_env_toml_equal_sum_swap_and_error_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """高#1・高#2・高#3・低#8: 時刻自動採番の逆順完了保護、環境変数TOML鮮度、同値入替検知、エラーログ非失効。"""
    import time

    db_path = _seed_service_db(tmp_path / "codex_pr4_a.db")
    env_toml = tmp_path / "env_alert_rules.toml"
    env_toml.write_text("[pace]\nmin_elapsed_days = 7\n", encoding="utf-8")
    monkeypatch.setenv("MARKETING_APP_ALERT_CONFIG", str(env_toml))

    # 高#1: 時刻手動指定なしで先発 A の生成中に後発 B が完了・保存 -> 後発 B が優先され A は拒否される
    b_result_holder: list[Any] = []

    def _slow_a_generator(pack: FactPack, cfg: InsightConfig):
        time.sleep(0.01)
        b_res = generate_and_save_insight(
            db_path,
            scope_type=SCOPE_TERM,
            scope_key="D1-2026A",
            reference_date="2026-06-20",
            engine=ENGINE_DETERMINISTIC,
        )
        b_result_holder.append(b_res)
        time.sleep(0.01)
        return generate_insight_for_pack(pack, cfg, engine=ENGINE_DETERMINISTIC)

    a_res = generate_and_save_insight(
        db_path,
        scope_type=SCOPE_TERM,
        scope_key="D1-2026A",
        reference_date="2026-06-20",
        generator_fn=_slow_a_generator,
    )
    assert len(b_result_holder) == 1
    assert b_result_holder[0].saved is True
    assert a_res.saved is False
    assert a_res.save_reason == "newer_record_exists"
    stored = load_insight_summary(
        db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20"
    )
    assert stored is not None
    assert stored.created_at == b_result_holder[0].record.created_at

    # 高#2: MARKETING_APP_ALERT_CONFIG で指定した TOML を変更すると is_fresh=False になる
    assert get_saved_insight(db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20").is_fresh is True
    env_toml.write_text("[pace]\nmin_elapsed_days = 29\n", encoding="utf-8")
    assert get_saved_insight(db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20").is_fresh is False

    # 低#8: 不正 CSV のエラーログ追記（import_logs のみ）では鮮度が失効しない
    generate_and_save_insight(db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20")
    assert get_saved_insight(db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20").is_fresh is True
    log_import("applications", "broken.csv", 0, "error", ["列不足"], db_path)
    assert get_saved_insight(db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20").is_fresh is True

    # 高#3-a: 申込2日分を 8+8 -> 0+16 の同合計直接 UPSERT でも鮮度失効を検知
    upsert_applications_daily(
        pd.DataFrame(
            [
                {"date": "2026-06-19", "course_id": "D1", "term_id": "D1-2026A", "applications": 0},
                {"date": "2026-06-20", "course_id": "D1", "term_id": "D1-2026A", "applications": 16},
            ]
        ),
        db_path,
    )
    assert get_saved_insight(db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20").is_fresh is False

    # 高#3-b: アラート未確認 ID {1,4} -> {2,3} の同件数・同ID合計入替でも鮮度失効を検知
    alert_ids = insert_alert_history_records(
        [
            {
                "detected_at": f"2026-06-20T10:0{i}:00+09:00",
                "reference_date": "2026-06-20",
                "fingerprint": f"fp_swap_{i}",
                "rule_id": "pace_critical",
                "severity": "critical",
                "term_id": "D1-2026A",
                "course_name": "実践講座",
                "scope_label": "実践講座（D1-2026A）",
                "metric_name": "進捗指数",
                "metric_badge": "参考基準",
                "current_value": 0.5,
                "baseline_value": 0.9,
                "summary_text": f"遅延{i}",
                "detail_json": "{}",
                "delivery_mode": "dry_run",
                "delivery_status": "recorded",
                "delivery_error": None,
                "acknowledged": 0 if i in (0, 3) else 1,
            }
            for i in range(4)
        ],
        db_path,
    )
    generate_and_save_insight(db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20")
    assert get_saved_insight(db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20").is_fresh is True

    update_alert_acknowledged(alert_ids[0], True, db_path)
    update_alert_acknowledged(alert_ids[3], True, db_path)
    update_alert_acknowledged(alert_ids[1], False, db_path)
    update_alert_acknowledged(alert_ids[2], False, db_path)
    assert get_saved_insight(db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20").is_fresh is False


def test_codex_pr4_regression_aba_mid_build_active_boundary_cli_exit_and_dry_run_no_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """高#4・中#6・中#7・低#9: FactPack構築中ABA変更検知、締切日当日除外、stale時終了コード1、未存在DB非作成。"""
    db_path = _seed_service_db(tmp_path / "codex_pr4_b.db")

    # 高#4: FactPack 構築中に目標が 1000 -> 200 -> 1000 と往復（ABA）しても単調世代で検知して再構築する
    import src.insights.service as service_mod

    orig_build = service_mod.build_fact_pack
    build_calls = 0

    def _aba_build_fact_pack(*args: Any, **kwargs: Any) -> FactPack:
        nonlocal build_calls
        build_calls += 1
        pack = orig_build(*args, **kwargs)
        if build_calls == 1:
            # 1回目構築中に 1000 -> 200 -> 1000 の ABA 更新を発生させる
            for target_val in (200, 1000):
                upsert_course_master(
                    pd.DataFrame(
                        [
                            {
                                "course_id": "D1",
                                "course_name": "実践講座",
                                "landing_page": "/lp/d1",
                                "term_id": "D1-2026A",
                                "term_name": "実践講座 D1-2026A",
                                "recruitment_start": "2026-06-01",
                                "recruitment_end": "2026-06-30",
                                "course_start": "2026-07-01",
                                "target_applications": target_val,
                                "ad_budget_jpy": 400000,
                            }
                        ]
                    ),
                    db_path,
                )
        return pack

    monkeypatch.setattr(service_mod, "build_fact_pack", _aba_build_fact_pack)
    aba_res = generate_and_save_insight(db_path, scope_type=SCOPE_TERM, scope_key="D1-2026A", reference_date="2026-06-20")
    assert build_calls == 2
    assert aba_res.saved is True
    assert aba_res.is_fresh is True
    monkeypatch.setattr(service_mod, "build_fact_pack", orig_build)

    # 中#6: 締切日当日（2026-06-30）は progress.py と同様に「終了」扱いのため --active-only から除外される
    act_on_deadline = generate_batch_insights(db_path, reference_date="2026-06-30", active_only=True, dry_run=True)
    assert act_on_deadline == []
    act_before_deadline = generate_batch_insights(db_path, reference_date="2026-06-29", active_only=True, dry_run=True)
    assert [r.record.scope_key for r in act_before_deadline] == ["D1-2026A"]

    # 中#7: 生成中にデータ更新されて stale_source_generation が残ると CLI は終了コード 1 を返す
    def _stale_batch(*args: Any, **kwargs: Any):
        def _mut_gen(pack: FactPack, cfg: InsightConfig):
            upsert_applications_daily(
                pd.DataFrame([{"date": "2026-06-20", "course_id": "D1", "term_id": "D1-2026A", "applications": 77}]),
                db_path,
            )
            return generate_insight_for_pack(pack, cfg, engine=ENGINE_DETERMINISTIC)

        return [
            generate_and_save_insight(
                db_path,
                scope_type=SCOPE_TERM,
                scope_key="D1-2026A",
                reference_date="2026-06-20",
                generator_fn=_mut_gen,
            )
        ]

    monkeypatch.setattr("src.insights.cli.generate_batch_insights", _stale_batch)
    rc_stale = cli_main(["generate", "--db", str(db_path), "--reference-date", "2026-06-20", "--term-id", "D1-2026A"])
    assert rc_stale == 1

    # 低#9: --dry-run で未存在 DB パスを指定しても空 DB ファイルを作らず終了する
    missing_db = tmp_path / "does_not_exist.db"
    with pytest.raises(FileNotFoundError):
        generate_and_save_insight(missing_db, reference_date="2026-06-20", dry_run=True)
    assert not missing_db.exists()


@pytest.mark.slow
def test_codex_pr4_regression_one_million_ga4_rows_read_and_generation_under_100ms(tmp_path: Path) -> None:
    """中#5: GA4 100 万行級 DB でも初回要約読込と世代ハッシュ算出が 100ms 未満で完了する。"""
    import sqlite3
    import time

    db_path = _seed_service_db(tmp_path / "perf_1m.db")
    generate_and_save_insight(db_path, scope_type=SCOPE_OVERALL, scope_key=OVERALL_SCOPE_KEY, reference_date="2026-06-20")

    # 高速に 100 万行の合成 GA4 データを投入（単一トランザクションで数秒）
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute("PRAGMA journal_mode = MEMORY;")
        conn.execute(
            """
            WITH RECURSIVE cnt(x) AS (
                SELECT 1
                UNION ALL
                SELECT x + 1 FROM cnt WHERE x < 1000000
            )
            INSERT OR IGNORE INTO ga4_daily (
                date, landing_page, channel_group, sessions, total_users,
                new_users, engaged_sessions, form_start, application_submit
            )
            SELECT
                '2025-01-01',
                '/lp/perf_' || (x / 10),
                'ch_' || (x % 10),
                10, 8, 5, 6, 2, 1
            FROM cnt
            """
        )
        conn.commit()
    finally:
        conn.close()

    t0 = time.perf_counter()
    view = get_saved_insight(db_path, scope_type=SCOPE_OVERALL, scope_key=OVERALL_SCOPE_KEY, reference_date="2026-06-20")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert view.record is not None
    assert view.is_fresh is True
    assert elapsed_ms < 100.0, f"100万行DBの保存済み要約読込が 100ms を超過: {elapsed_ms:.1f}ms"

