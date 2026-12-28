"""O-2 PR 5（トップ画面 M-3 インサイト要約パネル統合・講座切替・遷移連携）の AppTest UI テスト。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.db.repository import load_insight_summary, upsert_applications_daily
from src.insights import (
    ENGINE_BEDROCK,
    ENGINE_DETERMINISTIC,
    OVERALL_SCOPE_KEY,
    SCOPE_OVERALL,
    SCOPE_TERM,
    build_deterministic_payload,
    build_overall_fact_pack,
    generate_and_save_insight,
    generate_insight_for_pack,
)
from tests.test_insights_bedrock import _FakeClientError, _SequenceBedrockClient, _converse_tool_response
from tests.test_insights_service import _seed_service_db

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.mark.ui
def test_ui_insight_panel_unsaved_preview_save_stale_and_term_switch(tmp_path: Path) -> None:
    """トップ画面 M-3 で未保存プレビュー表示→保存→最新表示→データ更新で鮮度警告→講座別切替（完了回含む）が動作する。"""
    db_path = _seed_service_db(tmp_path / "ui_insight.db")

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["db_path"] = str(db_path)
    at.run()
    assert not at.exception

    # 1) 初回未保存プレビューが描画され、DB への自動書込や Bedrock 呼出は発生していない
    md_all = "\n".join(m.value for m in at.markdown)
    assert "本日のインサイト要約" in md_all
    assert "未保存プレビュー" in md_all
    assert load_insight_summary(db_path, scope_type=SCOPE_OVERALL, scope_key=OVERALL_SCOPE_KEY, reference_date="2026-06-20") is None

    # 2) 参照元ファクト表（st.expander）が存在し、3件目以降の要約文・引用IDも折りたたみ内で読める
    ev_exp = next(e for e in at.expander if "要約の根拠・参照数値一覧を見る" in e.label)
    pack = build_overall_fact_pack(db_path, reference_date="2026-06-20")
    gen_res = generate_insight_for_pack(pack, engine=ENGINE_DETERMINISTIC)
    assert gen_res.verification.rendered is not None
    rendered = gen_res.verification.rendered.to_dict()
    extra_items = list(rendered["factor_candidates"][2:]) + list(rendered["channel_highlights"][2:])
    assert len(extra_items) >= 1
    exp_md = "\n".join(m.value for m in ev_exp.markdown)
    assert "追加の要約ポイント（3 件目以降）" in exp_md
    for item in extra_items:
        assert str(item["template_text"]) in exp_md
        for fid in item.get("fact_ids") or []:
            assert str(fid) in exp_md

    # 3) 「💾 要約を保存」クリックで SQLite へ保存され、最新（保存済み）へ切り替わる
    save_btn = next(b for b in at.button if b.key == f"insight_refresh_btn_{SCOPE_OVERALL}_{OVERALL_SCOPE_KEY}")
    save_btn.click().run()
    assert not at.exception
    saved = load_insight_summary(db_path, scope_type=SCOPE_OVERALL, scope_key=OVERALL_SCOPE_KEY, reference_date="2026-06-20")
    assert saved is not None
    md_saved = "\n".join(m.value for m in at.markdown)
    assert "未保存プレビュー" not in md_saved
    assert "引用根拠" in md_saved

    # 4) 元データ更新後に再描画すると鮮度切れ警告が表示される
    upsert_applications_daily(
        pd.DataFrame([{"date": "2026-06-20", "course_id": "D1", "term_id": "D1-2026A", "applications": 15}]),
        db_path,
    )
    at.run()
    assert not at.exception
    warn_texts = "\n".join(w.value for w in at.warning)
    assert "元データまたは設定が更新されています" in warn_texts

    # 5) 講座別インサイトへ切替し、完了済み募集回（C1-2026S）も選択・表示できる
    scope_radio = next(r for r in at.radio if r.key == "insight_scope_mode")
    scope_radio.set_value("講座別インサイト").run()
    assert not at.exception
    term_sel = next(s for s in at.selectbox if s.key == "insight_term_select")
    assert any("C1-2026S" in opt for opt in term_sel.options)
    term_sel.select("C1-2026S").run()
    assert not at.exception
    md_term = "\n".join(m.value for m in at.markdown)
    assert "C1-2026S" in md_term


@pytest.mark.ui
def test_ui_insight_panel_renders_saved_bedrock_and_fallback_and_navigates_with_params(tmp_path: Path) -> None:
    """保存済み AI 生成／フォールバック状態の双方で描画でき、推奨遷移ボタンで対象画面・講座・期間が引き継がれる。"""
    db_path = _seed_service_db(tmp_path / "ui_insight_nav.db")

    # 1) モック Bedrock 成功レコードを保存して描画確認
    pack = build_overall_fact_pack(db_path, reference_date="2026-06-20")
    ok_client = _SequenceBedrockClient([_converse_tool_response(build_deterministic_payload(pack), in_tokens=300, out_tokens=90)])
    r_ok = generate_and_save_insight(
        db_path,
        scope_type=SCOPE_OVERALL,
        scope_key=OVERALL_SCOPE_KEY,
        reference_date="2026-06-20",
        engine=ENGINE_BEDROCK,
        client=ok_client,
    )
    assert r_ok.saved is True

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["db_path"] = str(db_path)
    # 事前に D1-2026A を Paid Search のみに絞り込んだ状態を作り、全チャネル対象遷移で復元されることを検証
    at.session_state["shared_channels"] = {"D1-2026A": ["Paid Search"]}
    at.session_state["funnel_channels_D1-2026A"] = ["Paid Search"]
    at.session_state["channels_D1-2026A"] = ["Paid Search"]
    at.run()
    assert not at.exception
    md_ai = "\n".join(m.value for m in at.markdown)
    assert "AI生成（Bedrock）" in md_ai

    # 2) チャネル指定なしの推奨遷移ボタン押下で、対象画面・講座・期間だけでなく全チャネル復元まで反映される
    nav_btns = [b for b in at.button if (b.key or "").startswith("insight_nav_")]
    assert len(nav_btns) >= 1
    funnel_nav_btn = next(b for b in nav_btns if "ファネル" in b.label)
    funnel_nav_btn.click().run()
    assert not at.exception
    assert at.session_state["active_page"] == "🔍 ファネル分析"
    assert at.session_state.get("selected_term_id") == "D1-2026A"

    funnel_date = next(d for d in at.date_input if d.key == "funnel_date_range_D1-2026A_False")
    assert tuple(funnel_date.value) == (date(2026, 6, 1), date(2026, 6, 20))
    funnel_ch = next(m for m in at.multiselect if m.key == "funnel_channels_D1-2026A")
    assert len(funnel_ch.options) > 1
    assert set(funnel_ch.value) == set(funnel_ch.options)

    # 2b) 全解除（空配列）が残っている場合も、チャネル指定なしのインサイト遷移で全チャネル復元される
    at_empty = AppTest.from_file(APP_PATH, default_timeout=30)
    at_empty.session_state["db_path"] = str(db_path)
    at_empty.session_state["shared_channels"] = {"D1-2026A": []}
    at_empty.session_state["funnel_channels_D1-2026A"] = []
    at_empty.run()
    assert not at_empty.exception
    empty_nav_btn = next(
        b for b in at_empty.button if (b.key or "").startswith("insight_nav_") and "ファネル" in b.label
    )
    empty_nav_btn.click().run()
    assert not at_empty.exception
    empty_ch = next(m for m in at_empty.multiselect if m.key == "funnel_channels_D1-2026A")
    assert len(empty_ch.options) > 1
    assert set(empty_ch.value) == set(empty_ch.options)

    # 2c) 逆に M-3 からの通常遷移では既存のチャネル絞り込み（Paid Search のみ）が保持される
    at_normal = AppTest.from_file(APP_PATH, default_timeout=30)
    at_normal.session_state["db_path"] = str(db_path)
    at_normal.session_state["shared_channels"] = {"D1-2026A": ["Paid Search"]}
    at_normal.run()
    assert not at_normal.exception
    normal_dash_btn = next(b for b in at_normal.button if b.label == "📈 チャネル別ダッシュボード →")
    normal_dash_btn.click().run()
    assert not at_normal.exception
    assert at_normal.session_state["active_page"] == "📈 チャネル別ダッシュボード"
    normal_ch = next(m for m in at_normal.multiselect if m.key == "channels_D1-2026A")
    assert list(normal_ch.value) == ["Paid Search"]

    # 3) Bedrock フォールバック保存済みレコードもクラッシュせず描画される
    fb_client = _SequenceBedrockClient([_FakeClientError("AccessDeniedException", "denied")])
    r_fb = generate_and_save_insight(
        db_path,
        scope_type=SCOPE_TERM,
        scope_key="D1-2026A",
        reference_date="2026-06-20",
        engine=ENGINE_BEDROCK,
        client=fb_client,
    )
    assert r_fb.saved is True

    at2 = AppTest.from_file(APP_PATH, default_timeout=30)
    at2.session_state["db_path"] = str(db_path)
    at2.session_state["insight_scope_mode"] = "講座別インサイト"
    at2.session_state["insight_term_select"] = "D1-2026A"
    at2.run()
    assert not at2.exception
    md_fb = "\n".join(m.value for m in at2.markdown)
    assert "定型要約（AIフォールバック）" in md_fb
