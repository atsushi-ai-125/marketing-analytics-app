"""画面 R-2：講座・目標管理パッケージ。

既存呼び出し元・テストとの後方互換のため、旧 `src/ui/page_master.py` で定義されていた全シンボルを
本パッケージ直下から再エクスポートする。
"""

from __future__ import annotations

from src.ui.page_master.add_panel import _render_add_panel
from src.ui.page_master.edit_panel import _render_edit_panel
from src.ui.page_master.helpers import (
    ADD_SUBMODE_EXISTING,
    ADD_SUBMODE_NEW,
    MODE_ADD,
    MODE_EDIT,
    _LIFECYCLE_BADGE,
    _build_overview_signature,
    _build_warning_ack_signature,
    _format_budget_hint,
    _format_date_input,
    _to_date,
)
from src.ui.page_master.page import render_page_master

__all__ = [
    "ADD_SUBMODE_EXISTING",
    "ADD_SUBMODE_NEW",
    "MODE_ADD",
    "MODE_EDIT",
    "render_page_master",
]
