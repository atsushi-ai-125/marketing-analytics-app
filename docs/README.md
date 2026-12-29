# `docs/` ドキュメント案内図（SSOT と参照区分）

新しいセッションで AI エージェントや開発者が迷わず最新の仕様だけを参照できるよう、`docs/` 配下の 12 ファイルを役割別に分類しています。

---

## 1. 現行仕様（SSOT：実装・改修時に参照する正本）

機能実装や改修時は、まず以下の 5 ファイルを正本として参照してください。

| ファイル | 役割 |
|---|---|
| [requirements.md](requirements.md) | 発注書ベースの要件一覧（必須 M / 推奨 R / 任意 O）と受入条件 |
| [metrics_and_policy.md](metrics_and_policy.md) | CVR・CPA・進捗ペースの指標定義、異常データ処理方針、M-5 性能目標 |
| [architecture.md](architecture.md) | 技術スタック、ディレクトリ構成、DB 設計、フェーズ 1 画面設計（最新実装状況は [TASKS.md](../TASKS.md)、現行画面構成は [app.py](../app.py) 参照） |
| [ui_ux_guidelines.md](ui_ux_guidelines.md) | 全画面共通のセマンティックカラー、結論ファースト、文字切れ防止ルール |
| [production_design.md](production_design.md) | 本番導入設計（O-4：2 段階 AWS 構成、RBAC 権限マトリクス、認証・シークレット管理、PII/事業数値保護、本番データ切替・コスト管理） |

## 2. 運用・レビュー手順

| ファイル | 役割 |
|---|---|
| [review_workflow.md](review_workflow.md) | 日常レビュー手順（`scripts/codex_review.ps1` 実行・AWS 前提トリアージ基準） |
| [m5_verification_protocol.md](m5_verification_protocol.md) | 節目レビュー（M-5 総合検証）の計測条件・禁止事項・記録フォーマット |

## 3. 意思決定ログ・検証記録・データ調査（必要時のみ参照）

| ファイル | 役割・参照上の注意 |
|---|---|
| [discussion_notes.md](discussion_notes.md) | 方針転換・代替案比較の時系列ログ（経緯を辿りたいときのみ参照） |
| [verification_m5.md](verification_m5.md) | M-5 効果確認（Round 1 / Round 2）の実測レポート |
| [data_analysis.md](data_analysis.md) | 提供ダミーデータ 4 CSV の全件調査結果。<br>**⚠️ 異常検知（O-1）・LLM 要約（O-2）の設計・実装では、ダミーデータ固有の異常日付・講座 ID をハードコードする過学習防止のため参照禁止** |

## 4. 履歴・アーカイブ（現行仕様へ統合済み・通常は参照不要）

| ファイル | 位置づけ |
|---|---|
| [ui_ux_review_proposals.md](ui_ux_review_proposals.md) | 2026-12-02 時点の初期 UI/UX 改善提案（確定内容は `architecture.md` / `ui_ux_guidelines.md` へ反映済み） |
| [open_questions.md](open_questions.md) | 初期要件整理時の確認課題メモ（合意内容は `metrics_and_policy.md` / `architecture.md` へ反映済み） |
