# 本番導入設計書（任意要件 O-4）

本書は、マーケ数値管理App（`marketing-analytics-app`）をダミーデータによるローカル検証環境から、実データ・複数人で継続運用する**本番環境へ安全に導入するためのセキュリティ・権限・データ切替・運用設計**をまとめた正本（SSOT）です。

- **作成日**: 2026-12-29
- **対象要件**: 任意要件 O-4（本番導入を見据えた設計）および後続 O-5（クラウドへのデプロイ）の設計根拠
- **前提となる現行仕様**: [requirements.md](requirements.md) / [metrics_and_policy.md](metrics_and_policy.md) / [architecture.md](architecture.md)

> [!NOTE]
> 本書は Public リポジトリ管理対象（M-6 準拠）のため、特定のアカウント識別子・メールアドレス・公開 URL・認証トークン・プロファイル名等の秘匿情報は一切含めず、汎用的なアーキテクチャおよび運用設計として記述しています。

---

## 1. 設計スコープと 2 段階アーキテクチャ

本アプリは **Streamlit（WebSocket による常駐 Python サーバー）＋ SQLite（ローカル DB ファイル）** の 8 画面構成（分析 6 画面＋管理 2 画面）です。クラウド公開にあたっては、目的と制約が異なる **「短期実証（O-5）」** と **「本番長期運用（教育 PF チーム実導入）」** を明確に分離して設計します。

| 観点 | 短期実証構成（O-5：クラウド公開デモ） | 本番長期運用構成（実データ・チーム導入） |
|---|---|---|
| **想定データ** | 提供ダミーデータのみ（個人情報・実事業数値なし） | 実運用の GA4・広告・申込実績・講座目標マスタ |
| **想定利用者** | 検証担当者（少数・招待制） | 管理者・マーケ担当者・閲覧専用者（複数人同時利用） |
| **実行基盤** | **AWS App Runner ＋ Amazon ECR**（利用可否・WebSocket 確認が事前ゲート。不可時は §1.2 代替方針） | **Amazon ECS Fargate**（AWS 公式推奨の ECS Express Mode 含む。オートスケール・ヘルスチェック・HTTPS 終端） |
| **データ保存** | コンテナ内 SQLite（起動時初期化・短期実証と割り切り） | **Amazon RDS for PostgreSQL**（マルチユーザー同時書込・自動日次バックアップ・VPC 閉域） |
| **認証・認可** | **Amazon Cognito User Pool**（メール招待制・セルフサインアップ禁止）＋ アプリ側最小オプトイン認証 | **Amazon Cognito User Pool**（MFA 必須・3 ロール用グループ連携／必要時 社内 IdP フェデレーション） |
| **シークレット** | IAM ロール ＋ AWS Secrets Manager（必要時） | IAM ロール（長期キーレス）＋ AWS Secrets Manager（定期ローテーション・監査ログ） |
| **データ更新** | 画面からの手動 CSV 投入（M-1 / M-4） | 初期は CSV 投入 → 定着後は **EventBridge Scheduler** による API 日次自動収集 |
| **O-2 要約** | 決定論エンジン既定（0 ms・追加推論費ゼロ・外部送信なし）／Bedrock は任意オプトイン | 決定論エンジン既定／上位モデル評価合格時のみ IAM ロール経由で Bedrock オプトイン |
| **IaC・ライフサイクル** | **Terraform**（S3 state 管理）で構築し、検証・デモ収録後に `terraform destroy` で完全片付け | **Terraform** ＋ GitHub Actions CI（[ci.yml](../.github/workflows/ci.yml)）で継続管理・CloudWatch 監視 |

### 1.1 本番長期運用の標準アーキテクチャ（目標構成）

```mermaid
flowchart LR
    USER["利用者ブラウザ\n(Admin / Operator / Viewer)"]
    COG["Amazon Cognito\n(招待制 / MFA / RBACグループ)"]
    subgraph VPC["VPC (本番ネットワーク境界)"]
        ALB["HTTPS 入口 (ALB / WAF)\n(TLS 1.2+ / 必要時 IP 制限)"]
        APP["マネージドコンテナ\n(Streamlit 8画面 + ヘッドレス層)"]
        RDS[("Amazon RDS for PostgreSQL\n(KMS暗号化 / 自動バックアップ)")]
    end
    SEC["AWS Secrets Manager\n(API資格情報 / Slack Webhook / DB鍵)"]
    LOG["Amazon CloudWatch Logs\n(監査・アプリ・異常ログ)"]
    EV["EventBridge Scheduler\n(日次バッチ / O-1通知 / O-2要約)"]
    ETL["上流 ETL コネクタ\n(GA4 / 広告API / 申込日次集計)\n※PIIはここで除外・集計"]
    SLK["Slack Incoming Webhook\n(O-1 緊急/週次通知)"]
    BDK["Amazon Bedrock\n(任意オプトイン時のみ)"]

    USER --> ALB
    USER -.-> COG
    ALB --> APP
    APP --> RDS
    APP --> SEC
    APP --> LOG
    APP -.-> BDK
    EV --> ETL --> RDS
    EV --> SLK
    ETL --> SEC
```

### 1.2 短期実証（O-5）の最小安全構成とフォールバック条件

```mermaid
flowchart LR
    DEMO["招待済み検証者"]
    COG["Amazon Cognito User Pool\n(メール招待制 / サインアップ禁止)"]
    ECR["Amazon ECR\n(アプリコンテナ格納)"]
    AR["AWS App Runner\n(HTTPS自動終端 / Streamlit + SQLite)"]
    CWL["CloudWatch Logs"]
    TF["Terraform + S3 State\n(終了後 terraform destroy 片付け)"]

    DEMO -->|"HTTPS"| AR
    AR -->|"boto3 認証検証"| COG
    ECR --> AR
    AR --> CWL
    TF -.->|"構築・削除管理"| AR
    TF -.->|"構築・削除管理"| COG
    TF -.->|"構築・削除管理"| ECR
```

> [!IMPORTANT]
> **O-5 着手時の事前ゲート（App Runner 利用可否・WebSocket 疎通）とフォールバック条件**
> - AWS 公式案内により **AWS App Runner は 2026 年 4 月 30 日より新規顧客受付を終了**（既存利用アカウントのみ継続可・新機能予定なし、公式推奨移行先は Amazon ECS）しているため、参照権限だけでは利用可否が決まらない。また、Streamlit は **WebSocket 常時通信が必須** である。
> - したがって O-5 着手時は、本格構築の前に **①対象アカウントでの App Runner / ECR の実利用可否（作成権限および新規受付終了の影響）** と **②最小画面での WebSocket 接続・再操作** を最初のゲートとして確認する。
> - いずれかが不可であった場合は、一般公開を伴う無認証ホスティングへ妥協せず、①認証保護可能な別環境での実証可否検討、または ②本書（O-4）＋ローカル実行・デモ動画（O-6）による品質担保へ切り替える。

---

## 2. ロール別権限マトリクス（RBAC）

想定利用者を責務に応じて **3 ロール** に分離し、最小権限の原則（Least Privilege）を適用します。

- **管理者（`admin`）**: 講座運営責任者・システム管理担当。全操作、ユーザー招待・権限付与、閾値設定、シークレット管理、監査ログ閲覧を担当。
- **マーケ担当者（`operator`）**: 日々のデータ更新・講座目標管理・分析・アラート対応を行う実務担当（非エンジニア想定）。
- **閲覧専用者（`viewer`）**: 経営層・講師・他部門メンバー。数値・グラフ・要約の閲覧のみ可能（データ改変・外部通知・CSV 持ち出しは不可）。

### 2.1 画面・機能別の操作権限マトリクス

| 機能区分 | 対象画面・操作（現行実装対応） | 管理者 (`admin`) | マーケ担当者 (`operator`) | 閲覧専用者 (`viewer`) | 補足・ガード条件 |
|---|---|---|---|---|---|
| **分析・確認** | 📊 目標進捗一覧・O-2 インサイト要約閲覧 | 閲覧可 | 閲覧可 | 閲覧可 | 全ロール共通の参照画面 |
| **分析・確認** | 📈 チャネル別 / 🔍 ファネル / 🔁 前回比較 / 🔮 着地予測 | 閲覧可 | 閲覧可 | 閲覧可 | 絞り込み・グラフ切替は読取専用 |
| **分析・確認** | 🔔 アラート履歴の閲覧・ドライラン確認 | 実行可 | 実行可 | 閲覧のみ | ドライランは DB 非書込・外部送信なし |
| **分析・操作** | 🔔 アラートの「確認済み（ack）」更新 | 更新可 | 更新可 | 不可 | 対応状況の記録操作 |
| **分析・操作** | 🔔 Slack 本番通知の手動送信 | 実行可 | 実行可 | 不可 | 誤送信防止のため確認ダイアログ必須 |
| **分析・操作** | 📊 O-2 インサイト要約の手動再生成 | 実行可 | 実行可 | 不可 | DB 書込・任意 Bedrock 課金を伴うため制限 |
| **データ管理** | 📥 データ取り込み（4 種 CSV 検証・投入） | 実行可 | 実行可 | 不可 | 冪等 UPSERT・単一トランザクション保護 |
| **マスタ管理** | ⚙️ 新規講座・募集回の登録、募集中回の目標/予算編集 | 実行可 | 実行可 | 不可 | 実績紐づき回の `course_id`/`landing_page` はロック |
| **マスタ管理** | ⚙️ 終了済み回のロック解除編集・未稼働回の削除 | 実行可 | 制限付き可* | 不可 | *基準カーブ `S(p)` 影響のため確認チェック＋監査必須（大規模運用時は `admin` 限定へ厳格化可） |
| **データ出力** | ⚙️ 最新マスタ CSV 出力（および将来の集計エクスポート） | 実行可 | 実行可 | 不可 | 非公開事業数値の持ち出し統制 |
| **システム管理** | アラート閾値設定（`config/alert_rules.toml`）変更 | 変更可 | 閲覧のみ | 不可 | 誤検知・見逃し影響が大きいため管理者限定 |
| **システム管理** | ユーザー招待・ロール変更・シークレット管理・監査ログ | 実行可 | 不可 | 不可 | Cognito / Secrets Manager / CloudTrail 管理 |

### 2.2 本番 RBAC・監査ログの実装設計

1. **UI 制御とロジック層の二段防御**
   - Cognito User Pool のグループ（`admin` / `operator` / `viewer`）を認証トークンの `cognito:groups` クレームから取得する。
   - UI 層（[app.py](../app.py)）では `viewer` に対して「🛠️ データ・設定管理」メニューおよび更新・送信ボタンを非表示／無効化しつつ、**サービス層（`src/ingestion/`, `src/alerts/`, `src/insights/`）入口でも実行ロールを検証**し、UI 迂回による不正更新を防ぐ。
2. **操作監査ログ（誰が・いつ・何を変えたか）**
   - 既存の `import_logs`（CSV 取込および R-2 `master_edit` 履歴）と `alert_history` に、`actor_id`（Cognito `sub` 等の不変ユーザー ID）および `actor_role` 列を追加する。
   - メールアドレス等の個人識別子を業務ログへ直接コピーせず、必要時のみ管理者が Cognito 側で `actor_id` と突合する設計とする。

---

## 3. 認証・認可とネットワーク公開範囲

### 3.1 認証方式
- **認証基盤**: **Amazon Cognito User Pool** を採用する。
  - **メール招待制・セルフサインアップ禁止**: 管理者が事前登録したメールアドレスのみ招待メール（仮パスワード発行・初回ログイン時変更）でアカウントを有効化でき、画面上からの新規登録を完全に遮断する。
  - **パスワード・MFA・セッション**: 8 文字以上（大小英字・数字必須）、本番運用では **TOTP 等の MFA（多要素認証）を必須**とする。アクセストークン有効期限は短め（例：60 分）、リフレッシュトークンは業務実態に合わせ 1〜7 日とし、退職・異動時は Cognito 側で即時無効化（GlobalSignOut＋ユーザー無効化）する。
  - **社内 IdP 連携（拡張）**: 組織で Google Workspace や Microsoft Entra ID を運用している場合は、Cognito の外部 IdP（SAML 2.0 / OIDC）連携を有効化し、入社・退職アカウント管理を一元化する。

### 3.2 公開範囲とネットワーク境界
- **HTTPS 強制・一般公開の禁止**: すべての通信を TLS 1.2 以上で暗号化し、未認証アクセスを遮断する。
- **本番ネットワーク分離**: RDS（PostgreSQL）は VPC のプライベートサブネットに配置し、インターネットから直接接続不可とする。アプリへの入口（ALB / CloudFront 等）には必要に応じて社内固定 IP / VPN 経由のアクセス制限（WAF / Security Group）を付与する。
- **管理ポートの閉鎖**: サーバーへ直接 SSH（TCP 22）を開放しない。保守接続が必要な場合でも AWS Systems Manager Session Manager 等の監査可能な経路のみに限定する。

### 3.3 短期実証（O-5）での認証ガード設計（Fail-Closed 原則）
- O-5 でクラウド公開する際は、外部ライブラリを追加せず既存の `boto3` のみを用いて、Cognito User Pool による認証ゲートをアプリ入口へ挟む。
- **Fail-Closed（設定漏れ時の無認証起動防止）**:
  - 公開用コンテナの起動エントリポイントでは `MARKETING_APP_AUTH_MODE=cognito` および必須 Cognito 環境変数（User Pool ID / App Client ID 等）の指定を必須とし、**いずれかが未設定または不正値の場合は無認証起動せず即座に起動を停止（異常終了）する**。
  - 認証なし（`none`）は、公開コンテナからは使用不可とし、ローカル開発での明示起動経路のみに限定する。
  - **O-5 受入条件**: 必須認証変数が欠落した状態で公開用起動コマンドを実行した場合に起動拒否されること、および未認証アクセスで画面本体が表示されないことを自動テスト・実機で確認する。

---

## 4. 認証情報・シークレット管理とローテーション方針

### 4.1 環境変数・シークレットの棚卸し

| 区分 | 変数・資格情報名 | 機密性 | 現行 / 本番 | 保管先（本番 AWS） |
|---|---|---|---|---|
| 現行設定 | `MARKETING_APP_DB_PATH` | 非機密 | 現行実装済 | コンテナ環境変数（本番 RDS 移行時は接続先へ切替） |
| 現行設定 | `MARKETING_APP_ALERT_CONFIG` | 非機密 | 現行実装済 | コンテナ環境変数（`config/alert_rules.toml` 既定） |
| 現行設定 | `MARKETING_APP_BASE_URL` | 非機密 | 現行実装済 | コンテナ環境変数（通知内リンク生成用） |
| 現行設定 | `INSIGHT_DEFAULT_ENGINE` / `AWS_REGION` / `BEDROCK_INSIGHT_MODEL_ID` | 非機密 | 現行実装済 | コンテナ環境変数（既定 `deterministic`） |
| **現行機密** | `SLACK_WEBHOOK_URL` | **機密** | 現行実装済 | **AWS Secrets Manager**（`https://hooks.slack.com/services/...` 検証・ログ非出力済） |
| **本番認証** | Cognito 設定（User Pool ID / App Client ID） | 低〜中 | O-5 / 本番 | コンテナ環境変数（クライアントシークレット使用時のみ Secrets Manager） |
| **本番機密** | RDS PostgreSQL 接続パスワード | **機密** | 本番追加 | **AWS Secrets Manager**（自動ローテーション対象） |
| **本番機密** | GA4 Data API 資格情報（WIF / サービスアカウント） | **機密** | 本番追加 | Workload Identity Federation 優先、鍵利用時は **Secrets Manager** |
| **本番機密** | 広告 API 資格情報（Google / Meta / X Ads） | **機密** | 本番追加 | **AWS Secrets Manager**（媒体ごとに分離格納） |
| **本番機密** | 申込システム日次集計連携の API 資格情報 | **機密** | 本番追加 | **AWS Secrets Manager**（読取・集計専用最小権限アカウント） |

### 4.2 保管・参照の 4 原則
1. **Git・コード・Terraform state への平文混入禁止（M-6）**
   - 認証情報・`.env` および Terraform 機密・状態ファイル（`*.tfvars`［`!*.tfvars.example` を除く］、`backend.hcl`、`*.tfstate`、`*.tfstate.*`、`*.tfplan`、`.terraform/`）はすべて [`.gitignore`](../.gitignore) で除外する。リポジトリにはダミー値テンプレート [`.env.example`](../.env.example) のみを配置する。
   - Secrets Manager のシークレット値は Terraform 変数や `aws_secretsmanager_secret_version` で渡さず（state 平文残留防止）、AWS CLI 等の帯域外手順で登録し、Terraform からは `data "aws_secretsmanager_secret"` で ARN のみ参照する。
2. **長期アクセスキーレス（IAM ロール優先）**
   - AWS 内部連携（Bedrock 任意オプトイン、Secrets Manager 読取、S3 バックアップ、CloudWatch Logs）には固定の `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` を発行せず、コンテナ／バッチ実行用 IAM ロールによる一時認証情報を使う。
3. **最小権限ポリシー**
   - Secrets Manager は対象シークレット ARN に限定した `secretsmanager:GetSecretValue` のみ許可し、Bedrock はオプトイン有効時のみ対象モデルへの `bedrock:InvokeModel` に限定する。
4. **出力・エラー時のマスキング**
   - 現行 [notifier.py](../src/alerts/notifier.py) の SSRF 検証・URL 非露出方針を全コネクタへ横展開し、例外メッセージ・UI 警告・CloudWatch Logs へ認証情報本体を一切出力しない。

### 4.3 ローテーション周期と漏洩時インシデント対応

| 対象 | 定期ローテーション周期 | 臨時ローテーション契機 |
|---|---|---|
| RDS DB パスワード | 30〜90 日（Secrets Manager 自動ローテーション） | 漏洩疑い・権限変更時 |
| Slack Webhook URL / 外部 API トークン | 90 日ごとの棚卸し・計画更新 | 担当者異動／退職・ログ異常検知時 |
| AWS IAM 認証 | ロール一時トークン自動更新（数時間単位） | IAM ポリシー見直し時 |

**漏洩疑い時の初動フロー（4 ステップ）**：
1. **即時遮断・失効**: 該当 Webhook / API トークン / パスワードを即時失効・再発行し、Secrets Manager を更新。
2. **影響調査**: AWS CloudTrail（Secrets Manager 取得履歴）および CloudWatch Logs・各 API 側監査ログで不正利用有無を確認。
3. **原因除去**: 流出経路（設定ミス・端末・権限過多等）を特定し修正。
4. **記録・再発防止**: インシデント記録とチェックリスト更新。

---

## 5. 個人情報（PII）および非公開事業数値の保護設計

### 5.1 個人情報（PII）非保持の原則と履歴テーブルの保護
- **実績・マスタ 4 テーブル（日次集計・PII 非保持）**: `course_master`, `ga4_daily`, `ads_daily`, `applications_daily` はすべて **日次集計粒度** であり、受講生の氏名・メールアドレス・電話番号・住所・IP アドレス・個人 ID 等の PII を構造上保持しない。
- **本番データ連携時の境界ルール**:
  - 申込システム（Omnicampus 等）には個人単位の申込レコードが存在するが、**本アプリ DB へ個人明細を取り込まない**。
  - 必ず上流側（申込システムの集計エクスポートまたは専用 ETL）で `date × course_id × term_id` の日次件数へ集計・匿名化した結果のみを受け取ることで、PII 漏洩リスクを構造的に排除する。
- **運用履歴テーブルの PII 混入対策（`import_logs` 等）**:
  - 運用履歴テーブル（`import_logs`, `alert_history`, `insight_summaries`）および `source_generation_state` は集計テーブルと区別して管理する。
  - 現行 [loader.py](../src/ingestion/loader.py) の `import_logs` はアップロード元の `file_name` や検証警告（`warnings_json`）を記録するため、元ファイル名に担当者氏名等が含まれる場合はそのまま履歴に残る。本番導入時は **DB 保存前に `file_name` を取込 ID（例：`import_<timestamp>_<uuid>`）や種別ラベルへ置換・サニタイズ** し、`warnings_json` にも生の入力セル値や個人識別子が出力されないよう記録項目を点検・制限する。

### 5.2 非公開事業数値の保護
PII を持たない一方で、本アプリは **広告費・CPA・申込実数・講座目標値という社外秘の経営・マーケ数値** を扱うため、以下の多層防御を適用する。

1. **暗号化**: 通信経路（TLS 1.2+）および保管領域（RDS / S3 / EBS の AWS KMS 暗号化）を常時有効化する。
2. **持ち出し・共有の統制**: CSV 出力権限を `admin` / `operator` に限定し、URL の社外共有禁止および `viewer` の画面閲覧限定を徹底する。
3. **ログ・通知への露出抑制**: Slack 通知には必要最小限の異常指標とアプリへのリンクのみを載せ、全講座明細や認証情報は載せない。通知先チャンネルは社内の権限管理されたプライベートチャンネルに限定する。
4. **O-2（インサイト要約）のデータ保護**:
   - 既定は改善済み決定論エンジン（ローカル完結・外部送信ゼロ・追加推論費ゼロ）のため、事業数値が外部モデルへ送信されることはない。
   - 将来 Amazon Bedrock をオプトインする場合も、送信データは事前集計済みの構造化 Fact Pack（PII 非含有）のみに限定し、AWS Bedrock の「顧客データをモデル学習・改善に利用しない」規約と利用リージョン固定のもとで運用する。

---

## 6. ダミーデータ → 本番データソース切替手順と運用移行

業務への影響と数値ズレを防ぐため、**Step A（現行 CSV 契約での安全切替・並行運用）** と **Step B（定着後の API 自動収集・DB 拡張）** の 2 段階で移行します。

### 6.1 事前ゲート（Step 0）：本番 GA4 の申込完了イベント計測可否判定

[requirements.md](requirements.md) 記載のとおり、本番環境では申込ボタンクリック後に外部申込システムへ遷移するため、GA4 で `keyEvents_application_submit` が取得できない場合がある。一方で現行実装では [validators.py](../src/ingestion/validators.py) の必須列チェックおよび [schema.py](../src/db/schema.py) の `application_submit INTEGER NOT NULL` 制約により、同列が無い CSV は初期取込自体が失敗する。また、未計測を `0` で埋める処理は「欠損の勝手な 0 補完禁止」ルールに反する。

そのため、**Step A 着手前に必ず本番 GA4 の計測仕様を確認** し、取得不能と判明した場合は以下を **先行改修してから Step A へ進む**：
1. **取込・保存層**: `keyEvents_application_submit` 欠落／未計測を `0` と明確に区別できるよう、バリデータ任意列化および DB `application_submit` の `NULL` 許容化（未計測フラグ管理）を行う。
2. **分析・UI 表示**: 既存ポリシー（[metrics_and_policy.md](metrics_and_policy.md)）どおり、ファネル分析（R-1）は **LP 到達（`sessions`）→ フォーム遷移（`form_start`）の 2 段階＋全体申込実数【実測】並置**、チャネル別 CVR（M-2）は ①フォーム遷移率＋全体実申込 CVR（実測÷GA4）、CPA（M-2）は **広告媒体別 CPA（広告費÷媒体申告 CV）** を主指標として画面注記に明示する。

### 6.2 Step A：初期本番切替手順（1〜2 週間の並行運用）

1. **本番環境の分離と DB 初期化（ダミーデータ混入ゼロ確認）**
   - 検証環境（ダミーデータ）と本番環境で DB・S3 バケット・Cognito User Pool を完全に分離する。
   - 本番 DB を新規初期化し、4 実績・マスタテーブルの登録件数が 0 件であることを確認する。
2. **本番データ形式と現行 4 種 CSV 契約の照合**
   - UTF-8（BOM なし）、`ga4_daily` の `YYYYMMDD` 自動正規化、他 3 種の `YYYY-MM-DD`、欠損 0 補完禁止（検知・警告）が本番エクスポートと一致するかサンプル検証する（Step 0 改修済み時はその新契約で検証）。
   - `course_master` の `landing_page` 表記揺れ（末尾スラッシュ有無・クエリ文字列除去）を事前統一する。
3. **マスタ先行登録 → 過去実績投入 → 独立検算**
   - まず `course_master`（過去 1〜2 年分の完了済み募集回＋現在募集中講座）を登録する（U 字カーブ基準 `S(p)` および O-3 予測の母集団確保のため）。
   - 続けて過去・直近の実績 3 種を投入し、既存の集計スプレッドシートと **申込実数・セッション数・広告費・CVR・CPA を独立照合（誤差 0 確認）** する。
4. **並行運用と閾値チューニング（1〜2 週間）**
   - 既存スプレッドシート集計と並行して運用し、非エンジニア担当者が [README.md](../README.md) の M-4 手順どおり更新できること、および O-1 アラート閾値（`config/alert_rules.toml`）の誤検知・見逃しがないことを確認したうえで本切替する。

### 6.3 Step B：定着後の自動連携・データ量拡張

1. **上流 API 自動収集の差し込み（既存分析層の無改修再利用）**
   - 本アプリは UI 非依存の取込層（`src/ingestion/`）およびヘッドレス分析層（`src/analytics/service.py`）を分離済みのため、計算ロジックを変えずに上流へ `EventBridge Scheduler` 駆動の日次収集ジョブ（GA4 Data API → 広告各社 API → 申込日次集計 → `src/ingestion/loader.py` 相当の検証・UPSERT → O-1 通知 CLI / O-2 要約 CLI）を接続できる。
2. **データ量増加・モデル高度化の移行基準**
   - **SQLite → RDS for PostgreSQL**: 複数人同時更新・常駐マルチユーザー本番稼働へ移行する時点で、`src/db/repository/` の接続・SQL 層を PostgreSQL へ差し替える（日次集計構造と主キー・複合インデックス設計はそのまま継承可能）。
   - **データ保持・アーカイブ**: ホットデータは直近 5 年分（約 50〜60 万行目安）とし、5 年超は年次で S3（Parquet / CSV 圧縮）へアーカイブ退避する。
   - **基準カーブ・予測モデルの高度化**: 完了済み募集回が十分に蓄積された段階（目安：200 回超）で、講座タイプ・季節・募集期間帯による層別化、異常回（障害回等）の除外フラグ、および O-3 評価 CLI を用いた上位モデルの再検証を行う。

---

## 7. コスト管理・監視・バックアップ・停止（O-5 片付け）方針

### 7.1 短期実証（O-5）のコスト管理と片付け手順
- **コスト抑制**: App Runner（最小 vCPU / メモリ構成・検証時以外は一時停止または即破棄）、O-2 は決定論既定（追加推論費ゼロ）、Secrets Manager は不要なら作成しない（作成時は月額課金が残るため削除必須）。
- **誤爆防止と確実な片付け（Terraform 標準フロー）**:
  1. ファイル作成前に `git check-ignore` で `terraform.tfvars` / `backend.hcl` / `*.tfstate` / `*.tfplan` / `.terraform/` が除外対象であることを確認し、`allowed_account_ids` で実行対象アカウントを固定したうえで、`terraform plan -out=...` の差分確認後にのみ `apply` する。
  2. O-5 動作確認・スクリーンショット取得・O-6 デモ動画収録が完了したら、速やかに以下を実施する：
     - `terraform plan -destroy` で削除対象を確認 → `terraform destroy` 実行
     - Terraform 管理外リソース（Secrets Manager シークレット等があれば）を CLI で削除
     - Terraform state 用 S3 バケットを削除
     - AWS マネジメントコンソールで残存リソース 0 件（App Runner / ECR / Cognito / S3 / CloudWatch Logs / Secrets Manager）を目視確認

### 7.2 本番運用の監視・バックアップ・継続品質ゲート
- **監視・通知**: CloudWatch Logs でアプリ・日次収集・O-1 通知のエラーログを監視し、エラー発生時および AWS Budgets の月額予算しきい値超過時に管理者へ自動アラート通知する。
- **バックアップと復旧訓練**: RDS 自動日次バックアップ（保持期間 14〜30 日・ポイントインタイムリカバリ有効）を有効化し、四半期に 1 回は検証環境へのリストア手順を確認する。
- **継続品質ゲート**: 導入済みの GitHub Actions CI（[ci.yml](../.github/workflows/ci.yml)）により、機能改修や設定変更のたびに Linux（Python 3.12）環境で自動テストを自動実行し、指標計算や検証ガードの回帰を防止する。
