"""O-3（着地予測・フォーキャスト）Plotly 累積推移グラフ生成。"""

from __future__ import annotations

import plotly.graph_objects as go

from src.analytics.forecast import TermForecastResult


def build_forecast_trajectory_figure(res: TermForecastResult) -> go.Figure:
    """確定実績（濃紺実線）・標準予測（点線）・R-A シナリオ幅（分岐帯）・目標線を描画する。"""
    fig = go.Figure()
    traj = res.daily_trajectory
    if not traj:
        fig.update_layout(height=340, margin=dict(t=40, b=40, l=45, r=25))
        return fig

    dates = [p.date for p in traj]
    actual_y = [p.actual_cumulative for p in traj]
    forecast_y = [p.forecast_cumulative for p in traj]

    y_candidates: list[float] = [float(res.target_applications)] if res.target_applications > 0 else []
    y_candidates.extend(float(v) for v in actual_y if v is not None)
    y_candidates.extend(float(v) for v in forecast_y if v is not None)

    # R-A シナリオ幅（基準日 >= t のみ存在、下限〜上限を淡グレー半透明帯で描画）
    if res.range_available:
        range_pts = [p for p in traj if p.range_low is not None and p.range_high is not None]
        if range_pts:
            r_dates = [p.date for p in range_pts]
            r_lows = [float(p.range_low) for p in range_pts if p.range_low is not None]
            r_highs = [float(p.range_high) for p in range_pts if p.range_high is not None]
            y_candidates.extend(r_highs)
            fig.add_trace(
                go.Scatter(
                    x=r_dates + r_dates[::-1],
                    y=r_highs + r_lows[::-1],
                    fill="toself",
                    fillcolor="rgba(148, 163, 184, 0.24)",
                    line=dict(color="rgba(148, 163, 184, 0.45)", width=1),
                    name=f"過去形状シナリオ幅 (R-A / 有効{len(res.valid_range_term_ids)}回)【推定】",
                    hoverinfo="skip",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=actual_y,
            mode="lines",
            name="確定実績【申込システム実測】",
            line=dict(color="#0f172a", width=3),
            connectgaps=False,
        )
    )

    model_lbl = "線形外挿 (暫定)" if res.uses_linear_fallback else f"標準予測 ({res.applied_model or 'M1'})"
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=forecast_y,
            mode="lines",
            name=f"{model_lbl}【推定値】",
            line=dict(color="#334155", width=2.5, dash="dot"),
            connectgaps=False,
        )
    )

    # 基準日垂直ライン（add_vline + text annotation の日付軸バグ回避のため scatter/shape で統一）
    max_y = max(y_candidates, default=100.0)
    y_upper = max(max_y * 1.18, 10.0)
    fig.add_shape(
        type="line",
        x0=res.reference_date,
        x1=res.reference_date,
        y0=0,
        y1=y_upper,
        line=dict(color="#64748b", width=1.4, dash="dashdot"),
    )
    fig.add_annotation(
        x=res.reference_date,
        y=y_upper * 0.96,
        text=f"基準日 {res.reference_date}",
        showarrow=False,
        xanchor="left",
        xshift=6,
        font=dict(size=11, color="#334155"),
        bgcolor="rgba(255,255,255,0.88)",
    )

    if res.target_applications > 0:
        fig.add_hline(
            y=res.target_applications,
            line_dash="dash",
            line_color="#475569",
            line_width=1.6,
            annotation_text=f"目標 {res.target_applications:,} 件",
            annotation_position="top right",
            annotation_font_size=11,
            annotation_font_color="#334155",
            annotation_bgcolor="rgba(255,255,255,0.88)",
        )

    fig.update_layout(
        title=dict(
            text=f"{res.course_name}（{res.term_id}）：累積申込実績と着地予測軌道",
            x=0.0,
            xanchor="left",
        ),
        xaxis_title="日付",
        yaxis_title="累積申込数（件）",
        yaxis_range=[0, y_upper],
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
        height=410,
        margin=dict(t=52, b=96, l=55, r=25),
    )
    return fig
