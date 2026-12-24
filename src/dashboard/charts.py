"""Interactive Plotly chart builders for the AerialShield AI Streamlit dashboard."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def make_constellation_figure(
    rx_symbols: np.ndarray,
    constellation_points: np.ndarray,
    modulation: str,
) -> go.Figure:
    """Plot received I/Q constellation symbols alongside ideal Sionna constellation points."""
    flat_rx = rx_symbols.reshape(-1)[:1200]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=flat_rx.real,
            y=flat_rx.imag,
            mode="markers",
            name="Received Symbols",
            marker=dict(size=5, opacity=0.55, color="#38bdf8"),
        )
    )
    pts = constellation_points.reshape(-1)
    fig.add_trace(
        go.Scatter(
            x=pts.real,
            y=pts.imag,
            mode="markers",
            name=f"Ideal {modulation}",
            marker=dict(size=11, symbol="x", color="#f43f5e", line=dict(width=2)),
        )
    )
    fig.update_layout(
        title=f"Baseband Constellation ({modulation})",
        xaxis_title="In-Phase (I)",
        yaxis_title="Quadrature (Q)",
        height=390,
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def make_llr_histogram(llrs: np.ndarray) -> go.Figure:
    """Plot histogram of |LLR| soft bit magnitudes."""
    abs_llrs = np.abs(llrs.reshape(-1))[:4000]
    fig = px.histogram(
        x=abs_llrs,
        nbins=40,
        title="Sionna Demapper |LLR| Confidence Distribution",
        labels={"x": "|LLR| Magnitude", "y": "Bit Count"},
        template="plotly_dark",
        color_discrete_sequence=["#22c55e"],
    )
    fig.update_layout(height=390, showlegend=False)
    return fig


def make_distance_sweep_figure(sweep_rows: List[Dict]) -> go.Figure:
    """Plot SINR and BER across distance from a live environment sweep."""
    df = pd.DataFrame(sweep_rows)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=df["distance_m"], y=df["sinr_db"], mode="lines+markers", name="SINR (dB)", yaxis="y1")
    )
    fig.add_trace(
        go.Scatter(
            x=df["distance_m"],
            y=np.clip(df["ber"], 1e-5, 0.5),
            mode="lines+markers",
            name="BER",
            yaxis="y2",
        )
    )
    fig.update_layout(
        title="Live Environmental Sweep: SINR & BER vs Distance",
        xaxis_title="Distance (m)",
        yaxis=dict(title="SINR (dB)"),
        yaxis2=dict(
            title="BER (log, floor 1e-5)",
            overlaying="y",
            side="right",
            type="log",
            range=[-5.2, 0.0],
            dtick=1,
            tickformat=".0e",
            showgrid=False,
        ),
        height=380,
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def make_confusion_matrix_figure(eval_dict: Dict) -> go.Figure:
    """Plot 2x2 confusion matrix heatmap for a selected model."""
    z = [[eval_dict["tn"], eval_dict["fp"]], [eval_dict["fn"], eval_dict["tp"]]]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Pred Normal (0)", "Pred Anomaly (1)"],
            y=["True Normal (0)", "True Anomaly (1)"],
            text=z,
            texttemplate="%{text}",
            colorscale="Blues",
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix — {eval_dict['model_name']}",
        height=340,
        template="plotly_dark",
    )
    return fig
