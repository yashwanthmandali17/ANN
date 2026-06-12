import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


PALETTE = {
    "primary":   "#6366f1",
    "secondary": "#22d3ee",
    "accent":    "#f59e0b",
    "danger":    "#ef4444",
    "success":   "#10b981",
    "bg":        "#0f172a",
    "card":      "#1e293b",
    "text":      "#e2e8f0",
    "muted":     "#64748b",
}


def _base_layout(title=""):
    return dict(
        title=dict(text=title, font=dict(color=PALETTE["text"], size=16)),
        paper_bgcolor=PALETTE["card"],
        plot_bgcolor=PALETTE["card"],
        font=dict(color=PALETTE["text"]),
        margin=dict(l=40, r=20, t=50, b=40),
        xaxis=dict(gridcolor="#334155", zerolinecolor="#334155"),
        yaxis=dict(gridcolor="#334155", zerolinecolor="#334155"),
    )


def plot_training_history(history):
    epochs = list(range(1, len(history.history["loss"]) + 1))
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Loss (MSE)", "Mean Absolute Error"])

    # Loss
    fig.add_trace(go.Scatter(x=epochs, y=history.history["loss"],
                             name="Train Loss", line=dict(color=PALETTE["primary"], width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=history.history["val_loss"],
                             name="Val Loss",   line=dict(color=PALETTE["secondary"], width=2, dash="dash")), row=1, col=1)
    # MAE
    fig.add_trace(go.Scatter(x=epochs, y=history.history["mae"],
                             name="Train MAE",  line=dict(color=PALETTE["accent"], width=2)), row=1, col=2)
    fig.add_trace(go.Scatter(x=epochs, y=history.history["val_mae"],
                             name="Val MAE",    line=dict(color=PALETTE["danger"], width=2, dash="dash")), row=1, col=2)

    layout = _base_layout("Training History")
    layout.update(height=350)
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="#334155", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#334155", zerolinecolor="#334155")
    return fig


def plot_predictions(y_test, y_pred):
    fig = go.Figure()
    # Ideal line
    mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], name="Ideal",
                             line=dict(color=PALETTE["success"], dash="dash", width=2)))
    # Scatter
    fig.add_trace(go.Scatter(x=y_test, y=y_pred, mode="markers",
                             name="Predictions",
                             marker=dict(color=PALETTE["primary"], opacity=0.55, size=5)))
    layout = _base_layout("Actual vs Predicted House Price")
    layout["xaxis"]["title"] = "Actual Price ($100k)"
    layout["yaxis"]["title"] = "Predicted Price ($100k)"
    layout.update(height=400)
    fig.update_layout(**layout)
    return fig


def plot_residuals(y_test, y_pred):
    residuals = y_test - y_pred
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Residuals vs Predicted", "Residual Distribution"])

    fig.add_trace(go.Scatter(x=y_pred, y=residuals, mode="markers",
                             marker=dict(color=PALETTE["secondary"], opacity=0.5, size=5),
                             name="Residuals"), row=1, col=1)
    fig.add_hline(y=0, line=dict(color=PALETTE["danger"], dash="dash"), row=1, col=1)

    fig.add_trace(go.Histogram(x=residuals, nbinsx=50,
                               marker_color=PALETTE["accent"],
                               name="Distribution"), row=1, col=2)

    layout = _base_layout("Residual Analysis")
    layout.update(height=350)
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="#334155", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#334155", zerolinecolor="#334155")
    return fig


def plot_feature_importance(model, scaler, feature_names):
    """Approximate importance via input-layer weight norms."""
    first_weights = None
    for layer in model.layers:
        if hasattr(layer, "kernel") and layer.kernel is not None:
            first_weights = layer.kernel.numpy()
            break
    if first_weights is None:
        return None

    importance = np.abs(first_weights).sum(axis=1)
    importance = importance / importance.sum()

    df = pd.DataFrame({"Feature": feature_names, "Importance": importance})
    df = df.sort_values("Importance", ascending=True)

    fig = go.Figure(go.Bar(
        x=df["Importance"], y=df["Feature"],
        orientation="h",
        marker=dict(color=PALETTE["primary"],
                    colorscale=[[0, PALETTE["secondary"]], [1, PALETTE["primary"]]])
    ))
    layout = _base_layout("Feature Importance (Weight Norm)")
    layout["xaxis"]["title"] = "Relative Importance"
    layout.update(height=350)
    fig.update_layout(**layout)
    return fig


def plot_correlation_heatmap(df):
    corr = df.corr().round(2)
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=corr.values,
        texttemplate="%{text}",
        showscale=True,
    ))
    layout = _base_layout("Feature Correlation Heatmap")
    layout.update(height=480)
    fig.update_layout(**layout)
    return fig
