import streamlit as st
import numpy as np
import pandas as pd
import time

# ── Keras import: compatible with TF 2.x and standalone keras 3.x ────────────
try:
    import keras
    from keras import callbacks as keras_callbacks
except ImportError:
    from tensorflow import keras
    from tensorflow.keras import callbacks as keras_callbacks

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="ANN House Price Predictor",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---------- Global ---------- */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0f172a;
    color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background-color: #1e293b;
    border-right: 1px solid #334155;
}
/* ---------- Metric cards ---------- */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px;
}
/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] {
    background: #1e293b;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #94a3b8;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: #6366f1 !important;
    color: white !important;
}
/* ---------- Buttons ---------- */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 28px;
    font-weight: 600;
    font-size: 15px;
    transition: all .2s;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(99,102,241,.4);
}
/* ---------- Sliders & inputs ---------- */
[data-testid="stSlider"] > div > div > div > div {
    background: #6366f1;
}
/* ---------- Prediction box ---------- */
.pred-box {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 2px solid #6366f1;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    margin: 16px 0;
}
.pred-price {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6366f1, #22d3ee);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.pred-label {
    font-size: 1rem;
    color: #94a3b8;
    margin-top: 4px;
}
/* ---------- Section header ---------- */
.section-header {
    font-size: 1.5rem;
    font-weight: 700;
    margin-bottom: 16px;
    padding-bottom: 8px;
    border-bottom: 2px solid #6366f1;
}
/* ---------- Info banner ---------- */
.info-banner {
    background: #1e293b;
    border-left: 4px solid #6366f1;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin-bottom: 16px;
    font-size: 0.9rem;
    color: #94a3b8;
}
</style>
""", unsafe_allow_html=True)

# ── Imports (after page config) ───────────────────────────────────────────────
from utils.model_utils import (
    load_data, preprocess_data, build_model, train_model,
    evaluate_model, save_artifacts, load_artifacts, artifacts_exist,
    FEATURE_NAMES, FEATURE_DESCRIPTIONS, FEATURE_RANGES
)
from utils.plot_utils import (
    plot_training_history, plot_predictions, plot_residuals,
    plot_feature_importance, plot_correlation_heatmap
)

# ── Session-state defaults ────────────────────────────────────────────────────
DEFAULTS = {
    "model": None,
    "scaler": None,
    "history": None,
    "metrics": None,
    "y_test": None,
    "y_pred": None,
    "trained": False,
}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ANN Configuration")
    st.markdown("---")

    st.markdown("### Architecture")
    hidden_layers  = st.slider("Hidden Layers",        1, 6,  3)
    neurons        = st.select_slider("Neurons / Layer", [32, 64, 128, 256, 512], value=128)
    activation     = st.selectbox("Activation Function", ["relu", "tanh", "elu", "selu"])
    dropout_rate   = st.slider("Dropout Rate",         0.0, 0.5, 0.2, 0.05)

    st.markdown("### Training")
    learning_rate = st.select_slider(
    "Learning Rate",
    options=["1e-4", "5e-4", "1e-3", "5e-3", "1e-2"],
    value="1e-3"
)

    learning_rate = float(learning_rate)
    epochs         = st.slider("Max Epochs",            20, 300, 150, 10)
    batch_size     = st.select_slider("Batch Size",     [16, 32, 64, 128, 256], value=32)
    test_size = st.slider(
    "Test Split",
    min_value=0.1,
    max_value=0.4,
    value=0.2,
    step=0.05
    )
    
    val_split = st.slider(
    "Validation Split",
    min_value=0.1,
    max_value=0.3,
    value=0.15,
    step=0.05
    )

    st.caption(f"Validation Split: {val_split:.0%}")

    st.markdown("---")
    train_btn = st.button("Train Model")

    if (
    st.session_state.trained
    and st.session_state.metrics is not None
    ):
        st.success("✅ Model trained!")

        st.metric("R² Score",
              f"{st.session_state.metrics['R2']:.4f}")

        st.metric("RMSE",
              f"{st.session_state.metrics['RMSE']:.4f}")

        st.metric("MAE",
              f"{st.session_state.metrics['MAE']:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("# ANN House Price Predictor")
st.markdown(
    '<div class="info-banner">California Housing dataset · Artificial Neural Network · Regression</div>',
    unsafe_allow_html=True
)

tabs = st.tabs(["Dataset ",  " Train & Evaluate",  " Predict ",  "  Insights"])


# ── TAB 1 : Dataset ───────────────────────────────────────────────────────────
with tabs[0]:
    st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)

    df = load_data()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Samples",  f"{len(df):,}")
    col2.metric("Features", len(FEATURE_NAMES))
    col3.metric("Target",   "House Price")
    col4.metric("Avg Price", f"${df['Price'].mean()*100:.0f}k")

    st.markdown("#### Sample Data")
    st.dataframe(df.head(10).style.format("{:.3f}"), use_container_width=True)

    st.markdown("#### Statistical Summary")
    st.dataframe(df.describe().T.style.format("{:.3f}"), use_container_width=True)

    st.markdown("#### Feature Descriptions")
    for feat, desc in FEATURE_DESCRIPTIONS.items():
        st.markdown(f"- **{feat}**: {desc}")

    st.markdown("#### Correlation Heatmap")
    st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)

    st.markdown("#### Price Distribution")
    import plotly.express as px
    fig_dist = px.histogram(
        df, x="Price", nbins=60,
        color_discrete_sequence=["#6366f1"],
        template="plotly_dark",
        title="Distribution of House Prices (in $100k)"
    )
    fig_dist.update_layout(paper_bgcolor="#1e293b", plot_bgcolor="#1e293b")
    st.plotly_chart(fig_dist, use_container_width=True)


# ── TAB 2 : Train & Evaluate ──────────────────────────────────────────────────
with tabs[1]:
    st.markdown('<div class="section-header">Model Training & Evaluation</div>',
                unsafe_allow_html=True)

    # Architecture diagram
    arch_cols = st.columns(hidden_layers + 2)
    layer_info = (
        [("Input", 8, "#22d3ee")] +
        [(f"Hidden {i+1}", neurons, "#6366f1") for i in range(hidden_layers)] +
        [("Output", 1, "#10b981")]
    )
    for col, (name, n, color) in zip(arch_cols, layer_info):
        col.markdown(
            f'<div style="background:#1e293b;border:2px solid {color};border-radius:10px;'
            f'padding:12px;text-align:center;">'
            f'<div style="color:{color};font-weight:700;">{name}</div>'
            f'<div style="font-size:1.6rem;font-weight:800;">{n}</div>'
            f'<div style="font-size:.75rem;color:#64748b;">neurons</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("")

    # ── Training ──
    if train_btn:
        with st.spinner("Preparing data…"):
            df_ = load_data()
            X_train, X_test, y_train, y_test, scaler = preprocess_data(
                df_, test_size=test_size
            )

        with st.spinner("Building model…"):
            model = build_model(
                input_dim=len(FEATURE_NAMES),
                hidden_layers=hidden_layers,
                neurons=neurons,
                dropout_rate=dropout_rate,
                learning_rate=learning_rate,
                activation=activation,
            )

        prog_bar   = st.progress(0, text="Training…")
        status_txt = st.empty()
        start      = time.time()

        # Live progress callback — uses keras_callbacks imported at top of file
        class StreamlitCallback(keras_callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                pct = int((epoch + 1) / epochs * 100)
                prog_bar.progress(pct, text=f"Epoch {epoch+1}/{epochs}  "
                                            f"loss={logs.get('loss',0):.4f}  "
                                            f"val_loss={logs.get('val_loss',0):.4f}")

        early_stop = keras_callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                                   restore_best_weights=True)
        reduce_lr  = keras_callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                       patience=7, min_lr=1e-6)

        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=val_split,
            callbacks=[early_stop, reduce_lr, StreamlitCallback()],
            verbose=0
        )

        prog_bar.progress(100, text="Training completed!")
        elapsed = time.time() - start

        metrics = evaluate_model(model, X_test, y_test)
        save_artifacts(model, scaler)

        st.session_state.update({
            "model":   model,
            "scaler":  scaler,
            "history": history,
            "metrics": metrics,
            "y_test":  y_test,
            "y_pred":  metrics["y_pred"],
            "trained": True,
        })

        status_txt.success(f"Training finished in {elapsed:.1f}s  |  "
                           f"Best epoch: {len(history.history['loss'])}")

    # ── Results ──
    if (
    st.session_state.metrics is not None
    and st.session_state.history is not None
    and st.session_state.y_test is not None
    and st.session_state.y_pred is not None
):
        m = st.session_state.metrics

        st.markdown("#### Performance Metrics")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("R² Score", f"{m['R2']:.4f}",
                   delta=f"{(m['R2']-0.5)*100:.1f}% above baseline")
        mc2.metric("RMSE",     f"{m['RMSE']:.4f}")
        mc3.metric("MAE",      f"{m['MAE']:.4f}")
        mc4.metric("MSE",      f"{m['MSE']:.4f}")

        st.markdown("#### Training History")
        st.plotly_chart(plot_training_history(st.session_state.history),
                        use_container_width=True)

        st.markdown("#### Actual vs Predicted")
        st.plotly_chart(
            plot_predictions(st.session_state.y_test, st.session_state.y_pred),
            use_container_width=True
        )

        st.markdown("#### Residual Analysis")
        st.plotly_chart(
            plot_residuals(st.session_state.y_test, st.session_state.y_pred),
            use_container_width=True
        )

        st.markdown("#### Model Summary")
        import io
        buf = io.StringIO()
        st.session_state.model.summary(print_fn=lambda x: buf.write(x + "\n"))
        st.code(buf.getvalue(), language="text")

    elif not train_btn:
        st.info("Configure your model in the sidebar and click **Train Model** to begin.")


# ── TAB 3 : Predict ───────────────────────────────────────────────────────────
with tabs[2]:
    st.markdown('<div class="section-header">Predict House Price</div>',
                unsafe_allow_html=True)

    # Load model if saved but not in session
    if st.session_state.model is None and artifacts_exist():
        st.session_state.model, st.session_state.scaler = load_artifacts()
        st.info("Loaded previously trained model.")

    if st.session_state.model is None:
        st.warning("No trained model found. Go to **Train & Evaluate** tab first.")
    else:
        st.markdown("Adjust the sliders to describe a property, then click **Predict**.")

        # Two columns of sliders
        left, right = st.columns(2)
        slider_vals = {}
        features_left  = FEATURE_NAMES[:4]
        features_right = FEATURE_NAMES[4:]

        for col, feats in [(left, features_left), (right, features_right)]:
            with col:
                for feat in feats:
                    mn, mx, default = FEATURE_RANGES[feat]
                    slider_vals[feat] = st.slider(
                        f"{feat}  —  *{FEATURE_DESCRIPTIONS[feat]}*",
                        min_value=float(mn),
                        max_value=float(mx),
                        value=float(default),
                        step=(mx - mn) / 200,
                        key=f"slider_{feat}"
                    )

        if st.button("Predict Price"):
            input_arr = np.array([[slider_vals[f] for f in FEATURE_NAMES]])
            scaled    = st.session_state.scaler.transform(input_arr)
            pred      = st.session_state.model.predict(scaled, verbose=0)[0][0]

            st.markdown(
                f'<div class="pred-box">'
                f'<div class="pred-label">Estimated House Price</div>'
                f'<div class="pred-price">${pred * 100_000:,.0f}</div>'
                f'<div class="pred-label">(in California, 2020 census values)</div>'
                f'</div>',
                unsafe_allow_html=True
            )

            # Show input summary
            st.markdown("#### Input Summary")
            inp_df = pd.DataFrame([slider_vals])
            st.dataframe(inp_df.style.format("{:.3f}"), use_container_width=True)

        # Batch prediction from CSV
        st.markdown("---")
        st.markdown("#### Batch Prediction (CSV Upload)")
        up = st.file_uploader("Upload a CSV with columns: " + ", ".join(FEATURE_NAMES),
                               type=["csv"])
        if up:
            batch_df = pd.read_csv(up)
            missing  = [c for c in FEATURE_NAMES if c not in batch_df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                sc_arr = st.session_state.scaler.transform(batch_df[FEATURE_NAMES])
                preds  = st.session_state.model.predict(sc_arr, verbose=0).flatten()
                batch_df["Predicted_Price_$"] = (preds * 100_000).round(0)
                st.dataframe(batch_df.style.format("{:.3f}"), use_container_width=True)

                csv_out = batch_df.to_csv(index=False).encode()
                st.download_button("Download Predictions", csv_out,
                                   "predictions.csv", "text/csv")


# ── TAB 4 : Insights ─────────────────────────────────────────────────────────
with tabs[3]:
    st.markdown('<div class="section-header">Model Insights</div>', unsafe_allow_html=True)

    if (
    not st.session_state.trained
    or st.session_state.y_test is None
    or st.session_state.y_pred is None
    ):
        st.warning("⚠️ Train the model in this session to view insights.")
    else:
        fig_fi = plot_feature_importance(
            st.session_state.model, st.session_state.scaler, FEATURE_NAMES
        )
        if fig_fi:
            st.markdown("#### Feature Importance (Input Layer Weight Norms)")
            st.plotly_chart(fig_fi, use_container_width=True)

        st.markdown("#### Error Distribution Across Price Ranges")
        y_test = st.session_state.y_test
        y_pred = st.session_state.y_pred
        errors = np.abs(y_test - y_pred)
        bins   = np.percentile(y_test, [0, 25, 50, 75, 100])
        labels = ["Q1 (Low)", "Q2", "Q3", "Q4 (High)"]
        quartile = pd.cut(y_test, bins=bins, labels=labels, include_lowest=True)
        err_df   = pd.DataFrame({"quartile": quartile, "abs_error": errors})
        q_mean   = err_df.groupby("quartile", observed=True)["abs_error"].mean().reset_index()

        import plotly.express as px
        fig_q = px.bar(
            q_mean, x="quartile", y="abs_error",
            color="abs_error",
            color_continuous_scale=["#22d3ee", "#6366f1"],
            template="plotly_dark",
            labels={"abs_error": "Mean Absolute Error", "quartile": "Price Quartile"},
            title="Mean Absolute Error by Price Quartile"
        )
        fig_q.update_layout(paper_bgcolor="#1e293b", plot_bgcolor="#1e293b")
        st.plotly_chart(fig_q, use_container_width=True)

        st.markdown("#### Training Configuration Used")
        config = {
            "Hidden Layers":  hidden_layers,
            "Neurons/Layer":  neurons,
            "Activation":     activation,
            "Dropout":        dropout_rate,
            "Learning Rate":  learning_rate,
            "Batch Size":     batch_size,
            "Max Epochs":     epochs,
            "Test Split":     f"{test_size:.0%}",
        }
        cfg_df = pd.DataFrame(list(config.items()), columns=["Parameter", "Value"])
        st.dataframe(cfg_df, use_container_width=True, hide_index=True)
