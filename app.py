import os
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd

from utils import (
    list_model_dirs,
    load_model_bundle,
    infer_on_test,
    summarize_backtest,
)


st.set_page_config(page_title="VaR Models - Streamlit", layout="wide")

st.title("VaR Forecasting Interface")
st.caption("Select a saved model, run inference on ADITest.csv, and visualize actual vs predicted + VaR backtest.")

# -----------------------------
# Helpers
# -----------------------------

def _ensure_local_file(uploaded, fallback_path: str) -> str:
    """Return a filesystem path for a Streamlit uploader or a local path."""
    if uploaded is None:
        return fallback_path

    suffix = Path(uploaded.name).suffix or ".csv"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.getbuffer())
    tmp.close()
    return tmp.name


@st.cache_resource(show_spinner=False)
def _cached_bundle(model_dir: str, _cache_buster: int = 0):
    """Load model bundle with cache busting support."""
    return load_model_bundle(model_dir)


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Configuration")
artifacts_dir = st.sidebar.text_input("Artifacts folder", value="artifacts")

model_dirs = list_model_dirs(artifacts_dir)
if not model_dirs:
    st.sidebar.warning(
        "No model folders found. Expected: ./artifacts/<model_name>/..."
    )

model_labels = [os.path.basename(p.rstrip("/")) for p in model_dirs]
selected_label = st.sidebar.selectbox("Model", options=model_labels) if model_labels else None

st.sidebar.divider()
st.sidebar.subheader("Data")
train_path_default = "ADI.csv"
test_path_default = "ADITest.csv"

train_upload = st.sidebar.file_uploader("Upload train CSV (optional)", type=["csv"])
test_upload = st.sidebar.file_uploader("Upload test CSV (optional)", type=["csv"])

train_path = st.sidebar.text_input("Train CSV path", value=train_path_default)
test_path = st.sidebar.text_input("Test CSV path", value=test_path_default)

st.sidebar.divider()
show_tail = st.sidebar.slider("Rows to show", min_value=20, max_value=500, value=120, step=20)

col1, col2 = st.sidebar.columns(2)
run_btn = col1.button("Run inference", type="primary", use_container_width=True)
clear_cache_btn = col2.button("Clear Cache", use_container_width=True)

if clear_cache_btn:
    st.cache_resource.clear()
    st.success("Cache cleared! Refresh to reload models.")
    st.stop()


# -----------------------------
# Main
# -----------------------------

if run_btn:
    if selected_label is None:
        st.error("No models found in artifacts folder.")
        st.stop()

    # Resolve model dir
    selected_dir = model_dirs[model_labels.index(selected_label)]

    # Resolve CSV paths (uploaded has priority)
    train_csv = _ensure_local_file(train_upload, train_path)
    test_csv = _ensure_local_file(test_upload, test_path)

    if not os.path.isfile(train_csv):
        st.error(f"Train CSV not found: {train_csv}")
        st.stop()
    if not os.path.isfile(test_csv):
        st.error(f"Test CSV not found: {test_csv}")
        st.stop()

    with st.spinner("Loading model + running inference..."):
        bundle = _cached_bundle(selected_dir)
        df = infer_on_test(bundle=bundle, train_csv=train_csv, test_csv=test_csv)
        metrics = summarize_backtest(df)

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Obs (test)", metrics["n_obs"])
    c2.metric("MAE (returns)", f"{metrics['MAE_return']:.6f}")
    c3.metric("MAE (price)", f"{metrics['MAE_price']:.4f}")
    c4.metric("Violations 95% / 99%", f"{metrics['violations_95']} / {metrics['violations_99']}")

    c5, c6 = st.columns(2)
    c5.metric("Kupiec p-value (95%)", f"{metrics['kupiec_p_value_95']:.4f}")
    c6.metric("Kupiec p-value (99%)", f"{metrics['kupiec_p_value_99']:.4f}")

    st.divider()

    # Plots
    st.subheader("Actual vs predicted")
    plot_df = df.copy()
    plot_df = plot_df.set_index("date")

    left, right = st.columns(2)

    with left:
        st.write("**Returns**")
        st.line_chart(plot_df[["actual_return", "pred_return"]])

    with right:
        st.write("**Prices**")
        st.line_chart(plot_df[["actual_price", "pred_price"]])

    st.subheader("VaR backtest (returns vs VaR thresholds)")
    st.line_chart(plot_df[["actual_return", "VaR_95", "VaR_99"]])

    st.divider()

    st.subheader("Table (test)")
    st.dataframe(df.tail(show_tail), use_container_width=True)

    # Download output
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download predictions as CSV",
        data=csv_bytes,
        file_name=f"predictions_{selected_label}.csv",
        mime="text/csv",
        use_container_width=True,
    )

else:
    st.info(
        "Choose your artifacts folder and a model in the sidebar, then click **Run inference**.\n\n"
        "**Note:** If you get shape mismatch errors after code updates, click **Clear Cache** to reload models."
    )

    st.markdown(
        """
**Expected folder structure (minimum):**

- `artifacts/`
  - `ann_mlp/` (or any name)
    - `bundle.pkl` *(recommended)* **or** `model.pt` / `model.pkl`

If your exported Torch model is a raw `state_dict`, re-export as **TorchScript** in your notebooks (recommended),
or bundle the model class in the saved object.
        """
    )
