import os
import tempfile
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

# Import your existing utilities
from utils import (
    list_model_dirs,
    load_model_bundle,
    infer_on_test,
    summarize_backtest,
)

# Set page configuration with Abu Dhabi inspired theme
st.set_page_config(
    page_title="ADIA Risk Analytics - VaR Forecasting Platform",
    layout="wide",
    page_icon="📈",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Custom CSS for Abu Dhabi Theme
# -----------------------------
st.markdown("""
<style>
    /* Abu Dhabi inspired color palette */
    :root {
        --primary-gold: #D4AF37;
        --dark-blue: #0A2540;
        --light-gold: #F0E68C;
        --sand: #F5E8D0;
        --white: #FFFFFF;
        --success: #28A745;
        --warning: #FFC107;
        --danger: #DC3545;
    }
    
    .main {
        background-color: #f8f9fa;
    }
    
    /* Header styling */
    .header-container {
        background: linear-gradient(135deg, var(--dark-blue) 0%, #1a3a5f 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        border-left: 5px solid var(--primary-gold);
        color: white;
    }
    
    .header-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: var(--white);
        margin-bottom: 0.5rem;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .header-subtitle {
        font-size: 1.2rem;
        color: var(--light-gold);
        opacity: 0.9;
    }
    
    /* Card styling */
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-top: 4px solid var(--primary-gold);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    
    .metric-title {
        font-size: 0.9rem;
        color: var(--dark-blue);
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: var(--dark-blue);
        margin-bottom: 0.25rem;
    }
    
    .metric-change {
        font-size: 0.85rem;
        font-weight: 500;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
        background-color: var(--dark-blue);
        padding: 5px;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255, 255, 255, 0.1);
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: white;
        font-weight: 600;
        border: none !important;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: var(--primary-gold) !important;
        color: var(--dark-blue) !important;
    }
    
    /* Button styling */
    .stButton button {
        background: linear-gradient(135deg, var(--primary-gold) 0%, #b8941f 100%);
        color: var(--dark-blue);
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(212, 175, 55, 0.3);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: var(--dark-blue);
    }
    
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--dark-blue) 0%, #1a3a5f 100%);
        color: white;
    }
    
    section[data-testid="stSidebar"] .stSelectbox,
    section[data-testid="stSidebar"] .stTextInput,
    section[data-testid="stSidebar"] .stFileUploader {
        background-color: rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        padding: 5px;
    }
    
    /* Chart container */
    .chart-container {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1.5rem;
    }
    
    /* Status indicators */
    .status-indicator {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 8px;
    }
    
    .status-green {
        background-color: var(--success);
        box-shadow: 0 0 8px var(--success);
    }
    
    .status-yellow {
        background-color: var(--warning);
        box-shadow: 0 0 8px var(--warning);
    }
    
    .status-red {
        background-color: var(--danger);
        box-shadow: 0 0 8px var(--danger);
    }
    
    /* Data table styling */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    /* Loading animation */
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
    
    .pulse {
        animation: pulse 2s infinite;
    }
    
    /* Footer styling */
    .footer {
        text-align: center;
        padding: 2rem;
        color: var(--dark-blue);
        font-size: 0.9rem;
        opacity: 0.8;
        border-top: 1px solid #eaeaea;
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)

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

def get_model_status(metrics):
    """Determine overall model status based on metrics"""
    if metrics['violations_95'] <= 5 and metrics['kupiec_p_value_95'] > 0.05:
        return "green", "Stable"
    elif metrics['violations_95'] <= 10:
        return "yellow", "Warning"
    else:
        return "red", "Critical"

def create_gauge_chart(value, min_val, max_val, title):
    """Create a simple gauge visualization"""
    percentage = (value - min_val) / (max_val - min_val)
    colors = ['#FF4B4B', '#FFA500', '#2E7D32']
    
    if percentage < 0.5:
        color = colors[0]
    elif percentage < 0.8:
        color = colors[1]
    else:
        color = colors[2]
    
    return f"""
    <div style="text-align: center; padding: 1rem;">
        <div style="font-size: 0.9rem; color: #666; margin-bottom: 0.5rem;">{title}</div>
        <div style="width: 100%; height: 20px; background: #f0f0f0; border-radius: 10px; overflow: hidden; margin-bottom: 0.5rem;">
            <div style="width: {percentage*100}%; height: 100%; background: {color}; border-radius: 10px; transition: width 0.5s ease;"></div>
        </div>
        <div style="font-size: 1.5rem; font-weight: bold; color: #333;">{value:.4f}</div>
    </div>
    """

# -----------------------------
# Header Section
# -----------------------------
st.markdown("""
<div class="header-container">
    <div class="header-title">📈 ADIA Risk Analytics Platform</div>
    <div class="header-subtitle">Value at Risk (VaR) Forecasting System • Abu Dhabi Investment Authority</div>
    <div style="display: flex; gap: 1rem; margin-top: 1rem; font-size: 0.9rem;">
        <span><span class="status-indicator status-green"></span> System Active</span>
        <span>|</span>
        <span>Last Updated: {}</span>
        <span>|</span>
        <span>Version: 2.1.4</span>
    </div>
</div>
""".format(datetime.now().strftime("%Y-%m-%d %H:%M")), unsafe_allow_html=True)

# -----------------------------
# Sidebar Configuration
# -----------------------------
with st.sidebar:
    st.markdown("### ⚙️ Configuration Panel")
    
    # Model Selection
    st.markdown("#### 📊 Model Selection")
    artifacts_dir = st.text_input("**Artifacts Directory**", value="artifacts", help="Path to model artifacts folder")
    
    model_dirs = list_model_dirs(artifacts_dir)
    if not model_dirs:
        st.warning("⚠️ No model folders found")
        model_labels = []
        selected_label = None
    else:
        model_labels = [os.path.basename(p.rstrip("/")) for p in model_dirs]
        selected_label = st.selectbox("**Select Model**", options=model_labels, 
                                    format_func=lambda x: f"📁 {x}")
    
    st.divider()
    
    # Data Configuration
    st.markdown("#### 📁 Data Sources")
    
    col1, col2 = st.columns(2)
    with col1:
        train_upload = st.file_uploader("**Training Data**", type=["csv"], 
                                      help="Upload ADI training dataset")
    with col2:
        test_upload = st.file_uploader("**Test Data**", type=["csv"], 
                                     help="Upload ADI test dataset")
    
    train_path = st.text_input("**Training CSV Path**", value="ADI.csv")
    test_path = st.text_input("**Test CSV Path**", value="ADITest.csv")
    
    st.divider()
    
    # Display Settings
    st.markdown("#### 🎯 Display Settings")
    show_tail = st.slider("**Rows to Display**", 20, 500, 120, 20)
    
    st.divider()
    
    # Action Buttons
    col1, col2 = st.columns(2)
    with col1:
        run_btn = st.button("🚀 Run Analysis", type="primary", use_container_width=True)
    with col2:
        clear_cache_btn = st.button("🔄 Clear Cache", use_container_width=True)
    
    if clear_cache_btn:
        st.cache_resource.clear()
        st.success("✅ Cache cleared successfully!")
        st.rerun()
    
    st.divider()
    
    # Quick Stats
    st.markdown("#### 📈 Quick Stats")
    if model_dirs:
        st.info(f"**Available Models:** {len(model_dirs)}")
    else:
        st.warning("No models available")

# -----------------------------
# Main Content
# -----------------------------

if run_btn:
    if selected_label is None:
        st.error("❌ Please select a model from the sidebar")
        st.stop()
    
    # Resolve paths
    selected_dir = model_dirs[model_labels.index(selected_label)]
    train_csv = _ensure_local_file(train_upload, train_path)
    test_csv = _ensure_local_file(test_upload, test_path)
    
    if not os.path.isfile(train_csv):
        st.error(f"❌ Training data not found: {train_csv}")
        st.stop()
    if not os.path.isfile(test_csv):
        st.error(f"❌ Test data not found: {test_csv}")
        st.stop()
    
    # Run analysis
    with st.spinner("🔍 Loading model and performing risk analysis..."):
        # Create loading animation
        loading_placeholder = st.empty()
        loading_placeholder.markdown("""
        <div style="text-align: center; padding: 3rem;">
            <div style="font-size: 1.5rem; color: var(--primary-gold); margin-bottom: 1rem;" class="pulse">
                ⚡ Processing Risk Analysis
            </div>
            <div style="width: 100%; height: 4px; background: #f0f0f0; border-radius: 2px;">
                <div style="width: 100%; height: 100%; background: var(--primary-gold); animation: pulse 2s infinite; border-radius: 2px;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        bundle = _cached_bundle(selected_dir)
        df = infer_on_test(bundle=bundle, train_csv=train_csv, test_csv=test_csv)
        metrics = summarize_backtest(df)
        
        loading_placeholder.empty()
    
    # Status and quick overview
    status_color, status_text = get_model_status(metrics)
    st.markdown(f"""
    <div style="background: white; border-radius: 10px; padding: 1.5rem; margin-bottom: 2rem; border-left: 5px solid var(--{status_color}); box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <h3 style="margin: 0; color: var(--dark-blue);">Analysis Complete: {selected_label}</h3>
                <p style="margin: 0.5rem 0 0 0; color: #666;">Model performance evaluation for Abu Dhabi Index</p>
            </div>
            <div style="background: rgba(212, 175, 55, 0.1); padding: 0.5rem 1rem; border-radius: 20px;">
                <span class="status-indicator status-{status_color}"></span>
                <span style="font-weight: 600; color: var(--dark-blue);">{status_text}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Key Metrics Dashboard
    st.markdown("### 📊 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Observations</div>
            <div class="metric-value">{metrics['n_obs']:,}</div>
            <div class="metric-change" style="color: #666;">Test period data points</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">MAE (Returns)</div>
            <div class="metric-value">{metrics['MAE_return']:.6f}</div>
            <div class="metric-change" style="color: #666;">Mean Absolute Error</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        violations_rate_95 = (metrics['violations_95'] / metrics['n_obs']) * 100
        color = "success" if violations_rate_95 <= 5 else "warning" if violations_rate_95 <= 10 else "danger"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">VaR 95% Violations</div>
            <div class="metric-value">{metrics['violations_95']}</div>
            <div class="metric-change" style="color: var(--{color});">
                ({violations_rate_95:.1f}% of observations)
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        kupiec_color = "success" if metrics['kupiec_p_value_95'] > 0.05 else "danger"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Kupiec Test (95%)</div>
            <div class="metric-value" style="color: var(--{kupiec_color});">
                {metrics['kupiec_p_value_95']:.4f}
            </div>
            <div class="metric-change" style="color: #666;">
                {'✓ Valid' if metrics['kupiec_p_value_95'] > 0.05 else '✗ Rejected'}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Tabs for detailed analysis
    tabs = st.tabs(["📈 Charts", "📋 Detailed Metrics", "📊 Data Preview", "📤 Export"])
    
    with tabs[0]:  # Charts tab
        st.markdown("### 📈 Visualization Dashboard")
        
        plot_df = df.copy()
        plot_df = plot_df.set_index("date")
        
        # Chart 1: Returns Comparison
        st.markdown("#### Returns Forecast vs Actual")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.line_chart(plot_df[["actual_return", "pred_return"]], 
                         color=["#0A2540", "#D4AF37"], height=400)
        with col2:
            st.markdown("""
            <div style="background: white; padding: 1rem; border-radius: 8px; border: 1px solid #e0e0e0;">
                <h4 style="color: var(--dark-blue); margin-bottom: 1rem;">Legend</h4>
                <div style="display: flex; align-items: center; margin-bottom: 0.5rem;">
                    <div style="width: 15px; height: 3px; background: #0A2540; margin-right: 10px;"></div>
                    <span style="color: #333;">Actual Returns</span>
                </div>
                <div style="display: flex; align-items: center;">
                    <div style="width: 15px; height: 3px; background: #D4AF37; margin-right: 10px;"></div>
                    <span style="color: #333;">Predicted Returns</span>
                </div>
                <hr style="margin: 1rem 0; border-color: #e0e0e0;">
                <small style="color: #666;">Shows model's ability to predict daily returns</small>
            </div>
            """, unsafe_allow_html=True)
        
        # Chart 2: VaR Analysis
        st.markdown("#### Value at Risk Analysis")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.line_chart(plot_df[["actual_return", "VaR_95", "VaR_99"]], 
                         color=["#0A2540", "#FF6B6B", "#4ECDC4"], height=400)
        with col2:
            violations_95_count = (plot_df['actual_return'] < plot_df['VaR_95']).sum()
            violations_99_count = (plot_df['actual_return'] < plot_df['VaR_99']).sum()
            st.markdown(f"""
            <div style="background: white; padding: 1rem; border-radius: 8px; border: 1px solid #e0e0e0;">
                <h4 style="color: var(--dark-blue); margin-bottom: 1rem;">VaR Statistics</h4>
                <div style="margin: 0.5rem 0; color: #333;">
                    <strong>95% VaR Violations:</strong> {violations_95_count}
                </div>
                <div style="margin: 0.5rem 0; color: #333;">
                    <strong>99% VaR Violations:</strong> {violations_99_count}
                </div>
                <div style="margin: 0.5rem 0; color: #333;">
                    <strong>Expected 95%:</strong> {int(metrics['n_obs'] * 0.05)}
                </div>
                <hr style="margin: 1rem 0; border-color: #e0e0e0;">
                <small style="color: #666;">
                    <span style="color: #FF6B6B;">●</span> 95% VaR | 
                    <span style="color: #4ECDC4;">●</span> 99% VaR
                </small>
            </div>
            """, unsafe_allow_html=True)
    
    with tabs[1]:  # Detailed Metrics tab
        st.markdown("### 📋 Detailed Performance Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Model Accuracy")
            st.markdown(f"""
            <div style="background: white; border-radius: 10px; padding: 1.5rem; margin-bottom: 1rem; border: 1px solid #e0e0e0;">
                <h4 style="color: var(--dark-blue); margin-bottom: 1rem;">Forecast Performance</h4>
                <table style="width: 100%; border-collapse: collapse;">
                    <tr>
                        <td style="padding: 8px 0; border-bottom: 1px solid #e0e0e0; color: #333;">MAE (Returns)</td>
                        <td style="padding: 8px 0; border-bottom: 1px solid #e0e0e0; text-align: right; font-weight: 600; color: #333;">{metrics['MAE_return']:.6f}</td>
                    </tr>
                    <tr>
                        <td style="padding: 8px 0; border-bottom: 1px solid #e0e0e0; color: #333;">MAE (Price)</td>
                        <td style="padding: 8px 0; border-bottom: 1px solid #e0e0e0; text-align: right; font-weight: 600; color: #333;">{metrics['MAE_price']:.4f}</td>
                    </tr>
                    <tr>
                        <td style="padding: 8px 0; border-bottom: 1px solid #e0e0e0; color: #333;">RMSE (Returns)</td>
                        <td style="padding: 8px 0; border-bottom: 1px solid #e0e0e0; text-align: right; font-weight: 600; color: #333;">{metrics.get('RMSE_return', 'N/A')}</td>
                    </tr>
                </table>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("#### VaR Validation Tests")
            st.markdown(f"""
            <div style="background: white; border-radius: 10px; padding: 1.5rem; margin-bottom: 1rem; border: 1px solid #e0e0e0;">
                <h4 style="color: var(--dark-blue); margin-bottom: 1rem;">Statistical Tests</h4>
                <table style="width: 100%; border-collapse: collapse;">
                    <tr>
                        <td style="padding: 8px 0; border-bottom: 1px solid #e0e0e0; color: #333;">Kupiec p-value (95%)</td>
                        <td style="padding: 8px 0; border-bottom: 1px solid #e0e0e0; text-align: right;">
                            <span style="background: {'#d4edda' if metrics['kupiec_p_value_95'] > 0.05 else '#f8d7da'}; 
                                  color: {'#155724' if metrics['kupiec_p_value_95'] > 0.05 else '#721c24'}; 
                                  padding: 2px 8px; border-radius: 12px; font-weight: 600;">
                                {metrics['kupiec_p_value_95']:.4f}
                            </span>
                        </td>
                    </tr>
                    <tr>
                        <td style="padding: 8px 0; border-bottom: 1px solid #e0e0e0; color: #333;">Kupiec p-value (99%)</td>
                        <td style="padding: 8px 0; border-bottom: 1px solid #e0e0e0; text-align: right;">
                            <span style="background: {'#d4edda' if metrics.get('kupiec_p_value_99', 0) > 0.05 else '#f8d7da'}; 
                                  color: {'#155724' if metrics.get('kupiec_p_value_99', 0) > 0.05 else '#721c24'}; 
                                  padding: 2px 8px; border-radius: 12px; font-weight: 600;">
                                {metrics.get('kupiec_p_value_99', 'N/A')}
                            </span>
                        </td>
                    </tr>
                    <tr>
                        <td style="padding: 8px 0; color: #333;">Confidence Level</td>
                        <td style="padding: 8px 0; text-align: right; font-weight: 600; color: #333;">95% / 99%</td>
                    </tr>
                </table>
            </div>
            """, unsafe_allow_html=True)
        
        # Additional metrics in expandable sections
        with st.expander("📊 Advanced Statistics", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Maximum Drawdown", "N/A", delta="To be calculated")
                st.metric("Sharpe Ratio", "N/A", delta="To be calculated")
            with col2:
                st.metric("Sortino Ratio", "N/A", delta="To be calculated")
                st.metric("Calmar Ratio", "N/A", delta="To be calculated")
    
    with tabs[2]:  # Data Preview tab
        st.markdown("### 📊 Data Preview")
        
        # Data summary
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Rows", len(df))
        with col2:
            st.metric("Date Range", f"{df['date'].min()} to {df['date'].max()}")
        with col3:
            st.metric("Columns", len(df.columns))
        
        # Interactive data table
        st.markdown("#### Interactive Data Table")
        st.dataframe(
            df.tail(show_tail),
            use_container_width=True,
            height=400,
            column_config={
                "date": st.column_config.DateColumn("Date"),
                "actual_price": st.column_config.NumberColumn("Actual Price", format="$%.2f"),
                "pred_price": st.column_config.NumberColumn("Predicted Price", format="$%.2f"),
                "actual_return": st.column_config.NumberColumn("Actual Return", format="%.4f"),
                "pred_return": st.column_config.NumberColumn("Predicted Return", format="%.4f"),
                "VaR_95": st.column_config.NumberColumn("VaR 95%", format="%.4f"),
                "VaR_99": st.column_config.NumberColumn("VaR 99%", format="%.4f"),
            }
        )
        
        # Data statistics
        with st.expander("📋 Data Statistics", expanded=False):
            st.dataframe(df.describe())
    
    with tabs[3]:  # Export tab
        st.markdown("### 📤 Export Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div style="background: white; border-radius: 10px; padding: 2rem; text-align: center; height: 200px; display: flex; flex-direction: column; justify-content: center; border: 1px solid #e0e0e0;">
                <div style="font-size: 3rem; margin-bottom: 1rem;">📥</div>
                <h4 style="color: var(--dark-blue);">Download Full Dataset</h4>
                <p style="color: #666;">Complete analysis results in CSV format</p>
            </div>
            """, unsafe_allow_html=True)
            
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download CSV",
                data=csv_bytes,
                file_name=f"adia_var_analysis_{selected_label}_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col2:
            st.markdown("""
            <div style="background: white; border-radius: 10px; padding: 2rem; text-align: center; height: 200px; display: flex; flex-direction: column; justify-content: center; border: 1px solid #e0e0e0;">
                <div style="font-size: 3rem; margin-bottom: 1rem;">📊</div>
                <h4 style="color: var(--dark-blue);">Export Report</h4>
                <p style="color: #666;">Generate comprehensive PDF report</p>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("📄 Generate Report", use_container_width=True):
                st.info("📝 Report generation feature coming soon!")
        
        # Export options
        st.markdown("#### Additional Export Options")
        export_cols = st.multiselect(
            "Select columns to export:",
            df.columns.tolist(),
            default=df.columns.tolist()
        )
        
        if export_cols:
            filtered_df = df[export_cols]
            filtered_csv = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Selected Columns",
                data=filtered_csv,
                file_name=f"adia_var_selected_{selected_label}.csv",
                mime="text/csv",
                use_container_width=True
            )
    
    # Footer
    st.markdown("""
    <div class="footer">
        <div>ADIA Risk Analytics Platform • Version 2.1.4</div>
        <div style="margin-top: 0.5rem; font-size: 0.8rem; color: #888;">
            © 2024 Abu Dhabi Investment Authority. All rights reserved. | Confidential & Proprietary
        </div>
    </div>
    """, unsafe_allow_html=True)

else:
    # Welcome/Initial State
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #0A2540 0%, #1a3a5f 100%); color: white; padding: 3rem; border-radius: 15px; margin-bottom: 2rem;">
            <h2 style="color: #D4AF37; margin-bottom: 1rem;">🏛️ Welcome to ADIA Risk Analytics</h2>
            <p style="font-size: 1.1rem; opacity: 0.9; margin-bottom: 2rem;">
                Advanced Value at Risk (VaR) forecasting platform for the Abu Dhabi Investment Authority.
                Monitor market risks, validate models, and make data-driven investment decisions.
            </p>
            <div style="display: flex; gap: 1rem; margin-top: 2rem;">
                <div style="flex: 1; background: rgba(255, 255, 255, 0.1); padding: 1rem; border-radius: 8px;">
                    <div style="font-size: 2rem; margin-bottom: 0.5rem;">📈</div>
                    <div style="font-weight: 600;">Risk Forecasting</div>
                </div>
                <div style="flex: 1; background: rgba(255, 255, 255, 0.1); padding: 1rem; border-radius: 8px;">
                    <div style="font-size: 2rem; margin-bottom: 0.5rem;">⚡</div>
                    <div style="font-weight: 600;">Real-time Analysis</div>
                </div>
                <div style="flex: 1; background: rgba(255, 255, 255, 0.1); padding: 1rem; border-radius: 8px;">
                    <div style="font-size: 2rem; margin-bottom: 0.5rem;">🛡️</div>
                    <div style="font-weight: 600;">Portfolio Protection</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="background: white; border-radius: 15px; padding: 2rem; box-shadow: 0 4px 6px rgba(0,0,0,0.1); border: 1px solid #e0e0e0;">
            <h3 style="color: #0A2540; margin-bottom: 1.5rem;">🚀 Quick Start</h3>
            <ol style="color: #333; padding-left: 1.5rem;">
                <li style="margin-bottom: 1rem;">Select model in sidebar</li>
                <li style="margin-bottom: 1rem;">Configure data sources</li>
                <li style="margin-bottom: 1rem;">Click "Run Analysis"</li>
                <li>Review results & export</li>
            </ol>
            <div style="margin-top: 2rem; padding: 1rem; background: #f8f9fa; border-radius: 8px;">
                <small style="color: #666;">Need help? Contact the Risk Management Team</small>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Features grid
    st.markdown("### 🎯 Platform Features")
    
    features = [
        {"icon": "📊", "title": "Multi-Model VaR", "desc": "Support for ANN, GARCH, LSTM models"},
        {"icon": "⚡", "title": "Real-time Analysis", "desc": "Instant risk calculations"},
        {"icon": "🛡️", "title": "Risk Validation", "desc": "Statistical backtesting suite"},
        {"icon": "📈", "title": "Interactive Charts", "desc": "Dynamic visualization tools"},
        {"icon": "🔒", "title": "Enterprise Security", "desc": "Bank-grade data protection"},
        {"icon": "🌐", "title": "Cloud Ready", "desc": "Scalable infrastructure"},
    ]
    
    cols = st.columns(3)
    for idx, feature in enumerate(features):
        with cols[idx % 3]:
            st.markdown(f"""
            <div style="background: white; border-radius: 10px; padding: 1.5rem; margin-bottom: 1rem; border-top: 3px solid #D4AF37; box-shadow: 0 2px 4px rgba(0,0,0,0.1); border: 1px solid #e0e0e0;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">{feature['icon']}</div>
                <h4 style="color: #0A2540; margin: 0 0 0.5rem 0;">{feature['title']}</h4>
                <p style="color: #666; margin: 0; font-size: 0.9rem;">{feature['desc']}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # System requirements
    with st.expander("🛠️ System Requirements", expanded=False):
        st.markdown("""
        - **Artifacts Structure:**
          ```
          artifacts/
          ├── model_name/
          │   ├── bundle.pkl  (recommended)
          │   └── config.json
          ```
        
        - **Data Format:** CSV with Date, Price columns
        - **Python:** 3.8+
        - **Memory:** 8GB+ RAM recommended
        
        **Support:** For assistance, contact the Quantitative Research Team.
        """)