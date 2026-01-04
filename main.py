import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="PFAS Epigenetic Modeling",
    layout="wide"
)

# ======================================================
# LOAD DATASETS
# ======================================================
@st.cache_data
def load_primary_data():
    return pd.read_csv("pfas_dmr_data.csv")

@st.cache_data
def load_effect_data():
    return pd.read_csv("methylation_immune_effects.csv")

df = load_primary_data()

# ======================================================
# SIDEBAR NAVIGATION
# ======================================================
st.sidebar.title("Model Navigation")
tab = st.sidebar.radio(
    "Choose analysis type:",
    ["Predictive Model", "Causal DAG Model"]
)

# ======================================================
# TAB 1 — PREDICTIVE MODEL
# ======================================================
if tab == "Predictive Model":

    st.title("Predictive Model: PFAS → DNA Methylation")

    st.markdown("""
    **Goal:**  
    Predict the expected DNA methylation difference (`meth.diff`)
    from a given PFAS exposure value.

    ⚠️ This model is **predictive only** and does **not imply causality**.
    """)

    feature_col = "pfas_exposure"
    target_col = "meth.diff"

    if feature_col not in df.columns or target_col not in df.columns:
        st.error("Required columns not found in dataset.")
        st.stop()

    df_model = df[[feature_col, target_col]].dropna()

    if len(df_model) < 2:
        st.error("Not enough data to train predictive model.")
        st.stop()

    X = df_model[[feature_col]]
    y = df_model[target_col]

    model = LinearRegression()
    model.fit(X, y)

    st.subheader("Enter PFAS exposure value")

    pfas_value = st.number_input(
        "PFAS exposure (same units as dataset)",
        min_value=float(df_model[feature_col].min()),
        max_value=float(df_model[feature_col].max()),
        value=float(df_model[feature_col].median())
    )

    if st.button("Predict methylation difference"):
        prediction = model.predict(
            pd.DataFrame({feature_col: [pfas_value]})
        )[0]
        st.success(f"Predicted methylation difference: {prediction:.4f}")

    with st.expander("Model details"):
        st.write("Model type: Linear regression")
        st.write("Slope (PFAS effect):", model.coef_[0])
        st.write("Intercept:", model.intercept_)
        st.write("Training samples:", len(df_model))

# ======================================================
# TAB 2 — CAUSAL DAG MODEL (WITH EFFECT INTEGRATION)
# ======================================================
else:

    st.title("Causal Model: DAG-Based Mechanistic Simulation")

    st.markdown("""
    **Goal:**  
    Use a **Directed Acyclic Graph (DAG)** to represent how PFAS exposure
    may causally influence immune activation *through* DNA methylation.

    ⚠️ This is **not a predictive model** and does **not estimate disease risk**.
    """)

    # -----------------------------
    # DAG STRUCTURE
    # -----------------------------
    st.subheader("Causal Structure (DAG)")

    st.code("""
PFAS exposure
      ↓
DNA methylation change (meth.diff)
      ↓
Immune activation (parameterized)
    """, language="text")

    # -----------------------------
    # LOAD IMMUNE EFFECT DATA
    # -----------------------------
    effects_df = load_effect_data()

    required_cols = {"location", "immune_effect_weight"}
    if not required_cols.issubset(effects_df.columns):
        st.error(
            "Immune effect dataset must contain columns: "
            "'location' and 'immune_effect_weight'"
        )
        st.stop()

    if "location" not in df.columns:
        st.error("Primary dataset must contain 'location' column.")
        st.stop()

    # -----------------------------
    # MERGE DATASETS
    # -----------------------------
    merged = pd.merge(
        df,
        effects_df,
        on="location",
        how="inner"
    )

    if merged.empty:
        st.error("No overlapping DMRs between datasets.")
        st.stop()

    # -----------------------------
    # IMMUNE ACTIVATION SIMULATION
    # -----------------------------
    merged["immune_contribution"] = (
        merged["meth.diff"] * merged["immune_effect_weight"]
    )

    immune_index = merged["immune_contribution"].sum()

    # -----------------------------
    # OUTPUT
    # -----------------------------
    st.subheader("Simulated Immune Activation Index")

    st.metric(
        label="Immune Activation Index (relative scale)",
        value=f"{immune_index:.4f}"
    )

    # -----------------------------
    # INTERPRETATION
    # -----------------------------
    with st.expander("How to interpret this"):
        st.markdown("""
        - Each DMR contributes according to its immune relevance  
        - Positive values suggest immune activation bias  
        - Negative values suggest immune suppression bias  
        - Scale is **relative**, not clinical  
        - Represents a **causal downstream simulation**
        """)

    # -----------------------------
    # TRANSPARENCY
    # -----------------------------
    with st.expander("Model transparency"):
        st.write("DMRs used in simulation:", len(merged))
        st.write(
            "Mean immune effect weight:",
            round(merged["immune_effect_weight"].mean(), 4)
        )
        st.write(
            "Mean methylation difference:",
            round(merged["meth.diff"].mean(), 4)
        )

        st.write("Top contributing DMRs:")
        st.dataframe(
            merged[["location", "meth.diff", "immune_effect_weight", "immune_contribution"]]
            .sort_values("immune_contribution", key=np.abs, ascending=False)
            .head(10)
        )

# ======================================================
# FOOTER
# ======================================================
st.markdown("---")
st.caption(
    "This application explicitly separates predictive modeling "
    "from causal reasoning to ensure biological and statistical validity."
)
