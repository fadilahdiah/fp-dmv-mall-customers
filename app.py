import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# CUSTOM STYLE
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background-color: #F5F7FB;
        color: #19243A;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    [data-testid="stSidebar"] {
        background-color: #101C35;
        border-right: 1px solid #253653;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    [data-testid="stSidebar"] .stRadio label {
        padding: 8px 10px;
        border-radius: 8px;
    }

    [data-testid="stSidebar"] hr {
        border-color: #34435D;
    }

    h1 {
        color: #15233D !important;
        font-size: 34px !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    h2, h3 {
        color: #192A46 !important;
        font-weight: 700 !important;
    }

    p {
        color: #65728A;
    }

    .metric-card {
        background: #FFFFFF;
        padding: 23px 24px;
        border-radius: 15px;
        border: 1px solid #E8EDF5;
        box-shadow: 0 4px 15px rgba(25, 42, 70, 0.04);
        min-height: 120px;
    }

    .metric-label {
        color: #8190A8;
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 12px;
    }
