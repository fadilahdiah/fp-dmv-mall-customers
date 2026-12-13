import base64
import mimetypes
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Mall Insights - Customer Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


PRIMARY_NAVY = "#123B36"      # hijau tua (sidebar, judul angka)
SECONDARY_NAVY = "#E8553E"    # coral (aksen utama)
CREAM = "#F4F2EE"
CARD_WHITE = "#FFFFFF"
GOLD = "#E8553E"
LIGHT_GOLD = "#F2B134"
PRIMARY_TEXT = "#1C1F23"
SECONDARY_TEXT = "#5E636B"
BORDER = "#E2DED6"
SUCCESS_GREEN = "#1F7A6D"
CLUSTER_COLORS = [
    "#E8553E",
    "#1F7A6D",
    "#F2B134",
    "#3D5A98",
    "#9B4F96",
    "#7A8B3C",
    "#D98A6C",
    "#5BA3B5",
    "#8C8C8C",
    "#B5446E",
]


def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: "IBM Plex Sans", "Segoe UI", Arial, sans-serif;
        }

        .stApp,
        div[data-testid="stAppViewContainer"] {
            background: #F4F2EE;
            color: #1C1F23;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stToolbar"] {
            visibility: hidden;
        }

        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 3rem;
            max-width: 1400px;
        }

        /* ---------- sidebar ---------- */
        [data-testid="stSidebar"] {
            background: #123B36;
            border-right: none;
        }

        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.25rem;
        }

        [data-testid="stSidebar"] * {
            color: #F4F2EE;
        }

        [data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.12);
            margin: 1.1rem 0;
        }

        [data-testid="stSidebar"] h3 {
            color: #9FC4BC !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            margin: 0 0 0.6rem 0;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            border-left: 3px solid transparent;
            border-radius: 0 6px 6px 0;
            padding: 9px 12px;
            margin: 2px 0;
            width: 100%;
        }

        /* sembunyiin bulatan radio */
        [data-testid="stSidebar"] [role="radiogroup"] label > div > div:not([data-testid="stMarkdownContainer"]) {
            display: none;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: rgba(255, 255, 255, 0.06);
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: rgba(255, 255, 255, 0.10);
            border-left-color: #E8553E;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }

        [data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
            background: #E8553E !important;
            border-color: #E8553E !important;
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #B9D3CD;
        }

        /* ---------- teks umum ---------- */
        h1, h2, h3, h4 {
            color: #1C1F23 !important;
        }

        p, label, [data-testid="stMarkdownContainer"] p {
            color: #5E636B;
        }

        .topbar {
            background: #FFFFFF;
            border: 1px solid #E2DED6;
            border-radius: 10px;
            padding: 12px 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 1.5rem;
        }

        .topbar-brand {
            display: flex;
            align-items: center;
        }

        .topbar-icon {
            width: 36px;
            height: 36px;
            border-radius: 8px;
            background: #123B36;
            display: grid;
            place-items: center;
            margin-right: 12px;
            color: #FFFFFF;
        }

        .topbar-title {
            color: #1C1F23;
            font-size: 15px;
            font-weight: 700;
        }

        .topbar-subtitle {
            color: #5E636B;
            font-size: 12px;
            margin-top: 2px;
        }

        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 4px 4px 10px 4px;
        }

        .brand-mark {
            width: 42px;
            height: 42px;
            border-radius: 8px;
            background: #E8553E;
            display: grid;
            place-items: center;
            color: #FFFFFF;
        }

        .brand-name {
            color: #FFFFFF;
            font-family: "Fraunces", Georgia, serif;
            font-size: 22px;
            font-weight: 700;
        }

        .brand-subtitle {
            color: #9FC4BC;
            font-size: 12px;
            margin-top: 2px;
        }

        .sidebar-footer {
            padding: 14px;
            border-top: 1px solid rgba(255, 255, 255, 0.12);
        }

        .sidebar-footer-title {
            color: #FFFFFF;
            font-size: 12px;
            font-weight: 600;
        }

        .sidebar-footer-text {
            color: #B9D3CD;
            font-size: 11px;
            line-height: 1.7;
            margin-top: 6px;
        }

        /* ---------- header halaman ---------- */
        .page-header {
            margin: 0.15rem 0 1.5rem 0;
        }

        .page-eyebrow {
            color: #E8553E;
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 4px;
        }

        .page-title {
            color: #1C1F23;
            font-family: "Fraunces", Georgia, serif;
            font-size: 40px;
            font-weight: 700;
            line-height: 1.1;
        }

        .page-subtitle {
            color: #5E636B;
            font-size: 15px;
            margin-top: 8px;
            max-width: 720px;
            line-height: 1.6;
        }

        .section-header {
            margin: 0.25rem 0 1rem 0;
        }

        .section-title {
            color: #1C1F23;
            font-size: 18px;
            font-weight: 700;
            margin-bottom: 3px;
        }

        .section-description {
            color: #5E636B;
            font-size: 13px;
            line-height: 1.55;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E2DED6 !important;
            border-radius: 10px !important;
            padding: 18px;
            margin-bottom: 1rem;
        }

        /* ---------- kartu angka ---------- */
        .metric-card {
            background: #FFFFFF;
            border: 1px solid #E2DED6;
            border-radius: 10px;
            padding: 18px 20px;
            min-height: 120px;
        }

        .metric-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
        }

        .metric-label {
            color: #5E636B;
            font-size: 13px;
            font-weight: 500;
        }

        .metric-icon {
            display: none;
        }

        .metric-value {
            color: #123B36;
            font-family: "Fraunces", Georgia, serif;
            font-size: 34px;
            font-weight: 700;
            line-height: 1.1;
        }

        .metric-note {
            color: #8A8F96;
            font-size: 12px;
            margin-top: 4px;
        }

        /* ---------- tim ---------- */
        .profile-card {
            padding: 8px 4px;
            height: 100%;
            display: flex;
            align-items: center;
            gap: 16px;
        }

        .profile-photo-frame {
            width: 104px;
            height: 104px;
            border-radius: 50%;
            overflow: hidden;
            border: 3px solid #FFFFFF;
            outline: 2px solid #E8553E;
            box-sizing: border-box;
            flex: 0 0 104px;
            position: relative;
        }

        .profile-photo {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            object-fit: cover !important;
            object-position: center center !important;
            display: block;
            transform: scale(1.08);
        }

        .profile-name {
            color: #1C1F23;
            font-size: 15px;
            font-weight: 700;
            line-height: 1.35;
        }

        .profile-role {
            color: #5E636B;
            font-size: 12px;
            margin-top: 4px;
        }

        .profile-details {
            min-width: 0;
        }

        .team-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 12px;
            margin-bottom: 14px;
            border-bottom: 1px solid #E2DED6;
        }

        .team-heading {
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .team-icon {
            color: #E8553E;
            display: grid;
            place-items: center;
        }

        .team-title {
            color: #1C1F23;
            font-size: 18px;
            font-weight: 700;
        }

        .team-pill {
            color: #123B36;
            background: #E4EFEC;
            border-radius: 6px;
            padding: 5px 10px;
            font-size: 12px;
            font-weight: 600;
        }

        /* ---------- prediksi ---------- */
        .prediction-card {
            background: #123B36;
            border-radius: 10px;
            padding: 24px;
            color: #FFFFFF;
        }

        .prediction-label {
            color: #9FC4BC !important;
            font-size: 13px;
            font-weight: 600;
        }

        .prediction-value {
            color: #FFFFFF !important;
            font-family: "Fraunces", Georgia, serif;
            font-size: 40px;
            font-weight: 700;
            margin-top: 6px;
        }

        .prediction-note {
            color: #F6B3A6 !important;
            font-size: 13px;
            margin-top: 6px;
        }

        .ready-card {
            min-height: 260px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
            padding: 28px;
        }

        .ready-icon {
            width: 52px;
            height: 52px;
            border-radius: 50%;
            background: #FBE3DE;
            color: #E8553E;
            display: grid;
            place-items: center;
            font-size: 24px;
            font-weight: 700;
            margin-bottom: 12px;
        }

        .ready-title {
            color: #1C1F23;
            font-size: 17px;
            font-weight: 700;
        }

        .ready-text {
            color: #5E636B;
            font-size: 13px;
            line-height: 1.6;
            margin-top: 6px;
            max-width: 310px;
        }

        .footer {
            color: #8A8F96;
            font-size: 12px;
            text-align: center;
            padding: 18px 10px 6px 10px;
            border-top: 1px solid #E2DED6;
            margin-top: 2rem;
        }

        /* ---------- tombol & input ---------- */
        .stButton > button,
        [data-testid="stDownloadButton"] > button {
            background: #E8553E;
            color: #FFFFFF;
            border: 1px solid #E8553E;
            border-radius: 8px;
            padding: 9px 20px;
            font-weight: 600;
        }

        .stButton > button:hover,
        [data-testid="stDownloadButton"] > button:hover {
            background: #CF4430;
            border-color: #CF4430;
            color: #FFFFFF;
        }

        .stButton > button *,
        [data-testid="stDownloadButton"] > button * {
            color: #FFFFFF !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {
            border-radius: 8px;
            border-color: #E2DED6;
            background: #FFFFFF;
        }

        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input {
            color: #1C1F23 !important;
            -webkit-text-fill-color: #1C1F23 !important;
            background-color: #FFFFFF !important;
            font-weight: 500 !important;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid #E2DED6;
            border-radius: 8px;
            overflow: hidden;
            background: #FFFFFF;
        }

        [data-testid="stCaptionContainer"] {
            color: #5E636B;
        }

        [data-testid="stProgress"] > div > div {
            background: #E8553E;
        }

        [data-testid="stAlert"] {
            border-radius: 8px;
        }

        @media (max-width: 900px) {
            .topbar-subtitle {
                display: none;
            }

            .page-title {
                font-size: 30px;
            }

            [data-testid="column"] {
                width: 100% !important;
                flex: 1 1 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def photo_data_uri(photo):
    photo_path = Path(__file__).resolve().parent / photo
    mime_type, _ = mimetypes.guess_type(photo_path.name)

    if mime_type is None:
        raise ValueError(f"Unsupported photo format: {photo}")

    encoded_photo = base64.b64encode(photo_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded_photo}"


def render_topbar():
    st.markdown(
        """
        <div class="topbar">
            <div class="topbar-brand">
                <div class="topbar-icon">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                        <path d="M4 19V12M10 19V8M16 19V4M22 19H2"
                              stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
                    </svg>
                </div>
                <div>
                    <div class="topbar-title">Customer Analytics</div>
                    <div class="topbar-subtitle">Mall Insights Dashboard</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title, subtitle, eyebrow="Mall Insights"):
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-eyebrow">{eyebrow}</div>
            <div class="page-title">{title}</div>
            <div class="page-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title, description=None):
    description_html = ""
    if description:
        description_html = f'<div class="section-description">{description}</div>'

    st.markdown(
        f"""
        <div class="section-header">
            <div class="section-title">{title}</div>
            {description_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, note="", icon="◆"):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-top">
                <div class="metric-label">{label}</div>
                <div class="metric-icon">{icon}</div>
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_profile_card(member):
    photo_uri = photo_data_uri(member["photo"])
    name = member["name"]
    role = member["role"]

    st.markdown(
        f"""
        <div class="profile-card">
            <div class="profile-photo-frame">
                <img class="profile-photo" src="{photo_uri}" alt="{name}">
            </div>
            <div class="profile-details">
                <div class="profile-name">{name}</div>
                <div class="profile-role">{role}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    st.markdown(
        """
        <div class="footer">
            Mall Insights · Customer Segmentation Dashboard ·
            Department of Statistics &amp; Data Analytics
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_chart(ax):
    ax.set_facecolor(CARD_WHITE)
    ax.figure.set_facecolor(CARD_WHITE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(colors=SECONDARY_TEXT)
    ax.xaxis.label.set_color(PRIMARY_TEXT)
    ax.yaxis.label.set_color(PRIMARY_TEXT)
    ax.grid(axis="both", color=BORDER, alpha=0.55, linewidth=0.7)


def cluster_palette(cluster_count):
    return CLUSTER_COLORS[:cluster_count]


def calculate_evaluation():
    results = []

    for method in ["KMeans", "Agglomerative"]:
        labels = df[method]
        results.append(
            {
                "Method": method,
                "Silhouette Score": silhouette_score(X_scaled, labels),
                "Davies-Bouldin Index": davies_bouldin_score(X_scaled, labels),
                "Calinski-Harabasz Score": calinski_harabasz_score(
                    X_scaled, labels
                ),
            }
        )

    return pd.DataFrame(results)


inject_css()


@st.cache_data(show_spinner=False)
def load_data():
    data_path = Path(__file__).resolve().parent / "Mall_Customers.csv"
    data = pd.read_csv(data_path)

    data = data.rename(
        columns={
            "Annual Income (k$)": "Income",
            "Spending Score (1-100)": "Score",
        }
    )

    required_columns = ["CustomerID", "Gender", "Age", "Income", "Score"]
    missing_columns = [col for col in required_columns if col not in data.columns]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {', '.join(missing_columns)}"
        )

    for col in ["Age", "Income", "Score"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    return data.dropna(subset=["Income", "Score"]).copy()


try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Mall_Customers.csv was not found. "
        "Place it in the same folder as app.py."
    )
    st.stop()
except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(str(error))
    st.stop()

X = df[["Income", "Score"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

max_clusters = min(10, len(df) - 1)
if max_clusters < 2:
    st.error("The dataset needs at least three valid customers.")
    st.stop()


with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-mark">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none"
                     aria-hidden="true">
                    <path d="M3 20V13M9 20V8M15 20V3M21 20H1"
                          stroke="currentColor" stroke-width="2"
                          stroke-linecap="round"/>
                    <path d="M3 13L9 8L15 3" stroke="#123B36"
                          stroke-width="1.7" stroke-linecap="round"/>
                </svg>
            </div>
            <div>
                <div class="brand-name">Mall Insights</div>
                <div class="brand-subtitle">Customer Analytics</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### Navigation")

    menu = st.radio(
        "Select Page",
        [
            "Overview",
            "Dataset",
            "Visualizations",
            "Clustering",
            "Prediction",
        ],
        label_visibility="collapsed",
    )


    st.markdown("---")
    st.markdown("### Model Settings")

    k = st.slider(
        "Number of Clusters",
        min_value=2,
        max_value=max_clusters,
        value=min(5, max_clusters),
        help="Applies to K-Means and Agglomerative clustering.",
    )

    st.markdown("---")
    st.markdown(
        """
        <div class="sidebar-footer">
            <div class="sidebar-footer-title">Mall Analytics</div>
            <div class="sidebar-footer-text">
                Final Project Data Mining dan Visualisasi, Statistika ITS 2026.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["KMeans"] = kmeans.fit_predict(X_scaled)

agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
df["Agglomerative"] = agg.fit_predict(X_scaled)


render_topbar()


if menu == "Overview":
    render_page_header(
        "Mall Customer Segmentation",
        "Analyze customer behavior through income, age, and spending patterns.",
        "Customer Analytics",
    )

    team_members = [
        {
            "name": "Diah Ayu NurFadilah",
            "photo": "diah.jpeg",
            "role": "Data Analyst & Developer",
        },
        {
            "name": "Rafa Shabiqa Adnin Imtiyaz",
            "photo": "rafa.jpeg",
            "role": "Data Scientist & ML Engineer",
        },
        {
            "name": "Muhammad Faiz",
            "photo": "faiz.jpg",
            "role": "Project Lead & Developer",
        },
    ]

    with st.container(border=True):
        st.markdown(
            """
            <div class="team-header">
                <div class="team-heading">
                    <div class="team-icon">
                        <svg width="26" height="26" viewBox="0 0 24 24"
                             fill="none" aria-hidden="true">
                            <circle cx="9" cy="7" r="3"
                                    fill="currentColor"/>
                            <circle cx="17" cy="8" r="2.4"
                                    fill="currentColor"/>
                            <path d="M3 18c0-3.2 2.7-5.5 6-5.5s6 2.3 6 5.5"
                                  fill="currentColor"/>
                            <path d="M14 18c0-2.5 1.8-4.3 4.2-4.3
                                     2.3 0 3.8 1.8 3.8 4.3"
                                  fill="currentColor"/>
                        </svg>
                    </div>
                    <div class="team-title">Project Team</div>
                </div>
                <div class="team-pill">Kelompok</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        team_col1, team_col2, team_col3 = st.columns(3, gap="large")
        for col, member in zip(
            [team_col1, team_col2, team_col3], team_members
        ):
            with col:
                render_profile_card(member)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        metric_card(
            "Total Customers",
            f"{len(df):,}",
            "Customers in dataset",
            "◎",
        )
    with col2:
        metric_card(
            "Average Age",
            f"{df['Age'].mean():.1f}",
            "Years",
            "◷",
        )
    with col3:
        metric_card(
            "Average Income",
            f"${df['Income'].mean():.1f}k",
            "Annual income",
            "↗",
        )
    with col4:
        metric_card(
            "Average Spending",
            f"{df['Score'].mean():.1f}",
            "Spending score",
            "◆",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([2, 1], gap="large")

    with left:
        with st.container(border=True):
            section_header(
                "Customer Segmentation",
                "Customer distribution based on annual income and spending score.",
            )

            fig, ax = plt.subplots(figsize=(9, 5))
            sns.scatterplot(
                data=df,
                x="Income",
                y="Score",
                hue="KMeans",
                palette=cluster_palette(k),
                s=72,
                alpha=0.88,
                ax=ax,
            )
            ax.set_xlabel("Annual Income (k$)")
            ax.set_ylabel("Spending Score (1-100)")
            ax.set_title(
                "K-Means Customer Segments",
                loc="left",
                fontsize=13,
                fontweight="bold",
                color=PRIMARY_TEXT,
                pad=14,
            )
            style_chart(ax)
            ax.legend(title="Cluster", frameon=False)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with right:
        with st.container(border=True):
            section_header(
                "Customer Profile",
                "Gender composition of the customer dataset.",
            )

            gender_counts = (
                df["Gender"]
                .value_counts()
                .reindex(["Female", "Male"], fill_value=0)
            )

            fig, ax = plt.subplots(figsize=(5, 4))
            ax.pie(
                gender_counts.values,
                labels=gender_counts.index,
                autopct="%1.1f%%",
                startangle=90,
                colors=[GOLD, PRIMARY_NAVY],
                wedgeprops={"width": 0.42, "edgecolor": CARD_WHITE},
                textprops={"color": PRIMARY_TEXT, "fontsize": 10},
            )
            ax.text(
                0,
                0,
                f"{len(df):,}\nCustomers",
                ha="center",
                va="center",
                color=PRIMARY_TEXT,
                fontsize=12,
                fontweight="bold",
            )
            ax.set_title(
                "Gender Distribution",
                fontsize=13,
                fontweight="bold",
                color=PRIMARY_TEXT,
                pad=14,
            )
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        section_header(
            "Cluster Summary",
            "Average customer characteristics for each K-Means cluster.",
        )

        summary = (
            df.groupby("KMeans")[["Age", "Income", "Score"]]
            .mean()
            .round(2)
            .reset_index()
            .rename(columns={"KMeans": "Cluster"})
        )

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True,
            height=300,
            column_config={
                "Cluster": st.column_config.NumberColumn(
                    "Cluster", format="%d"
                ),
                "Age": st.column_config.NumberColumn(
                    "Average Age", format="%.2f"
                ),
                "Income": st.column_config.NumberColumn(
                    "Average Income", format="$%.2fk"
                ),
                "Score": st.column_config.NumberColumn(
                    "Average Spending", format="%.2f"
                ),
            },
        )


elif menu == "Dataset":
    render_page_header(
        "Customer Dataset",
        "Explore customer records, search attributes, and review descriptive statistics.",
        "Dataset Explorer",
    )

    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        metric_card(
            "Total Records",
            f"{len(df):,}",
            "Valid customer records",
            "◎",
        )
    with col2:
        metric_card(
            "Total Features",
            "5",
            "Customer attributes",
            "▦",
        )
    with col3:
        metric_card(
            "Missing Values",
            f"{df[['Age', 'Income', 'Score']].isna().sum().sum()}",
            "Numeric attributes",
            "!",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        section_header(
            "Customer Records",
            "Search by customer ID or attribute and filter by gender.",
        )

        search_col, filter_col = st.columns([3, 1], gap="medium")
        with search_col:
            search_term = st.text_input(
                "Search customers",
                placeholder="Search by ID, gender, age, income, or score",
            )
        with filter_col:
            gender_filter = st.selectbox(
                "Gender",
                ["All", *sorted(df["Gender"].dropna().unique())],
            )

        table_df = df[
            ["CustomerID", "Gender", "Age", "Income", "Score"]
        ].copy()

        filtered_df = table_df
        if search_term.strip():
            search = search_term.strip().lower()
            search_mask = (
                table_df.astype(str)
                .apply(
                    lambda row: search in " ".join(row).lower(),
                    axis=1,
                )
            )
            filtered_df = filtered_df[search_mask]

        if gender_filter != "All":
            filtered_df = filtered_df[
                filtered_df["Gender"] == gender_filter
            ]

        page_size = st.selectbox(
            "Rows per page",
            [10, 20, 50],
            index=1,
        )

        page_count = max(1, (len(filtered_df) + page_size - 1) // page_size)
        page_number = st.number_input(
            "Page",
            min_value=1,
            max_value=page_count,
            value=1,
            step=1,
        )

        start = (page_number - 1) * page_size
        end = min(start + page_size, len(filtered_df))
        visible_df = filtered_df.iloc[start:end]

        if visible_df.empty:
            st.info("No customer records match the current filters.")
        else:
            st.dataframe(
                visible_df,
                use_container_width=True,
                hide_index=True,
                height=430,
                column_config={
                    "CustomerID": st.column_config.NumberColumn(
                        "Customer ID", format="%d"
                    ),
                    "Gender": st.column_config.TextColumn("Gender"),
                    "Age": st.column_config.NumberColumn(
                        "Age", format="%d"
                    ),
                    "Income": st.column_config.NumberColumn(
                        "Annual Income", format="$%.0fk"
                    ),
                    "Score": st.column_config.NumberColumn(
                        "Spending Score", format="%d"
                    ),
                },
            )
            st.caption(
                f"Showing {start + 1}-{end} of {len(filtered_df)} records "
                f"· Page {page_number} of {page_count}"
            )

        st.download_button(
            "Download Dataset",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="mall_customer_data.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        section_header(
            "Descriptive Statistics",
            "Summary statistics for age, annual income, and spending score.",
        )

        descriptive = (
            df[["Age", "Income", "Score"]]
            .describe()
            .round(2)
            .T
        )

        st.dataframe(
            descriptive,
            use_container_width=True,
            hide_index=False,
            height=300,
        )


elif menu == "Visualizations":
    render_page_header(
        "Data Visualizations",
        "Explore customer characteristics and relationships across key variables.",
        "Analytics Views",
    )

    with st.container(border=True):
        section_header(
            "Variable Distribution",
            "Select a variable to review its distribution and density.",
        )

        selected_variable = st.selectbox(
            "Select Variable",
            ["Age", "Income", "Score"],
        )

        fig, ax = plt.subplots(figsize=(11, 4))
        sns.histplot(
            data=df,
            x=selected_variable,
            kde=True,
            bins=20,
            color=GOLD,
            edgecolor=CARD_WHITE,
            ax=ax,
        )
        ax.set_title(
            f"{selected_variable} Distribution",
            loc="left",
            fontsize=13,
            fontweight="bold",
            color=PRIMARY_TEXT,
            pad=14,
        )
        ax.set_xlabel(selected_variable)
        ax.set_ylabel("Number of Customers")
        style_chart(ax)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        with st.container(border=True):
            section_header(
                "Income vs Spending Score",
                "Compare spending behavior across gender groups.",
            )

            fig, ax = plt.subplots(figsize=(7, 5))
            sns.scatterplot(
                data=df,
                x="Income",
                y="Score",
                hue="Gender",
                hue_order=["Female", "Male"],
                palette=[GOLD, PRIMARY_NAVY],
                s=65,
                alpha=0.86,
                ax=ax,
            )
            ax.set_xlabel("Annual Income (k$)")
            ax.set_ylabel("Spending Score (1-100)")
            style_chart(ax)
            ax.legend(title="Gender", frameon=False)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with col2:
        with st.container(border=True):
            section_header(
                "Correlation Matrix",
                "Review relationships between age, income, and spending.",
            )

            correlation_cmap = LinearSegmentedColormap.from_list(
                "mall_insights",
                [PRIMARY_NAVY, CREAM, GOLD],
            )

            fig, ax = plt.subplots(figsize=(7, 5))
            sns.heatmap(
                df[["Age", "Income", "Score"]].corr(),
                annot=True,
                fmt=".2f",
                cmap=correlation_cmap,
                linewidths=1,
                linecolor=CARD_WHITE,
                square=True,
                ax=ax,
                cbar=False,
            )
            ax.set_title(
                "Feature Correlation",
                loc="left",
                fontsize=13,
                fontweight="bold",
                color=PRIMARY_TEXT,
                pad=14,
            )
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


elif menu == "Clustering":
    render_page_header(
        "Customer Clustering",
        "Compare K-Means and Agglomerative customer segments.",
        "Model Workspace",
    )

    method_col, _ = st.columns([1, 2], gap="medium")
    with method_col:
        metode = st.selectbox(
            "Select Clustering Method",
            ["KMeans", "Agglomerative"],
        )

    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        metric_card(
            "Number of Clusters",
            f"{k}",
            "Selected cluster count",
            "✣",
        )
    with col2:
        metric_card(
            "Customers",
            f"{len(df):,}",
            "Total records analyzed",
            "◎",
        )
    with col3:
        metric_card(
            "Clustering Method",
            metode,
            "Selected algorithm",
            "◫",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        section_header(
            "Cluster Visualization",
            "Customer groups based on annual income and spending score.",
        )

        fig, ax = plt.subplots(figsize=(11, 5))
        sns.scatterplot(
            data=df,
            x="Income",
            y="Score",
            hue=metode,
            palette=cluster_palette(k),
            s=78,
            alpha=0.88,
            ax=ax,
        )
        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")
        ax.set_title(
            f"{metode} Clustering Results",
            loc="left",
            fontsize=14,
            fontweight="bold",
            color=PRIMARY_TEXT,
            pad=14,
        )
        style_chart(ax)
        ax.legend(title="Cluster", frameon=False)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        section_header(
            "Clustering Evaluation",
            "Performance comparison using three clustering metrics.",
        )

        evaluation = calculate_evaluation().round(4)
        st.dataframe(
            evaluation,
            use_container_width=True,
            hide_index=True,
            height=220,
            column_config={
                "Method": st.column_config.TextColumn("Method"),
                "Silhouette Score": st.column_config.NumberColumn(
                    "Silhouette Score", format="%.4f"
                ),
                "Davies-Bouldin Index": st.column_config.NumberColumn(
                    "Davies-Bouldin Index", format="%.4f"
                ),
                "Calinski-Harabasz Score": st.column_config.NumberColumn(
                    "Calinski-Harabasz Score", format="%.4f"
                ),
            },
        )

        st.caption(
            "Higher Silhouette and Calinski-Harabasz scores generally indicate "
            "better-defined clusters. Lower Davies-Bouldin scores generally "
            "indicate better separation."
        )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")

    with left:
        with st.container(border=True):
            section_header(
                "Average Cluster Characteristics",
                "Mean age, income, and spending score for the selected method.",
            )

            cluster_summary = (
                df.groupby(metode)[["Age", "Income", "Score"]]
                .mean()
                .round(2)
                .reset_index()
                .rename(columns={metode: "Cluster"})
            )

            st.dataframe(
                cluster_summary,
                use_container_width=True,
                hide_index=True,
                height=300,
            )

    with right:
        with st.container(border=True):
            section_header(
                "Customer Distribution",
                "Number of customers assigned to each cluster.",
            )

            cluster_counts = (
                df[metode]
                .value_counts()
                .sort_index()
                .rename_axis("Cluster")
                .reset_index(name="Customers")
            )

            st.dataframe(
                cluster_counts,
                use_container_width=True,
                hide_index=True,
                height=300,
            )


elif menu == "Prediction":
    render_page_header(
        "Customer Segment Prediction",
        "Predict a customer segment using the trained K-Means model.",
        "Prediction Workspace",
    )

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        with st.container(border=True):
            section_header(
                "Customer Information",
                "Enter annual income and spending score to generate a prediction.",
            )

            income = st.number_input(
                "Annual Income (k$)",
                min_value=0,
                max_value=200,
                value=60,
                step=1,
            )

            score = st.number_input(
                "Spending Score (1-100)",
                min_value=1,
                max_value=100,
                value=50,
                step=1,
            )

            predict_button = st.button(
                "Predict Segment",
                use_container_width=True,
            )

    with col2:
        with st.container(border=True):
            section_header(
                "Prediction Result",
                "The assigned cluster and representative customer profile.",
            )

            if predict_button:
                new_customer = pd.DataFrame(
                    [[income, score]],
                    columns=["Income", "Score"],
                )
                new_customer_scaled = scaler.transform(new_customer)
                result = kmeans.predict(new_customer_scaled)[0]
                cluster_data = df[df["KMeans"] == result]

                average_profile = (
                    cluster_data[["Age", "Income", "Score"]]
                    .mean()
                    .round(2)
                )

                st.success(f"Prediction complete: Cluster {result}")
                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <div class="prediction-label">
                            Predicted Customer Segment
                        </div>
                        <div class="prediction-value">Cluster {result}</div>
                        <div class="prediction-note">
                            Assigned by the K-Means model
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("<br>", unsafe_allow_html=True)

                metric_col1, metric_col2 = st.columns(2, gap="medium")
                with metric_col1:
                    metric_card(
                        "Average Income",
                        f"${average_profile['Income']:.2f}k",
                        "Cluster profile",
                        "↗",
                    )
                with metric_col2:
                    metric_card(
                        "Average Spending",
                        f"{average_profile['Score']:.2f}",
                        "Cluster profile",
                        "◆",
                    )

                st.markdown("<br>", unsafe_allow_html=True)
                st.progress(
                    score / 100,
                    text=f"Spending score position: {score}/100",
                )

                st.write(
                    f"Customers in this cluster: **{len(cluster_data)}**"
                )
                st.write(
                    "Average customer age: "
                    f"**{average_profile['Age']:.2f} years**"
                )

            else:
                st.markdown(
                    """
                    <div class="ready-card">
                        <div class="ready-icon">↗</div>
                        <div class="ready-title">Ready for Prediction</div>
                        <div class="ready-text">
                            Enter customer details and select Predict Segment
                            to view the assigned customer cluster.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


render_footer()
