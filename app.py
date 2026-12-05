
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

    .metric-value {
        color: #192A46;
        font-size: 29px;
        font-weight: 800;
        letter-spacing: -0.8px;
    }

    .metric-note {
        color: #9AA6B9;
        font-size: 12px;
        margin-top: 5px;
    }

    .section-title {
        color: #192A46;
        font-size: 19px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 5px;
    }

    .section-description {
        color: #8290A5;
        font-size: 13px;
        margin-bottom: 18px;
    }

    .stButton > button {
        background: #3159A6;
        color: white;
        border: none;
        border-radius: 9px;
        padding: 10px 22px;
        font-weight: 600;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background: #244783;
        color: white;
        border: none;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        border-radius: 9px;
        border-color: #DCE3EF;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #E8EDF5;
        border-radius: 10px;
        overflow: hidden;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 15px;
    }

    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
    }

    hr {
        border-color: #E6EBF3;
    }

    .team-name {
        color: #192A46;
        font-size: 14px;
        font-weight: 700;
        text-align: center;
        min-height: 42px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-top: 12px;
    }

    .team-role {
        color: #8290A5;
        font-size: 12px;
        text-align: center;
        margin-top: -4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# LOAD DATA
# =========================================================
@st.cache_data
def load_data():
    data = pd.read_csv("Mall_Customers.csv")

    data = data.rename(
        columns={
            "Annual Income (k$)": "Income",
            "Spending Score (1-100)": "Score",
        }
    )

    required_columns = ["CustomerID", "Gender", "Age", "Income", "Score"]
    missing_columns = [col for col in required_columns if col not in data.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {', '.join(missing_columns)}")

    for col in ["Age", "Income", "Score"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["Income", "Score"]).copy()
    return data


try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Mall_Customers.csv was not found. Place the CSV file in the same "
        "folder as this Streamlit application."
    )
    st.stop()
except (ValueError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.stop()

if len(df) < 3:
    st.error("The dataset needs at least three valid customers.")
    st.stop()

# =========================================================
# PREPARE CLUSTERING DATA
# =========================================================
feature_columns = ["Income", "Score"]
X = df[feature_columns]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

max_clusters = min(10, len(df) - 1)

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 12px 4px 25px 4px;">
            <div style="
                font-size: 12px;
                color: #93A8CE;
                font-weight: 700;
                letter-spacing: 2px;
            ">
                CUSTOMER ANALYTICS
            </div>
            <div style="
                font-size: 23px;
                color: white;
                font-weight: 800;
                margin-top: 5px;
            ">
                Mall Insights
            </div>
            <div style="
                font-size: 12px;
                color: #91A0B8;
                margin-top: 5px;
            ">
                Customer Segmentation
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### Navigation")

    menu = st.radio(
        "Select Page",
        ["Overview", "Dataset", "Visualizations", "Clustering", "Prediction"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### Model Settings")

    k = st.slider(
        "Number of Clusters",
        min_value=2,
        max_value=max_clusters,
        value=min(5, max_clusters),
    )

    st.markdown("---")
    st.markdown(
        """
        <div style="
            color: #91A0B8;
            font-size: 11px;
            line-height: 1.8;
        ">
            <b style="color: white;">MALL INSIGHTS</b><br>
            Customer Analytics Dashboard<br>
            K-Means &amp; Agglomerative Clustering
        </div>
        """,
        unsafe_allow_html=True,
    )

# =========================================================
# CLUSTERING MODELS
# =========================================================
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["KMeans"] = kmeans.fit_predict(X_scaled)

agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
df["Agglomerative"] = agg.fit_predict(X_scaled)

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title, description=None):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )
    if description:
        st.markdown(
            f'<div class="section-description">{description}</div>',
            unsafe_allow_html=True,
        )


def style_chart(ax):
    ax.set_facecolor("#FFFFFF")
    ax.figure.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#E5EAF2")
    ax.spines["bottom"].set_color("#E5EAF2")
    ax.tick_params(colors="#75839A")
    ax.xaxis.label.set_color("#596981")
    ax.yaxis.label.set_color("#596981")
    ax.grid(axis="y", alpha=0.15)


def calculate_evaluation():
    results = []

    for method in ["KMeans", "Agglomerative"]:
        labels = df[method]

        if len(set(labels)) < 2 or len(set(labels)) >= len(df):
            results.append(
                {
                    "Method": method,
                    "Silhouette Score": None,
                    "Davies-Bouldin Index": None,
                    "Calinski-Harabasz Score": None,
                }
            )
            continue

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


def show_project_team():
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="
            text-align: center;
            color: #192A46;
            font-size: 20px;
            font-weight: 800;
            margin-bottom: 25px;
        ">
            Project Team
        </div>
        """,
        unsafe_allow_html=True,
    )

    team_members = [
        {"name": "Diah Ayu NurFadilah", "photo": "diah.jpeg"},
        {"name": "Rafa Shabiqa Adnin Imtiyaz", "photo": "rafa.jpeg"},
        {"name": "Muhammad Faiz", "photo": "faiz.jpg"},
    ]

    columns = st.columns(3, gap="large")

    for column, member in zip(columns, team_members):
        with column:
            with st.container(border=True):
                photo_path = Path(member["photo"])

                if photo_path.is_file():
                    left, center, right = st.columns([1, 2, 1])
                    with center:
                        st.image(str(photo_path), use_container_width=True)
                else:
                    st.warning(f"Photo not found: {member['photo']}")

                st.markdown(
                    f'<div class="team-name">{member["name"]}</div>',
                    unsafe_allow_html=True,
                )


def show_footer():
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown(
        """
        <div style="
            text-align: center;
            color: #9AA6B9;
            font-size: 12px;
            padding: 8px;
        ">
            Mall Insights | Customer Segmentation Dashboard
        </div>
        """,
        unsafe_allow_html=True,
    )

# =========================================================
# OVERVIEW PAGE
# =========================================================
if menu == "Overview":

    # Banner image appears above the title.
    banner_path = Path("banner.png")

    if banner_path.is_file():
        banner_left, banner_center, banner_right = st.columns([1, 8, 1])

        with banner_center:
            st.image(str(banner_path), use_container_width=True)

    st.title("Mall Customer Segmentation")

    st.markdown(
        "Analyze customer behavior through income and spending patterns."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Total Customers",
            f"{len(df):,}",
            "Customers in dataset"
        )

    with col2:
        metric_card(
            "Average Age",
            f"{df['Age'].mean():.1f}",
            "Years"
        )

    with col3:
        metric_card(
            "Average Income",
            f"${df['Income'].mean():.1f}k",
            "Annual income"
        )

    with col4:
        metric_card(
            "Average Spending",
            f"{df['Score'].mean():.1f}",
            "Spending score"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([2, 1])

    with left:

        section_header(
            "Customer Segmentation",
            "Customer distribution based on annual income and spending score."
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.scatterplot(
            data=df,
            x="Income",
            y="Score",
            hue="KMeans",
            palette="viridis",
            s=75,
            alpha=0.8,
            ax=ax
        )

        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")

        ax.set_title(
            "K-Means Customer Segments",
            loc="left",
            fontsize=13,
            fontweight="bold",
            color="#192A46",
            pad=15
        )

        style_chart(ax)
        ax.legend(title="Cluster", frameon=False)

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:

        section_header("Customer Profile")

        gender_counts = df["Gender"].value_counts()

        fig, ax = plt.subplots(figsize=(5, 4))

        ax.pie(
            gender_counts.values,
            labels=gender_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#3159A6", "#79A6E8"][:len(gender_counts)],
            wedgeprops={"width": 0.42, "edgecolor": "white"},
            textprops={"color": "#596981", "fontsize": 10}
        )

        ax.set_title(
            "Gender Distribution",
            fontsize=13,
            fontweight="bold",
            color="#192A46",
            pad=15
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("<br>", unsafe_allow_html=True)

    section_header("Cluster Summary")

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
        hide_index=True
    )

    # Project Team at the bottom of Overview.
    show_project_team()

    show_footer()


# =========================================================
# DATASET PAGE
# =========================================================
elif menu == "Dataset":

    st.title("Customer Dataset")

    st.markdown(
        "Explore customer records and descriptive statistics."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "Total Records",
            f"{len(df):,}",
            "Valid customer records"
        )

    with col2:
        metric_card(
            "Total Features",
            "5",
            "Customer attributes"
        )

    with col3:
        missing_numeric = df[
            ["Age", "Income", "Score"]
        ].isna().sum().sum()

        metric_card(
            "Missing Values",
            f"{missing_numeric}",
            "Numeric attributes"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    section_header("Customer Records")

    st.dataframe(
        df[
            [
                "CustomerID",
                "Gender",
                "Age",
                "Income",
                "Score"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    section_header("Descriptive Statistics")

    descriptive = (
        df[["Age", "Income", "Score"]]
        .describe()
        .round(2)
        .T
    )

    st.dataframe(
        descriptive,
        use_container_width=True
    )

    st.download_button(
        label="Download Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="mall_customer_data.csv",
        mime="text/csv"
    )

    show_footer()


# =========================================================
# VISUALIZATIONS PAGE
# =========================================================
elif menu == "Visualizations":

    st.title("Data Visualizations")

    st.markdown(
        "Explore customer characteristics and relationships between variables."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    section_header(
        "Variable Distribution",
        "Select a variable to explore its distribution."
    )

    selected_variable = st.selectbox(
        "Select Variable",
        ["Age", "Income", "Score"]
    )

    fig, ax = plt.subplots(figsize=(11, 4))

    sns.histplot(
        data=df,
        x=selected_variable,
        kde=True,
        bins=20,
        color="#5278BC",
        edgecolor="white",
        ax=ax
    )

    ax.set_title(
        f"{selected_variable} Distribution",
        loc="left",
        fontsize=13,
        fontweight="bold",
        color="#192A46",
        pad=15
    )

    ax.set_xlabel(selected_variable)
    ax.set_ylabel("Number of Customers")

    style_chart(ax)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        section_header("Income vs Spending Score")

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.scatterplot(
            data=df,
            x="Income",
            y="Score",
            hue="Gender",
            palette="Set1",
            s=65,
            alpha=0.8,
            ax=ax
        )

        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")

        style_chart(ax)
        ax.legend(title="Gender", frameon=False)

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:

        section_header("Correlation Matrix")

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.heatmap(
            df[["Age", "Income", "Score"]].corr(),
            annot=True,
            fmt=".2f",
            cmap="Blues",
            linewidths=1,
            linecolor="white",
            square=True,
            ax=ax,
            cbar=False
        )

        ax.set_title(
            "Feature Correlation",
            loc="left",
            fontsize=13,
            fontweight="bold",
            color="#192A46",
            pad=15
        )

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    show_footer()


# =========================================================
# CLUSTERING PAGE
# =========================================================
elif menu == "Clustering":

    st.title("Customer Clustering")

    st.markdown(
        "Compare customer segments generated by two clustering methods."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    metode = st.selectbox(
        "Select Clustering Method",
        ["KMeans", "Agglomerative"]
    )

    cluster_labels = df[metode]

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "Number of Clusters",
            f"{len(set(cluster_labels))}",
            "Actual clusters"
        )

    with col2:
        metric_card(
            "Customers",
            f"{len(df):,}",
            "Total records analyzed"
        )

    with col3:
        metric_card(
            "Clustering Method",
            metode,
            "Selected algorithm"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    section_header(
        "Cluster Visualization",
        "Customer groups based on annual income and spending score."
    )

    fig, ax = plt.subplots(figsize=(11, 5))

    sns.scatterplot(
        data=df,
        x="Income",
        y="Score",
        hue=metode,
        palette="viridis",
        s=80,
        alpha=0.85,
        ax=ax
    )

    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")

    ax.set_title(
        f"{metode} Clustering Results",
        loc="left",
        fontsize=14,
        fontweight="bold",
        color="#192A46",
        pad=15
    )

    style_chart(ax)
    ax.legend(title="Cluster", frameon=False)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("<br>", unsafe_allow_html=True)

    section_header(
        "Clustering Evaluation",
        "Performance comparison using three clustering evaluation metrics."
    )

    evaluation = calculate_evaluation().round(4)

    st.dataframe(
        evaluation,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Higher Silhouette and Calinski-Harabasz scores generally indicate "
        "better-defined clusters. Lower Davies-Bouldin scores generally "
        "indicate better separation."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:

        section_header("Average Cluster Characteristics")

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
            hide_index=True
        )

    with right:

        section_header("Customer Distribution")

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
            hide_index=True
        )

    show_footer()


# =========================================================
# PREDICTION PAGE
# =========================================================
elif menu == "Prediction":

    st.title("Customer Segment Prediction")

    st.markdown(
        "Predict the customer segment using the K-Means model."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        section_header(
            "Customer Information",
            "Enter the customer's annual income and spending score."
        )

        with st.container(border=True):

            st.markdown("#### Customer Details")

            income = st.number_input(
                "Annual Income (k$)",
                min_value=0,
                max_value=200,
                value=60,
                step=1
            )

            score = st.number_input(
                "Spending Score (1-100)",
                min_value=1,
                max_value=100,
                value=50,
                step=1
            )

            predict_button = st.button(
                "Predict Segment",
                use_container_width=True
            )

    with col2:

        section_header("Prediction Result")

        if predict_button:

            new_customer = pd.DataFrame(
                [[income, score]],
                columns=feature_columns
            )

            new_customer_scaled = scaler.transform(new_customer)

            result = int(
                kmeans.predict(new_customer_scaled)[0]
            )

            cluster_data = df[df["KMeans"] == result]

            average_profile = (
                cluster_data[["Age", "Income", "Score"]]
                .mean()
                .round(2)
            )

            st.markdown(
                f"""
                <div class="metric-card" style="padding: 28px;">
                    <div class="metric-label">
                        PREDICTED CUSTOMER SEGMENT
                    </div>

                    <div class="metric-value" style="font-size: 42px;">
                        Cluster {result}
                    </div>

                    <div class="metric-note">
                        Based on K-Means clustering
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("#### Average Cluster Characteristics")

            a, b = st.columns(2)

            with a:
                metric_card(
                    "Average Income",
                    f"{average_profile['Income']:.2f}k",
                    "Annual income"
                )

            with b:
                metric_card(
                    "Average Spending",
                    f"{average_profile['Score']:.2f}",
                    "Spending score"
                )

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("#### Cluster Information")

            st.write(
                f"Customers in this cluster: **{len(cluster_data)}**"
            )

            st.write(
                f"Average customer age: **{average_profile['Age']:.2f} years**"
            )

        else:

            st.markdown(
                """
                <div class="metric-card" style="
                    min-height: 235px;
                    display: flex;
                    flex-direction: column;
                    justify-content: center;
                    align-items: center;
                    text-align: center;
                ">
                    <div style="font-size: 38px; margin-bottom: 12px;">
                        📊
                    </div>

                    <div style="
                        font-size: 17px;
                        font-weight: 700;
                        color: #192A46;
                    ">
                        Ready for Prediction
                    </div>

                    <div style="
                        font-size: 13px;
                        color: #8A97AB;
                        margin-top: 8px;
                    ">
                        Enter customer details to view the predicted segment.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    show_footer()
