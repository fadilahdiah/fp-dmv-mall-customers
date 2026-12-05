
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)



st.set_page_config(
    page_title="MIDNIGHT | Customer Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #101828;
    --navy-light: #1C2940;
    --purple: #8065E8;
    --mint: #36CFC0;
    --bg: #F5F6FA;
    --text: #182338;
    --muted: #8792A5;
}

.stApp {
    background: var(--bg);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1500px;
    padding: 2rem 3rem 3rem 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: var(--navy);
    border-right: 1px solid #26334A;
}

section[data-testid="stSidebar"] .block-container {
    padding: 2rem 1.2rem;
}

section[data-testid="stSidebar"] * {
    color: #E8ECF5;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 9px 12px;
    border-radius: 10px;
    font-size: 14px;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #25334A;
}

section[data-testid="stSidebar"] hr {
    border-color: #2D3A50;
}

/* BRAND */

.brand {
    padding: 10px 0 25px 0;
}

.brand-icon {
    background: linear-gradient(135deg, #8065E8, #36CFC0);
    width: 43px;
    height: 43px;
    border-radius: 13px;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 13px;
}

.brand-name {
    font-family: 'Manrope', sans-serif;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: 1px;
}

.brand-caption {
    font-size: 10px;
    color: #8996AB;
    letter-spacing: 2px;
    margin-top: 5px;
}

/* HEADER */

.page-label {
    color: var(--purple);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

.page-title {
    font-family: 'Manrope', sans-serif;
    color: var(--text);
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -1.2px;
    margin-bottom: 5px;
}

.page-subtitle {
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 25px;
}

/* HERO */

.hero {
    background: linear-gradient(115deg, #171E35, #292B52 65%, #3B3870);
    padding: 32px;
    border-radius: 20px;
    color: white;
    position: relative;
    overflow: hidden;
    margin-bottom: 26px;
    border: 1px solid #41436D;
}

.hero h2 {
    color: white;
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #C0C5DD;
    font-size: 13px;
    margin-top: 9px;
    max-width: 650px;
}

.hero-tag {
    display: inline-block;
    background: #ffffff16;
    border: 1px solid #ffffff25;
    color: #D8D3FF;
    padding: 6px 12px;
    border-radius: 30px;
    font-size: 10px;
    letter-spacing: 1px;
    margin-bottom: 17px;
}

/* KPI */

.kpi {
    background: white;
    border: 1px solid #E9EBF2;
    border-radius: 16px;
    padding: 20px;
    min-height: 135px;
    box-shadow: 0 4px 15px #17213A08;
}

.kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.kpi-label {
    color: #8792A5;
    font-size: 12px;
    font-weight: 600;
}

.kpi-icon {
    width: 34px;
    height: 34px;
    background: #F0EDFF;
    color: #8065E8;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    font-size: 17px;
}

.kpi-value {
    color: #182338;
    font-family: 'Manrope', sans-serif;
    font-size: 28px;
    font-weight: 800;
    margin-top: 15px;
}

.kpi-note {
    font-size: 11px;
    color: #9AA4B5;
    margin-top: 3px;
}

/* SECTION */

.section-heading {
    font-family: 'Manrope', sans-serif;
    font-size: 18px;
    font-weight: 800;
    color: #182338;
    margin: 27px 0 13px 0;
}

.section-note {
    font-size: 12px;
    color: #929CAF;
    margin-top: -8px;
    margin-bottom: 15px;
}

/* PANEL */

.panel {
    background: white;
    border: 1px solid #E9EBF2;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 15px #17213A06;
    margin-bottom: 15px;
}

.panel-title {
    font-size: 14px;
    font-weight: 800;
    color: #26334A;
    margin-bottom: 4px;
}

.panel-subtitle {
    color: #929CAF;
    font-size: 11px;
}

/* BUTTON */

.stButton button {
    background: linear-gradient(110deg, #8065E8, #6650CB);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 43px;
    transition: 0.2s;
}

.stButton button:hover {
    background: #5945B9;
    color: white;
    border: none;
    transform: translateY(-1px);
}

/* INPUTS */

.stTextInput input,
.stNumberInput input {
    border-radius: 10px;
}

.stSelectbox div[data-baseweb="select"] > div {
    border-radius: 10px;
}

/* FOOTER */

.footer {
    border-top: 1px solid #E6E9F0;
    margin-top: 40px;
    padding-top: 20px;
    text-align: center;
    font-size: 11px;
    color: #A1A9B8;
    letter-spacing: 1px;
}

</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    data = pd.read_csv("Mall_Customers.csv")

    data = data.rename(columns={
        "Annual Income (k$)": "Income",
        "Spending Score (1-100)": "Score"
    })

    return data


try:
    df = load_data()
except FileNotFoundError:
    st.error("Mall_Customers.csv was not found in the repository.")
    st.stop()

X = df[["Income", "Score"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">◈</div>
        <div class="brand-name">MIDNIGHT<span style="color:#8065E8">.</span></div>
        <div class="brand-caption">CUSTOMER INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(
        "<div style='font-size:10px;color:#8190A8;letter-spacing:2px;font-weight:700;margin-bottom:12px;'>WORKSPACE</div>",
        unsafe_allow_html=True
    )

    menu = st.radio(
        "Navigation",
        [
            "Overview",
            "Customer Dataset",
            "Data Exploration",
            "Cluster Analysis",
            "Segment Prediction"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        "<div style='font-size:10px;color:#8190A8;letter-spacing:2px;font-weight:700;'>MODEL SETTINGS</div>",
        unsafe_allow_html=True
    )

    k = st.slider(
        "Number of Clusters",
        min_value=2,
        max_value=10,
        value=5
    )

    st.markdown("---")

    st.markdown("""
    <div style="font-size:11px;line-height:2;color:#8996AB;">
        <b style="color:#DCE3EF;">PROJECT DETAILS</b><br>
        Dataset: Mall Customers<br>
        Features: Income & Spending<br>
        Models: K-Means / Agglomerative<br>
        Version: 1.0.0
    </div>
    """, unsafe_allow_html=True)


kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

df["KMeans"] = kmeans.fit_predict(X_scaled)

agg = AgglomerativeClustering(
    n_clusters=k,
    linkage="ward"
)

df["Agglomerative"] = agg.fit_predict(X_scaled)


def page_header(label, title, subtitle):
    st.markdown(f"""
    <div class="page-label">{label}</div>
    <div class="page-title">{title}</div>
    <div class="page-subtitle">{subtitle}</div>
    """, unsafe_allow_html=True)


def hero(title, description):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-tag">✦ CUSTOMER INTELLIGENCE PLATFORM</div>
        <h2>{title}</h2>
        <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)


def section(title, subtitle=None):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )

    if subtitle:
        st.markdown(
            f'<div class="section-note">{subtitle}</div>',
            unsafe_allow_html=True
        )


def metric_card(label, value, icon, note):
    st.markdown(f"""
    <div class="kpi">
        <div class="kpi-top">
            <div class="kpi-label">{label}</div>
            <div class="kpi-icon">{icon}</div>
        </div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def panel_start(title, subtitle):
    st.markdown(f"""
    <div class="panel">
        <div class="panel-title">{title}</div>
        <div class="panel-subtitle">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def plot_layout(fig, height=420):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        font=dict(
            family="DM Sans",
            color="#8792A5",
            size=11
        ),
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(
            bgcolor="rgba(255,255,255,0)",
            borderwidth=0
        ),
        hoverlabel=dict(
            bgcolor="#182338",
            font_color="white"
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#EFF1F6",
        zeroline=False
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EFF1F6",
        zeroline=False
    )

    return fig


if menu == "Overview":

    page_header(
        "DASHBOARD / OVERVIEW",
        "Customer Intelligence",
        "A comprehensive view of customer demographics, purchasing behavior and segmentation."
    )

    hero(
        "Understand Your Customers Better.",
        "Transform customer data into meaningful insights. Explore spending behavior, discover customer segments and identify valuable patterns."
    )

    section("Performance Overview", "Key metrics from the Mall Customers dataset.")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Total Customers",
            f"{len(df):,}",
            "♧",
            "Total customer records"
        )

    with c2:
        metric_card(
            "Average Income",
            f"${df['Income'].mean():.1f}K",
            "$",
            "Annual income per customer"
        )

    with c3:
        metric_card(
            "Spending Score",
            f"{df['Score'].mean():.1f}",
            "↗",
            "Average spending behavior"
        )

    with c4:
        metric_card(
            "Active Segments",
            str(k),
            "◈",
            "Configured cluster groups"
        )

    section("Customer Insights", "Explore the distribution and characteristics of your customers.")

    left, right = st.columns([1.65, 1])

    with left:

        fig = px.scatter(
            df,
            x="Income",
            y="Score",
            color="KMeans",
            color_continuous_scale="Viridis",
            hover_data=["CustomerID", "Gender", "Age"],
            title="Income vs. Spending Behavior",
            labels={
                "Income": "Annual Income (k$)",
                "Score": "Spending Score",
                "KMeans": "Cluster"
            }
        )

        fig.update_traces(
            marker=dict(size=10, opacity=0.8)
        )

        fig.update_layout(coloraxis_showscale=False)

        st.plotly_chart(
            plot_layout(fig, 440),
            use_container_width=True
        )

    with right:

        gender = df["Gender"].value_counts().reset_index()
        gender.columns = ["Gender", "Customers"]

        fig = px.pie(
            gender,
            names="Gender",
            values="Customers",
            hole=0.68,
            color="Gender",
            color_discrete_map={
                "Male": "#8065E8",
                "Female": "#36CFC0"
            },
            title="Customer Demographics"
        )

        fig.update_traces(
            textinfo="percent",
            textfont_size=13
        )

        st.plotly_chart(
            plot_layout(fig, 440),
            use_container_width=True
        )

    section("Customer Profile", "A quick look at the dataset's numerical characteristics.")

    a, b, c = st.columns(3)

    for col, variable, label in zip(
        [a, b, c],
        ["Age", "Income", "Score"],
        ["Age Distribution", "Income Distribution", "Spending Distribution"]
    ):
        with col:

            fig = px.histogram(
                df,
                x=variable,
                nbins=20,
                title=label,
                color_discrete_sequence=["#8065E8"],
                opacity=0.85
            )

            fig.update_traces(marker_line_width=0)

            st.plotly_chart(
                plot_layout(fig, 280),
                use_container_width=True
            )


elif menu == "Customer Dataset":

    page_header(
        "DATA MANAGEMENT / DATASET",
        "Customer Database",
        "Browse, search and inspect the original customer records."
    )

    section("Dataset Summary")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("Observations", len(df), "▤", "Total records")

    with c2:
        metric_card("Variables", 5, "◫", "Original dataset columns")

    with c3:
        metric_card(
            "Missing Values",
            int(df.isnull().sum().sum()),
            "⌕",
            "Total missing entries"
        )

    section("Customer Records")

    search = st.text_input(
        "Search Customer ID",
        placeholder="Enter a customer ID..."
    )

    gender_filter = st.selectbox(
        "Filter by Gender",
        ["All", "Male", "Female"]
    )

    display_df = df[
        ["CustomerID", "Gender", "Age", "Income", "Score"]
    ].copy()

    if search:
        display_df = display_df[
            display_df["CustomerID"].astype(str).str.contains(
                search, case=False
            )
        ]

    if gender_filter != "All":
        display_df = display_df[
            display_df["Gender"] == gender_filter
        ]

    st.caption(f"Showing {len(display_df)} customer records.")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=400
    )

    st.download_button(
        "↓ Download Filtered Dataset",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="customer_dataset.csv",
        mime="text/csv"
    )

    section("Descriptive Statistics")

    st.dataframe(
        df[["Age", "Income", "Score"]].describe().round(2),
        use_container_width=True
    )


elif menu == "Data Exploration":

    page_header(
        "EXPLORATION / VISUALIZATION",
        "Explore Customer Behavior",
        "Discover distributions, relationships and correlations across customer attributes."
    )

    section("Variable Distribution")

    variable = st.selectbox(
        "Select a Variable",
        ["Age", "Income", "Score"]
    )

    left, right = st.columns([1.5, 1])

    with left:

        fig = px.histogram(
            df,
            x=variable,
            nbins=25,
            marginal="box",
            title=f"Distribution of {variable}",
            color_discrete_sequence=["#8065E8"]
        )

        st.plotly_chart(
            plot_layout(fig, 400),
            use_container_width=True
        )

    with right:

        metric_card(
            "Mean",
            f"{df[variable].mean():.2f}",
            "μ",
            f"Average {variable.lower()}"
        )

        st.markdown("")

        metric_card(
            "Median",
            f"{df[variable].median():.2f}",
            "◉",
            f"Median {variable.lower()}"
        )

        st.markdown("")

        metric_card(
            "Standard Deviation",
            f"{df[variable].std():.2f}",
            "σ",
            "Data variability"
        )

    section("Income & Spending Relationship")

    fig = px.scatter(
        df,
        x="Income",
        y="Score",
        color="Gender",
        size="Age",
        hover_name="CustomerID",
        color_discrete_map={
            "Male": "#8065E8",
            "Female": "#36CFC0"
        },
        title="Customer Income and Spending Patterns"
    )

    st.plotly_chart(
        plot_layout(fig, 470),
        use_container_width=True
    )

    section("Correlation Matrix")

    corr = df[["Age", "Income", "Score"]].corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="Purples",
        aspect="auto",
        title="Feature Correlation Heatmap"
    )

    st.plotly_chart(
        plot_layout(fig, 350),
        use_container_width=True
    )


elif menu == "Cluster Analysis":

    page_header(
        "MACHINE LEARNING / CLUSTERING",
        "Customer Segmentation",
        "Compare unsupervised learning algorithms and evaluate their clustering performance."
    )

    method = st.selectbox(
        "Select Clustering Algorithm",
        ["KMeans", "Agglomerative"]
    )

    labels = df[method]

    silhouette = silhouette_score(X_scaled, labels)
    db_score = davies_bouldin_score(X_scaled, labels)
    ch_score = calinski_harabasz_score(X_scaled, labels)

    section("Model Performance")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "Silhouette Score",
            f"{silhouette:.3f}",
            "◈",
            "Higher is better"
        )

    with c2:
        metric_card(
            "Davies-Bouldin Index",
            f"{db_score:.3f}",
            "◇",
            "Lower is better"
        )

    with c3:
        metric_card(
            "Calinski-Harabasz",
            f"{ch_score:.2f}",
            "↗",
            "Higher is better"
        )

    section("Cluster Visualization")

    plot_df = df.copy()
    plot_df["Cluster"] = labels.astype(str)

    fig = px.scatter(
        plot_df,
        x="Income",
        y="Score",
        color="Cluster",
        hover_data=["CustomerID", "Age", "Gender"],
        color_discrete_sequence=[
            "#8065E8", "#36CFC0", "#F5B85C",
            "#EF7D8B", "#5388D8", "#9C78BD",
            "#A8BD65", "#E69A62", "#5D9EAA", "#D66DAD"
        ],
        title=f"{method} Segmentation Results"
    )

    fig.update_traces(
        marker=dict(size=11, opacity=0.85)
    )

    st.plotly_chart(
        plot_layout(fig, 500),
        use_container_width=True
    )

    section("Algorithm Comparison")

    comparison = pd.DataFrame({
        "Algorithm": ["K-Means", "Agglomerative"],
        "Silhouette Score": [
            silhouette_score(X_scaled, df["KMeans"]),
            silhouette_score(X_scaled, df["Agglomerative"])
        ],
        "Davies-Bouldin Index": [
            davies_bouldin_score(X_scaled, df["KMeans"]),
            davies_bouldin_score(X_scaled, df["Agglomerative"])
        ],
        "Calinski-Harabasz": [
            calinski_harabasz_score(X_scaled, df["KMeans"]),
            calinski_harabasz_score(X_scaled, df["Agglomerative"])
        ]
    })

    st.dataframe(
        comparison.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Silhouette and Calinski-Harabasz: higher values indicate better separation. "
        "Davies-Bouldin: lower values indicate better clustering."
    )

    section("Cluster Characteristics")

    summary = df.groupby(method).agg(
        Customers=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Income", "mean"),
        Average_Spending=("Score", "mean")
    ).round(2)

    st.dataframe(
        summary,
        use_container_width=True
    )

    fig = px.bar(
        summary.reset_index(),
        x=method,
        y=["Average_Income", "Average_Spending"],
        barmode="group",
        title="Average Cluster Characteristics",
        color_discrete_sequence=["#8065E8", "#36CFC0"]
    )

    st.plotly_chart(
        plot_layout(fig, 380),
        use_container_width=True
    )


elif menu == "Segment Prediction":

    page_header(
        "PREDICTIVE ANALYTICS / CUSTOMER SEGMENT",
        "Predict Customer Segment",
        "Classify a new customer based on annual income and spending behavior."
    )

    hero(
        "Know Your Next Customer.",
        "Enter customer information and let the K-Means model identify the most suitable customer segment."
    )

    section("Customer Information")

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown("### Annual Income")

            income = st.number_input(
                "Annual Income (k$)",
                min_value=0,
                max_value=200,
                value=60,
                step=1
            )

            st.caption("Enter the customer's estimated annual income.")

    with right:

        with st.container(border=True):

            st.markdown("### Spending Score")

            spending = st.number_input(
                "Spending Score (1-100)",
                min_value=1,
                max_value=100,
                value=50,
                step=1
            )

            st.caption("Enter the customer's spending score.")

    if st.button("✦ ANALYZE CUSTOMER", use_container_width=True):

        prediction = kmeans.predict(
            scaler.transform([[income, spending]])
        )[0]

        cluster_data = df[df["KMeans"] == prediction]

        average = cluster_data[
            ["Age", "Income", "Score"]
        ].mean().round(2)

        st.markdown("---")

        st.markdown(
            f"""
            <div style="
                background:linear-gradient(120deg,#171E35,#51448D);
                padding:35px;
                border-radius:18px;
                color:white;
                text-align:center;
                border:1px solid #6554A8;
            ">
                <div style="font-size:11px;letter-spacing:3px;color:#C6B9FF;">
                    PREDICTION RESULT
                </div>
                <div style="font-size:42px;font-weight:800;margin:12px 0;">
                    CLUSTER {prediction}
                </div>
                <div style="font-size:13px;color:#D3D4E8;">
                    Customer successfully assigned to a segment
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        section("Segment Profile")

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "Average Age",
                f"{average['Age']:.1f}",
                "♧",
                "Years"
            )

        with c2:
            metric_card(
                "Average Income",
                f"${average['Income']:.1f}K",
                "$",
                "Annual income"
            )

        with c3:
            metric_card(
                "Average Spending",
                f"{average['Score']:.1f}",
                "↗",
                "Spending score"
            )

        st.info(
            f"This segment contains {len(cluster_data)} customers "
            "in the original dataset."
        )

        section("Customer Position")

        fig = px.scatter(
            df,
            x="Income",
            y="Score",
            color="KMeans",
            color_continuous_scale="Viridis",
            hover_data=["CustomerID", "Gender", "Age"],
            title="New Customer Position in Segmentation Space"
        )

        fig.add_trace(
            go.Scatter(
                x=[income],
                y=[spending],
                mode="markers",
                name="New Customer",
                marker=dict(
                    color="#FF5D8F",
                    size=19,
                    symbol="star",
                    line=dict(color="white", width=2)
                )
            )
        )

        fig.update_layout(coloraxis_showscale=False)

        st.plotly_chart(
            plot_layout(fig, 470),
            use_container_width=True
        )


st.markdown("""
<div class="footer">
    ◈ MIDNIGHT CUSTOMER INTELLIGENCE<br><br>
    CUSTOMER SEGMENTATION • K-MEANS • AGGLOMERATIVE CLUSTERING
    <br><br>
    DATA-DRIVEN INSIGHTS, SMARTER DECISIONS.
</div>
""", unsafe_allow_html=True)
