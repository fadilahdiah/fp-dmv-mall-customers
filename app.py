import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# ---------- Page setup ----------
st.set_page_config(page_title="Mall Customer Segmentation", page_icon="🛍️", layout="wide")

PALETTE = ["#6366F1", "#F59E0B", "#10B981", "#EF4444", "#06B6D4",
           "#8B5CF6", "#EC4899", "#84CC16", "#F97316", "#14B8A6"]

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
    #MainMenu, footer {visibility: hidden;}

    .hero {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        padding: 2rem 2.2rem; border-radius: 18px; color: white; margin-bottom: 1.5rem;
    }
    .hero h1 {margin: 0; font-size: 2rem; font-weight: 700; color: white;}
    .hero p {margin: .4rem 0 0 0; opacity: .9; font-size: 1rem;}

    .card {
        background: white; border: 1px solid #E5E7EB; border-radius: 14px;
        padding: 1.1rem 1.3rem; box-shadow: 0 1px 3px rgba(0,0,0,.05);
    }
    .card .label {color: #6B7280; font-size: .85rem; margin-bottom: .2rem;}
    .card .value {color: #111827; font-size: 1.7rem; font-weight: 700;}

    .result {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border: 1px solid #A7F3D0; border-radius: 14px; padding: 1.2rem 1.5rem;
        color: #065F46; font-size: 1.15rem; font-weight: 600;
    }

    section[data-testid="stSidebar"] {background: #F9FAFB; border-right: 1px solid #E5E7EB;}
    .stTabs [data-baseweb="tab"] {font-weight: 600;}
    div[data-testid="stDataFrame"] {border-radius: 12px; overflow: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


def card(label, value):
    st.markdown(
        f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height=420):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        font=dict(family="Inter, sans-serif", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ---------- Data & models ----------
@st.cache_data
def load_data():
    data = pd.read_csv("Mall_Customers.csv")
    return data.rename(columns={"Annual Income (k$)": "Income", "Spending Score (1-100)": "Score"})


@st.cache_data
def run_models(data, k):
    data = data.copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[["Income", "Score"]])

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
    data["KMeans"] = kmeans.labels_
    data["Agglomerative"] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_scaled)

    centers = scaler.inverse_transform(kmeans.cluster_centers_)
    return data, X_scaled, scaler, kmeans, centers


df_raw = load_data()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🛍️ Mall Customers")
    menu = st.radio("Navigation", ["Dataset", "Visualization", "Clustering", "Predict Segment"],
                    label_visibility="collapsed")
    st.divider()
    k = st.slider("Number of clusters", 2, 10, 5)
    st.caption("Applies to both K-Means and Agglomerative Clustering.")

df, X_scaled, scaler, kmeans, centers = run_models(df_raw, k)

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <h1>Mall Customer Segmentation</h1>
        <p>Customer clustering with K-Means and Agglomerative Clustering based on Annual Income and Spending Score.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Pages ----------
if menu == "Dataset":
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("Customers", f"{len(df):,}")
    with c2: card("Average Age", f"{df['Age'].mean():.1f}")
    with c3: card("Average Income (k$)", f"{df['Income'].mean():.1f}")
    with c4: card("Average Spending Score", f"{df['Score'].mean():.1f}")

    st.write("")
    tab1, tab2 = st.tabs(["Customer Data", "Descriptive Statistics"])
    with tab1:
        st.dataframe(df[["CustomerID", "Gender", "Age", "Income", "Score"]],
                     use_container_width=True, hide_index=True, height=450)
    with tab2:
        st.dataframe(df[["Age", "Income", "Score"]].describe().round(2), use_container_width=True)

elif menu == "Visualization":
    tab1, tab2, tab3 = st.tabs(["Distribution", "Income vs Score", "Correlation"])

    with tab1:
        col = st.selectbox("Select variable", ["Age", "Income", "Score"])
        fig = px.histogram(df, x=col, nbins=25, marginal="box",
                           color_discrete_sequence=[PALETTE[0]], title=f"Distribution of {col}")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    with tab2:
        fig = px.scatter(df, x="Income", y="Score", color="Gender",
                         color_discrete_sequence=[PALETTE[0], PALETTE[1]],
                         hover_data=["Age"], title="Annual Income vs Spending Score")
        fig.update_traces(marker=dict(size=10, opacity=0.8, line=dict(width=1, color="white")))
        st.plotly_chart(style_fig(fig, 480), use_container_width=True)

    with tab3:
        corr = df[["Age", "Income", "Score"]].corr().round(2)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Correlation Matrix")
        st.plotly_chart(style_fig(fig, 450), use_container_width=True)

elif menu == "Clustering":
    method = st.selectbox("Select method", ["KMeans", "Agglomerative"])
    plot_df = df.copy()
    plot_df[method] = "Cluster " + plot_df[method].astype(str)
    order = sorted(plot_df[method].unique(), key=lambda s: int(s.split()[1]))

    left, right = st.columns([3, 2])

    with left:
        fig = px.scatter(plot_df, x="Income", y="Score", color=method,
                         category_orders={method: order}, color_discrete_sequence=PALETTE,
                         hover_data=["Age", "Gender"], title=f"{method} Clusters")
        fig.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=1, color="white")))
        if method == "KMeans":
            fig.add_trace(go.Scatter(x=centers[:, 0], y=centers[:, 1], mode="markers", name="Centroid",
                                     marker=dict(symbol="x", size=14, color="black", line=dict(width=2))))
        st.plotly_chart(style_fig(fig, 480), use_container_width=True)

    with right:
        sizes = plot_df[method].value_counts().reindex(order).reset_index()
        sizes.columns = ["Cluster", "Customers"]
        fig = px.bar(sizes, x="Cluster", y="Customers", color="Cluster",
                     category_orders={"Cluster": order}, color_discrete_sequence=PALETTE,
                     title="Cluster Size", text="Customers")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, 480), use_container_width=True)

    st.subheader("Evaluation")
    ev = pd.DataFrame({
        "Method": ["KMeans", "Agglomerative"],
        "Silhouette": [silhouette_score(X_scaled, df["KMeans"]), silhouette_score(X_scaled, df["Agglomerative"])],
        "Davies-Bouldin": [davies_bouldin_score(X_scaled, df["KMeans"]), davies_bouldin_score(X_scaled, df["Agglomerative"])],
        "Calinski-Harabasz": [calinski_harabasz_score(X_scaled, df["KMeans"]), calinski_harabasz_score(X_scaled, df["Agglomerative"])],
    }).round(3)

    m1, m2, m3 = st.columns(3)
    best = ev.iloc[ev["Silhouette"].idxmax()]
    with m1: card("Best Silhouette", f"{best['Silhouette']:.3f}")
    with m2: card("Best Method (Silhouette)", best["Method"])
    with m3: card("Clusters", k)

    st.write("")
    st.dataframe(ev, use_container_width=True, hide_index=True)
    st.caption("Higher is better for Silhouette and Calinski-Harabasz. Lower is better for Davies-Bouldin.")

    st.subheader("Cluster Averages")
    avg = df.groupby(method)[["Age", "Income", "Score"]].mean().round(2)
    avg["Customers"] = df.groupby(method).size()
    st.dataframe(avg, use_container_width=True)

else:
    st.subheader("Predict Customer Segment (K-Means)")
    left, right = st.columns([1, 2])

    with left:
        with st.form("predict_form"):
            inc = st.number_input("Annual Income (k$)", 0, 200, 60)
            sc = st.number_input("Spending Score (1-100)", 1, 100, 50)
            submitted = st.form_submit_button("Predict", use_container_width=True, type="primary")

    with right:
        if submitted:
            result = int(kmeans.predict(scaler.transform(pd.DataFrame([[inc, sc]], columns=["Income", "Score"])))[0])
            st.markdown(f'<div class="result">This customer belongs to Cluster {result}</div>',
                        unsafe_allow_html=True)
            st.write("")

            avg = df[df["KMeans"] == result][["Age", "Income", "Score"]].mean().round(2)
            a, b, c = st.columns(3)
            with a: card("Average Age", avg["Age"])
            with b: card("Average Income (k$)", avg["Income"])
            with c: card("Average Score", avg["Score"])

            plot_df = df.copy()
            plot_df["KMeans"] = "Cluster " + plot_df["KMeans"].astype(str)
            order = sorted(plot_df["KMeans"].unique(), key=lambda s: int(s.split()[1]))
            fig = px.scatter(plot_df, x="Income", y="Score", color="KMeans",
                             category_orders={"KMeans": order}, color_discrete_sequence=PALETTE,
                             opacity=0.5, title="New Customer Position")
            fig.add_trace(go.Scatter(x=[inc], y=[sc], mode="markers", name="New customer",
                                     marker=dict(symbol="star", size=20, color="black",
                                                 line=dict(width=2, color="white"))))
            st.plotly_chart(style_fig(fig, 430), use_container_width=True)
        else:
            st.info("Enter income and spending score, then click Predict.")
