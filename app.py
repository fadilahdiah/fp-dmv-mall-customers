import base64
import io
import mimetypes
import wave
from pathlib import Path

import numpy as np

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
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


PRIMARY_NAVY = "#10231C"      # hijau gelap (sidebar, header)
SECONDARY_NAVY = "#3A6FF7"
CREAM = "#F4F6F0"
CARD_WHITE = "#FFFFFF"
GOLD = "#FF6B4A"              # coral
LIGHT_GOLD = "#C6F24E"        # lime
LIME = "#C6F24E"
CORAL = "#FF6B4A"
PRIMARY_TEXT = "#10231C"
SECONDARY_TEXT = "#4A5A52"
BORDER = "#DDE3D6"
SUCCESS_GREEN = "#0FA37F"
CLUSTER_COLORS = [
    "#3A6FF7",
    "#FF6B4A",
    "#F2A900",
    "#0FA37F",
    "#9B5DE5",
    "#E84393",
    "#00A8C6",
    "#8D6E63",
    "#6B7280",
    "#7CB342",
]

# warna tetap per tipe segmen, biar kartu & titik di grafik sama warnanya
SEGMENT_STYLE = {
    "Big Spenders": ("👑", "#3A6FF7", "High income, high spending",
                     "Keep them close: VIP perks, early access to new arrivals, premium service."),
    "Trend Chasers": ("🎉", "#FF6B4A", "Low income, high spending",
                      "Flash sales, student bundles, and social media drops. Skip credit-based promos."),
    "Careful Rich": ("🧐", "#F2A900", "High income, low spending",
                     "Find out why they hold back, then win them with quality and exclusive offers."),
    "Savers": ("🐷", "#0FA37F", "Low income, low spending",
               "Value bundles and essentials deals. Low-cost promos are enough."),
    "Steady Middle": ("🙂", "#9B5DE5", "Medium income, medium spending",
                      "Regular promos and member points to keep visits steady."),
    "Comfortable Middle": ("💼", "#00A8C6", "High income, medium spending",
                           "Upsell with bundles and loyalty points on bigger baskets."),
    "Keen Shoppers": ("🛍️", "#E84393", "Medium income, high spending",
                      "Reward frequent visits with points and new-arrival alerts."),
    "Budget Regulars": ("🛒", "#7CB342", "Low income, medium spending",
                        "Weekday deals and price-friendly bundles."),
    "Light Buyers": ("🧾", "#8D6E63", "Medium income, low spending",
                     "Simple first-purchase vouchers to bring them back."),
    # dipakai kalau segmen income & score sedang kepecah 2 karena umur (k=6)
    "Young Middle": ("🎧", "#9B5DE5", "Medium income, medium spending, younger",
                     "App points and cashback, entertainment and F&B promos, paylater options."),
    "Mature Middle": ("🏡", "#00A8C6", "Medium income, medium spending, older",
                      "Loyalty program, family and household promos, reach them via SMS or email."),
}

FEATURES = ["Age", "Income", "Score"]
DEFAULT_K = 6


def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: "IBM Plex Sans", "Segoe UI", Arial, sans-serif;
        }

        .stApp,
        div[data-testid="stAppViewContainer"] {
            background: #F4F6F0;
            color: #10231C;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stToolbar"] {
            visibility: hidden;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1400px;
        }

        /* ---------- sidebar ---------- */
        [data-testid="stSidebar"] {
            background: #10231C;
        }

        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.25rem;
        }

        [data-testid="stSidebar"] * {
            color: #FFFFFF;
        }

        [data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.15);
            margin: 1.1rem 0;
        }

        [data-testid="stSidebar"] h3 {
            color: #C6F24E !important;
            font-size: 13px !important;
            font-weight: 700 !important;
            margin: 0 0 0.6rem 0;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            border-radius: 8px;
            padding: 10px 12px;
            margin: 3px 0;
            width: 100%;
            transition: background 0.15s ease;
        }

        /* sembunyiin bulatan radio */
        [data-testid="stSidebar"] [role="radiogroup"] label > div > div:not([data-testid="stMarkdownContainer"]) {
            display: none;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label p {
            font-size: 16px !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: rgba(255, 255, 255, 0.08);
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: #C6F24E;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
            color: #10231C !important;
            font-weight: 700 !important;
        }

        [data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
            background: #C6F24E !important;
            border-color: #C6F24E !important;
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #E3EBE6;
        }

        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 4px 4px 10px 4px;
        }

        .brand-mark {
            width: 44px;
            height: 44px;
            border-radius: 10px;
            background: #C6F24E;
            display: grid;
            place-items: center;
            color: #10231C;
        }

        .brand-name {
            color: #FFFFFF;
            font-family: "Space Grotesk", Arial, sans-serif;
            font-size: 22px;
            font-weight: 700;
        }

        .brand-subtitle {
            color: #C6F24E;
            font-size: 12px;
            font-weight: 600;
            margin-top: 2px;
        }

        .sidebar-footer-title {
            color: #FFFFFF;
            font-size: 13px;
            font-weight: 700;
        }

        .sidebar-footer-text {
            color: #E3EBE6;
            font-size: 12px;
            line-height: 1.6;
            margin-top: 6px;
        }

        /* ---------- teks umum ---------- */
        h1, h2, h3, h4 {
            color: #10231C !important;
        }

        p, label, [data-testid="stMarkdownContainer"] p {
            color: #33433B;
        }

        /* ---------- header gelap ---------- */
        .hero {
            background: #10231C;
            border-radius: 16px;
            padding: 34px 38px;
            margin-bottom: 1.4rem;
        }

        .hero-eyebrow {
            color: #C6F24E;
            font-size: 14px;
            font-weight: 700;
            margin-bottom: 8px;
        }

        .hero-title {
            color: #FFFFFF;
            font-family: "Space Grotesk", Arial, sans-serif;
            font-size: 48px;
            font-weight: 700;
            line-height: 1.08;
        }

        .hero-title.small {
            font-size: 38px;
        }

        .hero-sub {
            color: #E3EBE6;
            font-size: 17px;
            line-height: 1.55;
            margin-top: 14px;
            max-width: 900px;
        }

        .hero-mark {
            background: #C6F24E;
            color: #10231C;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 4px;
            box-decoration-break: clone;
            -webkit-box-decoration-break: clone;
        }

        .section-header {
            margin: 0.25rem 0 1rem 0;
        }

        .section-title {
            color: #10231C;
            font-family: "Space Grotesk", Arial, sans-serif;
            font-size: 22px;
            font-weight: 700;
            margin-bottom: 3px;
        }

        .section-description {
            color: #4A5A52;
            font-size: 14px;
            line-height: 1.55;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #DDE3D6 !important;
            border-radius: 14px !important;
            padding: 18px;
            margin-bottom: 1rem;
        }

        /* ---------- KPI ---------- */
        .metric-card {
            background: #FFFFFF;
            border: 2px solid #10231C;
            border-radius: 14px;
            padding: 18px 20px;
            min-height: 132px;
            transition: transform 0.15s ease;
        }

        .metric-card:hover,
        .seg-card:hover {
            transform: translateY(-4px);
        }

        .metric-top {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 6px;
        }

        .metric-label {
            color: #33433B;
            font-size: 15px;
            font-weight: 600;
        }

        .metric-icon {
            display: none;
        }

        .metric-emoji {
            font-size: 22px;
        }

        .metric-value {
            color: #10231C;
            font-family: "Space Grotesk", Arial, sans-serif;
            font-size: 40px;
            font-weight: 700;
            line-height: 1.1;
        }

        .metric-note {
            color: #4A5A52;
            font-size: 13px;
            margin-top: 4px;
        }

        /* ---------- kartu segmen ---------- */
        .seg-card {
            border-radius: 14px;
            padding: 18px;
            min-height: 250px;
            transition: transform 0.15s ease;
            margin-bottom: 12px;
        }

        .seg-emoji {
            font-size: 38px;
            line-height: 1;
        }

        .seg-name {
            font-family: "Space Grotesk", Arial, sans-serif;
            font-size: 22px;
            font-weight: 700;
            margin-top: 10px;
            line-height: 1.15;
        }

        .seg-count {
            font-family: "Space Grotesk", Arial, sans-serif;
            font-size: 30px;
            font-weight: 700;
            margin-top: 8px;
        }

        .seg-meta {
            font-size: 14px;
            font-weight: 500;
            margin-top: 2px;
        }

        .seg-tip {
            font-size: 14px;
            line-height: 1.45;
            margin-top: 12px;
            padding-top: 10px;
            border-top: 1px solid currentColor;
        }

        .seg-card.big {
            min-height: 0;
            padding: 28px;
        }

        .seg-card.big .seg-emoji { font-size: 60px; }
        .seg-card.big .seg-name { font-size: 36px; }
        .seg-card.big .seg-count { font-size: 22px; }
        .seg-card.big .seg-tip { font-size: 16px; }

        /* ---------- tim ---------- */
        .profile-card {
            text-align: center;
            padding: 6px 4px;
        }

        .profile-photo-frame {
            width: 132px;
            height: 132px;
            border-radius: 50%;
            overflow: hidden;
            border: 5px solid #C6F24E;
            box-sizing: border-box;
            margin: 0 auto 12px auto;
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
            color: #FFFFFF;
            font-family: "Space Grotesk", Arial, sans-serif;
            font-size: 18px;
            font-weight: 700;
            line-height: 1.3;
            white-space: normal;
            overflow-wrap: normal;
            word-break: keep-all;
        }

        .profile-role {
            color: #E3EBE6;
            font-size: 14px;
            margin-top: 4px;
        }

        .team-band {
            background: #10231C;
            border-radius: 16px;
            padding: 26px 30px 10px 30px;
            margin-top: 1.5rem;
        }

        .team-title {
            color: #FFFFFF;
            font-family: "Space Grotesk", Arial, sans-serif;
            font-size: 24px;
            font-weight: 700;
        }

        .team-sub {
            color: #C6F24E;
            font-size: 14px;
            font-weight: 600;
            margin: 2px 0 18px 0;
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

        .ready-title {
            color: #10231C;
            font-family: "Space Grotesk", Arial, sans-serif;
            font-size: 20px;
            font-weight: 700;
        }

        .ready-text {
            color: #4A5A52;
            font-size: 14px;
            line-height: 1.6;
            margin-top: 6px;
            max-width: 320px;
        }

        .footer {
            color: #4A5A52;
            font-size: 13px;
            text-align: center;
            padding: 18px 10px 6px 10px;
            border-top: 1px solid #DDE3D6;
            margin-top: 2rem;
        }

        /* ---------- tombol & input ---------- */
        .stButton > button,
        [data-testid="stDownloadButton"] > button {
            background: #10231C;
            color: #FFFFFF;
            border: 2px solid #10231C;
            border-radius: 10px;
            padding: 10px 20px;
            font-weight: 700;
            transition: transform 0.15s ease;
        }

        .stButton > button:hover,
        [data-testid="stDownloadButton"] > button:hover {
            background: #C6F24E;
            border-color: #10231C;
            color: #10231C;
            transform: translateY(-2px);
        }

        .stButton > button *,
        [data-testid="stDownloadButton"] > button * {
            color: inherit !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {
            border-radius: 10px;
            border-color: #B8C2B2;
            background: #FFFFFF;
        }

        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input {
            color: #10231C !important;
            -webkit-text-fill-color: #10231C !important;
            background-color: #FFFFFF !important;
            font-weight: 600 !important;
            font-size: 16px !important;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid #DDE3D6;
            border-radius: 10px;
            overflow: hidden;
            background: #FFFFFF;
        }

        [data-testid="stCaptionContainer"] {
            color: #4A5A52;
        }


        /* ---------- animasi ---------- */
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(18px); }
            to   { opacity: 1; transform: translateY(0); }
        }

        @keyframes popIn {
            0%   { opacity: 0; transform: scale(0.85); }
            70%  { opacity: 1; transform: scale(1.03); }
            100% { opacity: 1; transform: scale(1); }
        }

        @keyframes glow {
            0%, 100% { box-shadow: 0 0 0 0 rgba(198, 242, 78, 0.0); }
            50%      { box-shadow: 0 0 0 10px rgba(198, 242, 78, 0.45); }
        }

        @keyframes floaty {
            0%, 100% { transform: translateY(0); }
            50%      { transform: translateY(-4px); }
        }

        @keyframes wiggle {
            0%, 100% { transform: rotate(0deg); }
            25%      { transform: rotate(-10deg); }
            75%      { transform: rotate(10deg); }
        }

        @keyframes markSweep {
            from { background-size: 0% 100%; }
            to   { background-size: 100% 100%; }
        }

        @property --num {
            syntax: "<integer>";
            initial-value: 0;
            inherits: false;
        }

        @keyframes countUp {
            from { --num: 0; }
        }

        .count-up {
            animation: countUp 1.4s ease-out forwards;
            counter-reset: num var(--num);
        }

        .count-up::after {
            content: counter(num);
        }

        .hero {
            animation: fadeUp 0.6s ease-out both;
        }

        .hero-mark {
            background: linear-gradient(#C6F24E, #C6F24E) no-repeat left / 0% 100%;
            animation: markSweep 0.9s 0.5s ease-out forwards;
        }

        .metric-card,
        .seg-card,
        div[data-testid="stVerticalBlockBorderWrapper"],
        .team-band {
            animation: fadeUp 0.55s ease-out both;
        }

        .seg-card:hover .seg-emoji {
            animation: wiggle 0.5s ease-in-out;
        }

        .seg-emoji {
            display: inline-block;
        }

        .seg-card.big {
            animation: popIn 0.55s ease-out both, glow 1.6s 0.6s ease-in-out 2;
        }

        .seg-card.big .seg-emoji {
            animation: floaty 2s ease-in-out infinite;
        }

        .brand-mark {
            animation: floaty 3s ease-in-out infinite;
        }

        .profile-photo-frame {
            transition: transform 0.25s ease;
        }

        .profile-photo-frame:hover {
            transform: scale(1.06) rotate(-3deg);
        }

        /* player audio disembunyiin, suaranya tetap bunyi */
        [data-testid="stAudio"] {
            position: absolute;
            width: 1px;
            height: 1px;
            opacity: 0;
            pointer-events: none;
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation: none !important;
                transition: none !important;
            }
            .hero-mark { background-size: 100% 100%; }
        }

        @media (max-width: 900px) {
            .hero { padding: 24px; }
            .hero-title { font-size: 34px; }
            .hero-title.small { font-size: 28px; }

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
    if not photo_path.exists():
        # placeholder kalau fotonya belum di-upload
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
            "<rect width='100' height='100' fill='#C6F24E'/>"
            "<circle cx='50' cy='38' r='18' fill='#10231C'/>"
            "<rect x='20' y='62' width='60' height='38' rx='30' fill='#10231C'/></svg>"
        )
        return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode("ascii")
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
        <div class="hero">
            <div class="hero-eyebrow">{eyebrow}</div>
            <div class="hero-title small">{title}</div>
            <div class="hero-sub">{subtitle}</div>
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


def make_sound(notes, note_len=0.14, volume=0.35, rate=22050):
    # bikin bunyi "ting" dari beberapa nada, hasilnya file wav di memori
    parts = []
    for freq in notes:
        t = np.linspace(0, note_len, int(rate * note_len), endpoint=False)
        tone = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * 2 * freq * t)
        env = np.exp(-5 * t / note_len)
        parts.append(tone * env)
    audio = np.concatenate(parts)
    audio = (audio / np.abs(audio).max() * volume * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio.tobytes())
    return buf.getvalue()


# nada beda-beda tiap segmen biar kerasa bedanya
SEGMENT_SOUND = {
    "Big Spenders": [523, 659, 784, 1047],
    "Trend Chasers": [784, 988, 1175],
    "Careful Rich": [440, 554, 659],
    "Savers": [392, 330],
    "Young Middle": [587, 740, 880],
    "Mature Middle": [392, 494, 587],
}


def play_sound(notes):
    if st.session_state.get("sound_on", True):
        st.audio(make_sound(notes), format="audio/wav", autoplay=True)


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


def text_on(hex_color):
    # pilih teks putih atau gelap, mana yang kontrasnya lebih tinggi
    def lum(h):
        h = h.lstrip("#")
        rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        rgb = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]

    bg = lum(hex_color)
    white = 1.05 / (bg + 0.05)
    dark = (bg + 0.05) / (lum(PRIMARY_TEXT) + 0.05)
    return "#FFFFFF" if white >= dark else PRIMARY_TEXT


def name_segments(data, label_col):
    # kasih nama segmen dari rata-rata income & score tiap cluster (bukan dari nomor cluster)
    centers = data.groupby(label_col)[["Income", "Score"]].mean()
    inc_mean, inc_sd = data["Income"].mean(), data["Income"].std()
    sc_mean, sc_sd = data["Score"].mean(), data["Score"].std()

    def tier(value, mean, sd):
        if value > mean + 0.5 * sd:
            return "H"
        if value < mean - 0.5 * sd:
            return "L"
        return "M"

    table = {
        ("H", "H"): "Big Spenders",
        ("H", "L"): "Careful Rich",
        ("L", "H"): "Trend Chasers",
        ("L", "L"): "Savers",
        ("M", "M"): "Steady Middle",
        ("H", "M"): "Comfortable Middle",
        ("M", "H"): "Keen Shoppers",
        ("L", "M"): "Budget Regulars",
        ("M", "L"): "Light Buyers",
    }

    names, colors, styles = {}, {}, {}
    used_colors = set()
    ages = data.groupby(label_col)["Age"].mean()

    base_of = {}
    for cl in centers.index:
        inc, sc = centers.loc[cl, "Income"], centers.loc[cl, "Score"]
        base_of[cl] = table[(tier(inc, inc_mean, inc_sd), tier(sc, sc_mean, sc_sd))]

    # kalau ada beberapa cluster dengan nama dasar sama, dibedain pakai umur
    for base in set(base_of.values()):
        same = sorted([cl for cl in base_of if base_of[cl] == base], key=lambda c: ages[c])
        if len(same) == 1:
            names[same[0]], styles[same[0]] = base, base
        elif len(same) == 2 and base == "Steady Middle":
            names[same[0]], styles[same[0]] = "Young Middle", "Young Middle"
            names[same[1]], styles[same[1]] = "Mature Middle", "Mature Middle"
        else:
            for i, cl in enumerate(same):
                prefix = "Young" if i == 0 else ("Mature" if i == len(same) - 1 else f"Mid-age {i}")
                names[cl], styles[cl] = f"{prefix} {base}", base

    # yang anggotanya paling banyak dapet warna duluan
    order = data[label_col].value_counts().index
    for cl in order:
        color = SEGMENT_STYLE[styles[cl]][1]
        if color in used_colors:
            color = next(c for c in CLUSTER_COLORS if c not in used_colors)
        used_colors.add(color)
        colors[cl] = color

    info = {}
    for cl in names:
        emoji, _, desc, tip = SEGMENT_STYLE[styles[cl]]
        part = data[data[label_col] == cl]
        info[cl] = {
            "name": names[cl],
            "style": styles[cl],
            "emoji": emoji,
            "color": colors[cl],
            "desc": desc,
            "tip": tip,
            "n": len(part),
            "share": len(part) / len(data) * 100,
            "income": centers.loc[cl, "Income"],
            "score": centers.loc[cl, "Score"],
            "age": part["Age"].mean(),
        }
    return info


def segment_card(seg, big=False, delay=0.0):
    fg = text_on(seg["color"])
    st.markdown(
        f"""
        <div class="seg-card{' big' if big else ''}" style="background:{seg['color']};color:{fg};animation-delay:{delay:.2f}s;">
            <div class="seg-emoji">{seg['emoji']}</div>
            <div class="seg-name" style="color:{fg};">{seg['name']}</div>
            <div class="seg-count count-up" style="color:{fg};--num:{seg['n']};"></div>
            <div class="seg-meta" style="color:{fg};font-weight:700;margin-top:0;">customers · {seg['share']:.0f}% of all</div>
            <div class="seg-meta" style="color:{fg};">{seg['desc']}<br>Avg income ${seg['income']:.0f}k · score {seg['score']:.0f} · age {seg['age']:.0f}</div>
            <div class="seg-tip" style="color:{fg};">{seg['tip']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def segment_cards(info):
    items = sorted(info.values(), key=lambda s: -s["n"])
    per_row = 3 if len(items) in (3, 6, 9) else 5
    for start in range(0, len(items), per_row):
        row = items[start:start + per_row]
        cols = st.columns(per_row, gap="small")
        for i, (col, seg) in enumerate(zip(cols, row)):
            with col:
                segment_card(seg, delay=0.08 * (start + i))


def segment_scatter(data, label_col, info, title):
    fig, ax = plt.subplots(figsize=(12, 6))
    for cl, seg in info.items():
        part = data[data[label_col] == cl]
        ax.scatter(part["Income"], part["Score"], s=70, color=seg["color"],
                   alpha=0.85, edgecolor="white", linewidth=0.6, label=seg["name"])
    # geser label yang posisinya dempet (misal Young & Mature Middle) biar gak ketumpuk
    label_pos = {}
    for cl, seg in sorted(info.items(), key=lambda kv: kv[1]["age"]):
        x, y = seg["income"], seg["score"]
        while any(abs(x - px_) < 18 and abs(y - py_) < 7 for px_, py_ in label_pos.values()):
            y += 8
        label_pos[cl] = (x, y)
    for cl, seg in info.items():
        ax.annotate(
            seg["name"],
            label_pos[cl],
            ha="center", va="center", fontsize=11, fontweight="bold",
            color="white" if text_on(seg["color"]) == "#FFFFFF" else PRIMARY_TEXT,
            bbox=dict(boxstyle="round,pad=0.35", fc=seg["color"], ec=PRIMARY_TEXT, lw=1),
        )
    ax.set_xlabel("Annual Income (k$)", fontsize=12)
    ax.set_ylabel("Spending Score (1-100)", fontsize=12)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=PRIMARY_TEXT, pad=14)
    style_chart(ax)
    ax.tick_params(labelsize=11)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def segment_3d(data, label_col, info):
    plot_df = data.copy()
    plot_df["Segment"] = plot_df[label_col].map(lambda c: info[c]["name"])
    color_map = {seg["name"]: seg["color"] for seg in info.values()}
    fig = px.scatter_3d(
        plot_df, x="Age", y="Income", z="Score", color="Segment",
        color_discrete_map=color_map, hover_data=["CustomerID", "Gender"],
        labels={"Income": "Annual Income (k$)", "Score": "Spending Score"},
    )
    fig.update_traces(marker=dict(size=4.5, line=dict(width=0.5, color="white")))
    fig.update_layout(
        height=560, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=CARD_WHITE, font=dict(color=PRIMARY_TEXT),
        legend=dict(orientation="h", y=-0.05),
        scene_camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
    )
    st.plotly_chart(fig, width="stretch")


def kpi_card(emoji, label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-top">
                <span class="metric-emoji">{emoji}</span>
                <span class="metric-label">{label}</span>
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_team(team_members):
    cards = "".join(
        f'''<div class="profile-card" style="flex:1 1 220px;">
            <div class="profile-photo-frame">
                <img class="profile-photo" src="{photo_data_uri(m['photo'])}" alt="{m['name']}">
            </div>
            <div class="profile-name">{m['name']}</div>
            <div class="profile-role">{m['role']}</div>
        </div>'''
        for m in team_members
    )
    st.markdown(
        f"""
        <div class="team-band">
            <div class="team-title">The team behind this dashboard</div>
            <div class="team-sub">Final Project Data Mining dan Visualisasi</div>
            <div style="display:flex;flex-wrap:wrap;gap:24px;justify-content:space-around;padding-bottom:20px;">{cards}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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

    return data.dropna(subset=["Age", "Income", "Score"]).copy()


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

X = df[FEATURES]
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
                    <path d="M3 13L9 8L15 3" stroke="#10231C"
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
            "🏠 Overview",
            "🗂️ Dataset",
            "📊 Visualizations",
            "🧩 Clustering",
            "🔮 Prediction",
        ],
        label_visibility="collapsed",
    )

    menu = menu.split(" ", 1)[1]

    st.markdown("---")
    st.markdown("### Model Settings")

    k = st.slider(
        "Number of Clusters",
        min_value=2,
        max_value=max_clusters,
        value=min(DEFAULT_K, max_clusters),
        help="Applies to K-Means and Agglomerative clustering. "
             "6 is the best k for age, income and spending score.",
    )

    st.toggle("🔊 Sound effects", value=True, key="sound_on")

    st.markdown("---")
    st.markdown(
        """
        <div class="sidebar-footer">
            <div class="sidebar-footer-title">Mall Insights</div>
            <div class="sidebar-footer-text">
                Final Project Data Mining dan Visualisasi,
                Statistika ITS 2026.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["KMeans"] = kmeans.fit_predict(X_scaled)

agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
df["Agglomerative"] = agg.fit_predict(X_scaled)




if menu == "Overview":
    seg_info = name_segments(df, "KMeans")

    # temuan utama: umur pelanggan yang belanjanya tinggi vs sisanya
    high = df["Score"] > 60
    age_high = df.loc[high, "Age"].mean()
    age_rest = df.loc[~high, "Age"].mean()
    finding = (
        f"Customers with a spending score above 60 are "
        f"<span class='hero-mark'>{age_high:.0f} years old on average, "
        f"{age_rest - age_high:.0f} years younger</span> than everyone else."
    )

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-eyebrow">Mall Insights · {len(df)} customers · {k} segments</div>
            <div class="hero-title">🛍️ Who shops at our mall?</div>
            <div class="hero-sub">{finding}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        kpi_card("👥", "Customers", f"<span class='count-up' style='--num:{len(df)}'></span>", "Customers in dataset")
    with col2:
        kpi_card("🎂", "Avg age", f"{df['Age'].mean():.1f}", "Years")
    with col3:
        kpi_card("💰", "Avg income", f"${df['Income'].mean():.1f}k", "Annual income")
    with col4:
        kpi_card("🔥", "Avg spending", f"{df['Score'].mean():.1f}", "Spending score (1-100)")

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        section_header(
            "Where each segment sits",
            "Every dot is one customer. Labels mark the center of each K-Means segment.",
        )
        segment_scatter(df, "KMeans", seg_info, f"K-Means, {k} segments")

    section_header(
        "Meet the segments",
        "Named from each cluster's average income and spending score, "
        "with age telling apart the two middle groups.",
    )
    segment_cards(seg_info)

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([2, 1], gap="large")

    with left:
        with st.container(border=True):
            section_header(
                "Segment summary",
                "Average customer characteristics for each K-Means segment.",
            )

            summary = (
                df.groupby("KMeans")[["Age", "Income", "Score"]]
                .mean()
                .round(2)
                .reset_index()
                .rename(columns={"KMeans": "Cluster"})
            )
            summary.insert(1, "Segment", summary["Cluster"].map(lambda c: seg_info[c]["name"]))
            summary.insert(2, "Customers", summary["Cluster"].map(lambda c: seg_info[c]["n"]))

            st.dataframe(
                summary,
                width="stretch",
                hide_index=True,
                column_config={
                    "Cluster": st.column_config.NumberColumn("Cluster", format="%d"),
                    "Age": st.column_config.NumberColumn("Average Age", format="%.2f"),
                    "Income": st.column_config.NumberColumn("Average Income", format="$%.2fk"),
                    "Score": st.column_config.NumberColumn("Average Spending", format="%.2f"),
                },
            )

    with right:
        with st.container(border=True):
            section_header(
                "Gender mix",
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
                colors=[CORAL, SECONDARY_NAVY],
                wedgeprops={"width": 0.42, "edgecolor": CARD_WHITE},
                textprops={"color": PRIMARY_TEXT, "fontsize": 11, "fontweight": "bold"},
                pctdistance=0.79,
            )
            ax.text(0, 0, f"{len(df):,}\nCustomers", ha="center", va="center",
                    color=PRIMARY_TEXT, fontsize=12, fontweight="bold")
            st.pyplot(fig, width="stretch")
            plt.close(fig)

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
    render_team(team_members)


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
                width="stretch",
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
            width="stretch",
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
            width="stretch",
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
        st.pyplot(fig, width="stretch")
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
                palette=[CORAL, SECONDARY_NAVY],
                s=65,
                alpha=0.86,
                ax=ax,
            )
            ax.set_xlabel("Annual Income (k$)")
            ax.set_ylabel("Spending Score (1-100)")
            style_chart(ax)
            ax.legend(title="Gender", frameon=False)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with col2:
        with st.container(border=True):
            section_header(
                "Correlation Matrix",
                "Review relationships between age, income, and spending.",
            )

            correlation_cmap = LinearSegmentedColormap.from_list(
                "mall_insights",
                ["#3A6FF7", "#FFFFFF", "#FF6B4A"],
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
            st.pyplot(fig, width="stretch")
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
            "Clusters are built from age, annual income and spending score. "
            "This view shows income vs spending.",
        )

        clust_info = name_segments(df, metode)
        segment_scatter(df, metode, clust_info, f"{metode} clustering results")

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        section_header(
            "3D view: age, income and spending",
            "Drag to rotate, scroll to zoom. Click a segment in the legend to hide it.",
        )
        segment_3d(df, metode, clust_info)

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        section_header(
            "Clustering Evaluation",
            "Performance comparison using three clustering metrics.",
        )

        evaluation = calculate_evaluation().round(4)
        st.dataframe(
            evaluation,
            width="stretch",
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
            cluster_summary.insert(
                1, "Segment", cluster_summary["Cluster"].map(lambda c: clust_info[c]["name"])
            )

            st.dataframe(
                cluster_summary,
                width="stretch",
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
                width="stretch",
                hide_index=True,
                height=300,
            )


elif menu == "Prediction":
    render_page_header(
        "Customer Segment Prediction",
        "Predict a customer segment from age, income and spending score using the K-Means model.",
        "Prediction Workspace",
    )

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        with st.container(border=True):
            section_header(
                "Customer Information",
                "Enter age, annual income and spending score to generate a prediction.",
            )

            age = st.number_input(
                "Age",
                min_value=15,
                max_value=80,
                value=30,
                step=1,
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
                width="stretch",
            )

    with col2:
        with st.container(border=True):
            section_header(
                "Prediction Result",
                "The assigned cluster and representative customer profile.",
            )

            if predict_button:
                new_customer = pd.DataFrame(
                    [[age, income, score]],
                    columns=FEATURES,
                )
                new_customer_scaled = scaler.transform(new_customer)
                result = kmeans.predict(new_customer_scaled)[0]
                cluster_data = df[df["KMeans"] == result]

                seg_info = name_segments(df, "KMeans")
                st.markdown(
                    f"<p style='font-weight:600;margin-bottom:8px;'>This customer belongs to cluster {result}:</p>",
                    unsafe_allow_html=True,
                )
                segment_card(seg_info[result], big=True)

                # efek suara + animasi sesuai segmen
                play_sound(SEGMENT_SOUND.get(seg_info[result]["style"], [523, 659, 784]))
                if seg_info[result]["style"] == "Big Spenders":
                    st.balloons()
                else:
                    st.toast(f"{seg_info[result]['emoji']} {seg_info[result]['name']}!")

                st.progress(
                    score / 100,
                    text=f"Spending score position: {score}/100",
                )

            else:
                st.markdown(
                    """
                    <div class="ready-card">
                        <div class="ready-title">Ready for prediction</div>
                        <div class="ready-text">
                            Enter age, annual income and spending score, then press
                            Predict Segment to see which segment this customer joins.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


render_footer()
