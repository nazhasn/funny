# =====================================================================
# Marketing AI Arena - Executive Dashboard (Streamlit app)
# Dark executive theme | bold accents | clean 2D charts | AI simulator
# =====================================================================

# ---- PART 1: Import the toolkits ------------------------------------
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---- PART 2: Page settings, colors and styling ----------------------
st.set_page_config(
    page_title="Marketing AI Arena | Executive Insights",
    page_icon=":bar_chart:",
    layout="wide",
)

# Design rules used here (from dashboard design guidance):
#  - softened dark background and off-white text (no pure black / white)
#  - KPIs first, then key takeaways, then supporting charts
#  - one bold highlight color for the winner, muted tones for the rest
#  - ranked bars for category comparisons, heatmaps for two dimensions
CYAN = "#22d3ee"
PINK = "#f472b6"
VIOLET = "#a78bfa"
LIME = "#a3e635"
AMBER = "#fbbf24"
ORANGE = "#fb923c"
BLUE = "#60a5fa"
SLATE = "#475569"     # muted color for the non-highlighted bars
PALETTE = [CYAN, PINK, VIOLET, LIME, AMBER, ORANGE, BLUE, "#34d399"]

TEXT = "#e5e7eb"      # softened white
MUTED = "#94a3b8"
GRID = "rgba(148,163,184,0.14)"

# Heatmap scale: deep indigo -> violet -> pink -> orange
HEAT = [[0.0, "#1e1b4b"], [0.35, "#6d28d9"], [0.7, "#db2777"], [1.0, "#f97316"]]

st.markdown("""
<style>
.stApp {
  background:
    radial-gradient(1100px 520px at 5% -8%, rgba(99,102,241,0.22), transparent 60%),
    radial-gradient(900px 480px at 100% 0%, rgba(236,72,153,0.14), transparent 55%),
    #0a101e;
}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1450px;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0c1428 0%, #181442 100%);
  border-right: 1px solid rgba(167,139,250,0.22);
}
[data-testid="stSidebar"] h1 {
  background: linear-gradient(90deg, #22d3ee, #a78bfa, #f472b6);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; font-weight: 800;
}
[data-testid="stSidebar"] h3 {color: #fbbf24 !important;}

/* ---------- banner ---------- */
.banner {
  background: linear-gradient(120deg, rgba(30,27,75,0.92), rgba(15,23,42,0.92));
  border: 1px solid rgba(167,139,250,0.30);
  border-radius: 18px; padding: 24px 30px; margin-bottom: 20px;
  box-shadow: 0 14px 40px rgba(79,70,229,0.22);
}
.banner h1 {
  margin: 0; padding: 0; font-size: 2rem; font-weight: 800; letter-spacing: -0.02em;
  background: linear-gradient(90deg, #22d3ee 0%, #a78bfa 50%, #f472b6 100%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent;
}
.banner p {color: #cbd5e1 !important; margin: 8px 0 0 0; font-size: 1rem;}

/* ---------- KPI cards ---------- */
.kpi {
  position: relative; border-radius: 16px; padding: 18px 20px; min-height: 118px;
  background: linear-gradient(150deg, rgba(30,41,59,0.92), rgba(15,23,42,0.92));
  border: 1px solid rgba(255,255,255,0.07);
  box-shadow: 0 10px 26px rgba(0,0,0,0.40), 0 18px 40px -16px var(--glow);
  transition: transform .25s ease, box-shadow .25s ease;
}
.kpi::before {
  content: ""; position: absolute; left: 0; right: 0; top: 0; height: 4px;
  border-radius: 16px 16px 0 0; background: var(--accent);
}
.kpi:hover {transform: translateY(-5px);
  box-shadow: 0 14px 30px rgba(0,0,0,0.5), 0 26px 50px -14px var(--glow);}
.kpi-label {color: #94a3b8 !important; font-size: 0.76rem; font-weight: 700;
  letter-spacing: 0.09em; text-transform: uppercase;}
.kpi-value {color: var(--accent) !important; font-size: 2rem; font-weight: 800;
  margin-top: 6px; line-height: 1.1;}
.kpi-sub {color: #64748b !important; font-size: 0.78rem; margin-top: 6px;}

/* ---------- section headings ---------- */
.sec {display: flex; align-items: center; gap: 12px; margin: 28px 0 4px 0;}
.sec-bar {width: 6px; height: 26px; border-radius: 4px; background: var(--accent);}
.sec-title {font-size: 1.3rem; font-weight: 800; color: var(--accent);
  letter-spacing: -0.01em;}
.sec-desc {color: #94a3b8; font-size: 0.9rem; margin: 0 0 12px 18px;}

/* ---------- takeaway cards ---------- */
.insight {
  border-radius: 14px; padding: 16px 20px;
  background: linear-gradient(150deg, rgba(30,41,59,0.85), rgba(15,23,42,0.85));
  border: 1px solid rgba(255,255,255,0.06); border-left: 5px solid var(--accent);
  box-shadow: 0 10px 24px rgba(0,0,0,0.35);
}
.insight-k {color: #94a3b8; font-size: 0.76rem; font-weight: 700;
  letter-spacing: 0.08em; text-transform: uppercase;}
.insight-v {color: var(--accent); font-size: 1.5rem; font-weight: 800; margin-top: 4px;}
.insight-s {color: #cbd5e1; font-size: 0.9rem; margin-top: 4px;}

/* ---------- result badge ---------- */
.badge {display: inline-block; padding: 9px 20px; border-radius: 999px;
  font-weight: 800; letter-spacing: 0.05em; color: #0a101e;
  background: var(--accent); box-shadow: 0 0 22px var(--glow);}

/* ---------- chart panels ---------- */
div[data-testid="stPlotlyChart"] {
  background: linear-gradient(160deg, rgba(30,41,59,0.50), rgba(15,23,42,0.50));
  border: 1px solid rgba(148,163,184,0.16);
  border-radius: 16px; padding: 8px;
  box-shadow: 0 12px 32px rgba(0,0,0,0.35);
}

/* ---------- tabs and buttons ---------- */
button[data-baseweb="tab"] {font-weight: 700; font-size: 1rem;}
button[data-baseweb="tab"][aria-selected="true"] {color: #22d3ee !important;}
div[data-baseweb="tab-highlight"] {background-color: #22d3ee !important; height: 3px;}
.stDownloadButton button {
  background: linear-gradient(90deg, #6366f1, #ec4899); color: white; border: 0;
  border-radius: 12px; font-weight: 700; padding: 0.55rem 1.2rem;
  box-shadow: 0 8px 22px rgba(236,72,153,0.30);
}
.stDownloadButton button:hover {filter: brightness(1.12); color: white;}
hr {border-color: rgba(148,163,184,0.2) !important;}
</style>
""", unsafe_allow_html=True)


def banner(title, subtitle):
    # Glowing header strip at the top of every page
    st.markdown(
        f'<div class="banner"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True)


def section(title, color=CYAN, desc=""):
    # Colored heading with a one-line description for context
    html = (f'<div class="sec" style="--accent:{color};">'
            f'<div class="sec-bar"></div><div class="sec-title">{title}</div>'
            f'</div>')
    if desc:
        html += f'<div class="sec-desc">{desc}</div>'
    st.markdown(html, unsafe_allow_html=True)


def kpi_card(column, label, value, color, sub=""):
    column.markdown(
        f'<div class="kpi" style="--accent:{color}; --glow:{color}55;">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True)


def insight_card(column, label, value, text, color):
    column.markdown(
        f'<div class="insight" style="--accent:{color};">'
        f'<div class="insight-k">{label}</div>'
        f'<div class="insight-v">{value}</div>'
        f'<div class="insight-s">{text}</div></div>',
        unsafe_allow_html=True)


def tidy(fig, accent=CYAN, percent=False, legend=False, height=380):
    # Same dark, clean look for every chart
    fig.update_layout(
        showlegend=legend,
        height=height,
        margin=dict(l=16, r=24, t=64, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE,
        font=dict(color=TEXT, size=13),
        title=dict(font=dict(color=accent, size=18), x=0.02, xanchor="left"),
        legend=dict(font=dict(color=TEXT), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#0f172a", font=dict(color="#ffffff"),
                        bordercolor=accent),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID,
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID,
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    if percent:
        fig.update_layout(yaxis_tickformat=".0%")
    return fig


def ranked_bar(df, category, value, title, accent, fmt, label):
    # Horizontal bars sorted best-to-worst. The best bar is bold,
    # the rest are muted so the winner is obvious at a glance.
    d = df.sort_values(value, ascending=True)
    best = d[value].max()
    colors = [accent if v == best else SLATE for v in d[value]]
    fig = go.Figure(go.Bar(
        x=d[value], y=d[category], orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=d[value], texttemplate="%{text:" + fmt + "}",
        textposition="outside", cliponaxis=False,
        textfont=dict(color=accent, size=14),
        hovertemplate="%{y}<br>" + label + ": %{x:" + fmt + "}<extra></extra>"))
    fig.update_layout(title_text=title, bargap=0.38)
    fig.update_xaxes(showgrid=True, tickformat=fmt if "%" in fmt else None,
                     range=[0, best * 1.22])
    fig.update_yaxes(showgrid=False)
    return fig


def fmt_money(x):
    return f"${x:,.0f}"


# ---- PART 3: Load the data and train the model ----------------------
@st.cache_data
def load_data():
    # Reads data.csv, which must sit next to app.py in GitHub
    return pd.read_csv("data.csv")


@st.cache_resource
def train_model(data):
    # Random forest that estimates the chance of a conversion.
    # Trained on ALL rows because the app only needs estimates.
    features = ["age", "channel", "campaign_type", "device", "region",
                "budget", "discount", "previous_purchases"]
    X = data[features]
    y = data["conversion"]
    categorical = ["channel", "campaign_type", "device", "region"]
    numerical = ["age", "budget", "discount", "previous_purchases"]
    preprocess = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numerical", "passthrough", numerical),
    ])
    pipeline = Pipeline([
        ("prep", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=120, max_depth=10, random_state=42,
            class_weight="balanced_subsample")),
    ])
    pipeline.fit(X, y)
    return pipeline


try:
    data = load_data()
except Exception:
    st.error("Could not find data.csv. Please place data.csv in the same "
             "GitHub repository folder as app.py.")
    st.stop()

required_cols = ["age", "channel", "campaign_type", "device", "region",
                 "budget", "discount", "previous_purchases",
                 "conversion", "revenue"]
missing = [c for c in required_cols if c not in data.columns]
if missing:
    st.error("The data.csv file is missing these required columns: "
             + ", ".join(missing))
    st.stop()

model = train_model(data)

# ---- PART 4: Sidebar (navigation and filters) -----------------------
st.sidebar.title("Marketing AI Arena")
st.sidebar.caption("Executive campaign intelligence")
page = st.sidebar.radio(
    "Navigate",
    ["Executive Overview", "Performance Analytics", "AI Campaign Simulator"],
)
st.sidebar.divider()
st.sidebar.subheader("Analysis Filters")
all_channels = sorted(data["channel"].unique())
all_regions = sorted(data["region"].unique())
all_campaigns = sorted(data["campaign_type"].unique())
channels = st.sidebar.multiselect("Channel", all_channels,
                                  default=all_channels)
regions = st.sidebar.multiselect("Region", all_regions,
                                 default=all_regions)
campaigns = st.sidebar.multiselect("Campaign type", all_campaigns,
                                   default=all_campaigns)

# Keep only the rows that match ALL three filters
filtered = data[
    data["channel"].isin(channels)
    & data["region"].isin(regions)
    & data["campaign_type"].isin(campaigns)
]

# ---- PART 5: Page 1 - Executive Overview ----------------------------
if page == "Executive Overview":
    banner("Executive Marketing Performance",
           "A decision-oriented view of campaign outcomes, customer "
           "behavior, and revenue.")
    if filtered.empty:
        st.warning("Your filters currently select no records. "
                   "Adjust the sidebar filters.")
        st.stop()

    # ---- numbers used on this page ----
    total_records = len(filtered)
    conversions = int(filtered["conversion"].sum())
    conv_rate = filtered["conversion"].mean()
    revenue = filtered["revenue"].sum()
    budget_total = filtered["budget"].sum()
    cost_per_conversion = (budget_total / conversions
                           if conversions else None)

    channel_summary = filtered.groupby("channel", as_index=False).agg(
        records=("conversion", "size"),
        conversions=("conversion", "sum"),
        revenue=("revenue", "sum"),
    )
    channel_summary["conversion_rate"] = (
        channel_summary["conversions"] / channel_summary["records"])
    campaign_summary = filtered.groupby("campaign_type", as_index=False).agg(
        revenue=("revenue", "sum"),
        conversions=("conversion", "sum"),
        records=("conversion", "size"),
    )
    region_summary = filtered.groupby("region", as_index=False).agg(
        conversion_rate=("conversion", "mean"),
        revenue=("revenue", "sum"),
    )

    # ---- 1. KPI row ----
    k1, k2, k3, k4, k5 = st.columns(5)
    kpi_card(k1, "Audience", f"{total_records:,}", CYAN, "Total records")
    kpi_card(k2, "Conversions", f"{conversions:,}", LIME, "Customers won")
    kpi_card(k3, "Conversion Rate", f"{conv_rate:.1%}", VIOLET,
             "Conversions / audience")
    kpi_card(k4, "Revenue", fmt_money(revenue), AMBER, "Total revenue")
    kpi_card(k5, "Budget per Conversion*",
             fmt_money(cost_per_conversion)
             if cost_per_conversion is not None else "N/A", PINK,
             "Spend efficiency")
    st.caption("*Total budget divided by total conversions in the current "
               "selection.")

    # ---- 2. Key takeaways ----
    top_channel_row = channel_summary.sort_values(
        "conversion_rate", ascending=False).iloc[0]
    top_campaign_row = campaign_summary.sort_values(
        "revenue", ascending=False).iloc[0]
    top_region_row = region_summary.sort_values(
        "conversion_rate", ascending=False).iloc[0]
    section("Key Takeaways", AMBER, "The leaders in the current selection.")
    i1, i2, i3 = st.columns(3)
    insight_card(i1, "Top converting channel", top_channel_row["channel"],
                 f"{top_channel_row['conversion_rate']:.1%} conversion rate",
                 CYAN)
    insight_card(i2, "Top revenue campaign", top_campaign_row["campaign_type"],
                 f"{fmt_money(top_campaign_row['revenue'])} in revenue",
                 AMBER)
    insight_card(i3, "Top converting region", top_region_row["region"],
                 f"{top_region_row['conversion_rate']:.1%} conversion rate",
                 LIME)

    # ---- 3. Channel and campaign ----
    section("Channel and Campaign Performance", CYAN,
            "Bars are ranked best to worst; the leader is highlighted.")
    left, right = st.columns(2)
    with left:
        fig = ranked_bar(channel_summary, "channel", "conversion_rate",
                         "Conversion Rate by Channel", CYAN, ".1%",
                         "Conversion rate")
        st.plotly_chart(tidy(fig, CYAN), width="stretch")
    with right:
        fig = ranked_bar(campaign_summary, "campaign_type", "revenue",
                         "Revenue by Campaign", AMBER, "$.3s", "Revenue")
        st.plotly_chart(tidy(fig, AMBER), width="stretch")

    # ---- 4. Region x channel heatmap and device mix ----
    section("Where Conversion Is Strongest", PINK,
            "Brighter cells convert better; the donut shows who the "
            "audience is.")
    big, small = st.columns([1.5, 1])
    with big:
        grid = filtered.pivot_table(
            index="region", columns="channel", values="conversion",
            aggfunc="mean", observed=False)
        fig = px.imshow(grid, text_auto=".1%", aspect="auto",
                        color_continuous_scale=HEAT,
                        title="Conversion Rate: Region x Channel")
        fig.update_traces(textfont=dict(color="#ffffff", size=14),
                          xgap=3, ygap=3)
        fig.update_coloraxes(colorbar=dict(
            tickformat=".0%", tickfont=dict(color=MUTED), thickness=12))
        fig.update_xaxes(side="bottom", showgrid=False)
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(tidy(fig, PINK, height=420), width="stretch")
    with small:
        device_summary = filtered.groupby("device", as_index=False).agg(
            conversions=("conversion", "sum"),
            records=("conversion", "size"),
        )
        fig = px.pie(device_summary, names="device", values="records",
                     hole=0.62, title="Audience Mix by Device",
                     color_discrete_sequence=[CYAN, PINK, AMBER, LIME])
        fig.update_traces(
            textinfo="percent+label", textfont=dict(size=14, color="#0a101e"),
            marker=dict(line=dict(color="#0a101e", width=4)))
        fig.add_annotation(
            text=f"<b>{total_records:,}</b><br>records", showarrow=False,
            font=dict(size=20, color=TEXT))
        st.plotly_chart(tidy(fig, VIOLET, legend=True, height=420),
                        width="stretch")

    # ---- 5. Regions ----
    section("Regional Performance", LIME,
            "Conversion efficiency next to revenue contribution.")
    r1, r2 = st.columns(2)
    with r1:
        fig = ranked_bar(region_summary, "region", "conversion_rate",
                         "Conversion Rate by Region", LIME, ".1%",
                         "Conversion rate")
        st.plotly_chart(tidy(fig, LIME), width="stretch")
    with r2:
        fig = ranked_bar(region_summary, "region", "revenue",
                         "Revenue by Region", ORANGE, "$.3s", "Revenue")
        st.plotly_chart(tidy(fig, ORANGE), width="stretch")

    st.download_button("Download filtered data",
                       filtered.to_csv(index=False).encode("utf-8"),
                       "marketing_filtered.csv", "text/csv")

# ---- PART 6: Page 2 - Performance Analytics -------------------------
elif page == "Performance Analytics":
    banner("Performance Analytics",
           "Explore segments and compare campaign outcomes across the "
           "selected data.")
    if filtered.empty:
        st.warning("Your filters currently select no records. "
                   "Adjust the sidebar filters.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(
        ["Segment Comparisons", "Budget & Discount", "Data Explorer"])

    with tab1:
        section("Channels and Age Groups", CYAN,
                "Bubble size shows revenue; position shows scale and "
                "conversion rate.")
        a, b = st.columns(2)
        with a:
            group = filtered.groupby("channel", as_index=False).agg(
                records=("conversion", "size"),
                conversions=("conversion", "sum"),
                revenue=("revenue", "sum"),
            )
            group["conversion_rate"] = group["conversions"] / group["records"]
            fig = px.scatter(group, x="records", y="conversion_rate",
                             size="revenue", color="channel",
                             hover_name="channel", size_max=55,
                             color_discrete_sequence=PALETTE,
                             title="Channel: Scale vs Conversion Rate",
                             labels={"records": "Number of records",
                                     "conversion_rate": "Conversion rate",
                                     "revenue": "Revenue"})
            fig.update_traces(marker=dict(
                line=dict(color="rgba(255,255,255,0.6)", width=2),
                opacity=0.9))
            st.plotly_chart(tidy(fig, CYAN, percent=True, legend=True,
                                 height=420), width="stretch")
        with b:
            age_group = pd.cut(
                filtered["age"], bins=[0, 25, 35, 45, 55, 100],
                labels=["18-25", "26-35", "36-45", "46-55", "56+"])
            age_summary = (filtered.assign(age_group=age_group)
                           .groupby("age_group", observed=False,
                                    as_index=False)
                           .agg(conversion_rate=("conversion", "mean"),
                                records=("conversion", "size")))
            best = age_summary["conversion_rate"].max()
            fig = go.Figure(go.Bar(
                x=age_summary["age_group"].astype(str),
                y=age_summary["conversion_rate"],
                marker=dict(color=[PINK if v == best else SLATE
                                   for v in age_summary["conversion_rate"]]),
                text=age_summary["conversion_rate"],
                texttemplate="%{text:.1%}", textposition="outside",
                cliponaxis=False, textfont=dict(color=PINK, size=14),
                hovertemplate="%{x}<br>Conversion rate: %{y:.1%}"
                              "<extra></extra>"))
            fig.update_layout(title_text="Conversion Rate by Age Group",
                              bargap=0.35,
                              yaxis_range=[0, best * 1.2 if best else 1])
            fig.update_xaxes(showgrid=False)
            st.plotly_chart(tidy(fig, PINK, percent=True, height=420),
                            width="stretch")

        section("Campaign type x Channel", VIOLET,
                "Which campaign and channel pairings convert best.")
        pivot = filtered.pivot_table(
            index="campaign_type", columns="channel", values="conversion",
            aggfunc="mean", observed=False)
        fig = px.imshow(pivot, text_auto=".1%", aspect="auto",
                        color_continuous_scale=HEAT,
                        title="Conversion-rate matrix")
        fig.update_traces(textfont=dict(color="#ffffff", size=14),
                          xgap=3, ygap=3)
        fig.update_coloraxes(colorbar=dict(
            tickformat=".0%", tickfont=dict(color=MUTED), thickness=12))
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(tidy(fig, VIOLET, height=440), width="stretch")

        section("Where the Revenue Comes From", AMBER,
                "Larger blocks contribute more revenue.")
        rev_mix = filtered.groupby(["campaign_type", "channel"],
                                   as_index=False)["revenue"].sum()
        rev_mix = rev_mix[rev_mix["revenue"] > 0]
        if not rev_mix.empty:
            fig = px.treemap(rev_mix, path=["campaign_type", "channel"],
                             values="revenue",
                             color_discrete_sequence=PALETTE,
                             title="Revenue Mix: Campaign > Channel")
            fig.update_traces(
                marker=dict(line=dict(color="#0a101e", width=3)),
                textfont=dict(size=15, color="#0a101e"),
                texttemplate="<b>%{label}</b><br>%{value:$,.0f}")
            st.plotly_chart(tidy(fig, AMBER, height=520), width="stretch")

    with tab2:
        section("Budget and Discount", CYAN,
                "How conversion changes as spend and discount change.")
        a, b = st.columns(2)
        with a:
            bands = pd.qcut(filtered["budget"], 5, duplicates="drop")
            labels = [f"${iv.left:,.0f} - ${iv.right:,.0f}"
                      for iv in bands.cat.categories]
            band_df = (filtered.assign(band=bands)
                       .groupby("band", observed=False, as_index=False)
                       .agg(conversion_rate=("conversion", "mean")))
            band_df["band"] = labels
            best = band_df["conversion_rate"].max()
            fig = go.Figure(go.Bar(
                x=band_df["band"], y=band_df["conversion_rate"],
                marker=dict(color=[CYAN if v == best else SLATE
                                   for v in band_df["conversion_rate"]]),
                text=band_df["conversion_rate"], texttemplate="%{text:.1%}",
                textposition="outside", cliponaxis=False,
                textfont=dict(color=CYAN, size=14),
                hovertemplate="Budget %{x}<br>Conversion rate: %{y:.1%}"
                              "<extra></extra>"))
            fig.update_layout(title_text="Conversion Rate by Budget Band",
                              bargap=0.35,
                              yaxis_range=[0, best * 1.2 if best else 1])
            fig.update_xaxes(showgrid=False, title_text="Budget band")
            st.plotly_chart(tidy(fig, CYAN, percent=True, height=400),
                            width="stretch")
        with b:
            disc = filtered.groupby("discount", as_index=False).agg(
                conversion_rate=("conversion", "mean"),
                records=("conversion", "size"),
            )
            fig = px.line(disc, x="discount", y="conversion_rate",
                          markers=True, title="Conversion Rate by Discount",
                          labels={"discount": "Discount",
                                  "conversion_rate": "Conversion rate"})
            fig.update_traces(
                line=dict(color=PINK, width=4, shape="spline"),
                marker=dict(size=11, color=AMBER,
                            line=dict(color="#0a101e", width=2)),
                fill="tozeroy", fillcolor="rgba(244,114,182,0.16)")
            st.plotly_chart(tidy(fig, PINK, percent=True, height=400),
                            width="stretch")

        section("Budget x Discount", VIOLET,
                "Average conversion rate for each budget and discount "
                "combination.")
        fig = px.density_heatmap(
            filtered, x="budget", y="discount", z="conversion",
            histfunc="avg", nbinsx=12, nbinsy=10,
            color_continuous_scale=HEAT,
            title="Conversion Rate: Budget x Discount",
            labels={"budget": "Budget", "discount": "Discount",
                    "conversion": "Conversion rate"})
        fig.update_coloraxes(colorbar=dict(
            tickformat=".0%", tickfont=dict(color=MUTED), thickness=12))
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(tidy(fig, VIOLET, height=460), width="stretch")
        st.caption("Charts describe associations in the data. They do not "
                   "prove that budget or discount caused the outcomes.")

    with tab3:
        st.dataframe(filtered.head(1000), width="stretch")
        st.caption("Showing up to 1,000 rows to keep the browser responsive.")
        st.download_button("Download filtered data",
                           filtered.to_csv(index=False).encode("utf-8"),
                           "marketing_filtered.csv", "text/csv")

# ---- PART 7: Page 3 - AI Campaign Simulator -------------------------
else:
    banner("AI Campaign Simulator",
           "Enter a campaign and customer profile to estimate its "
           "conversion probability with the trained model.")

    section("Build Your Scenario", CYAN,
            "Adjust the inputs; the estimate updates instantly.")
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider("Customer age", 18, 75, 35)
        channel = st.selectbox("Marketing channel", all_channels)
        campaign_type = st.selectbox("Campaign type", all_campaigns)
    with col2:
        device = st.selectbox("Device", sorted(data["device"].unique()))
        region = st.selectbox("Region", all_regions)
        budget = st.slider("Campaign budget (per record)",
                           float(data["budget"].min()),
                           float(data["budget"].max()),
                           float(data["budget"].median()))
    with col3:
        discount = st.slider("Discount (%)",
                             int(data["discount"].min()),
                             int(data["discount"].max()),
                             int(data["discount"].median()))
        previous_purchases = st.slider(
            "Previous purchases",
            int(data["previous_purchases"].min()),
            int(data["previous_purchases"].max()),
            int(data["previous_purchases"].median()))

    # Put the chosen values into a one-row table, in the same column
    # layout the model was trained on
    inputs = pd.DataFrame([{
        "age": age,
        "channel": channel,
        "campaign_type": campaign_type,
        "device": device,
        "region": region,
        "budget": budget,
        "discount": discount,
        "previous_purchases": previous_purchases,
    }])
    probability = float(model.predict_proba(inputs)[0, 1])

    if probability >= 0.70:
        tone, tone_color, tone_text = "HIGH", LIME, "High estimated probability"
    elif probability >= 0.40:
        tone, tone_color, tone_text = "MODERATE", AMBER, \
            "Moderate estimated probability"
    else:
        tone, tone_color, tone_text = "LOWER", "#fb7185", \
            "Lower estimated probability"

    section("Model Estimate", PINK,
            "The gauge shows your scenario; the curve shows how the "
            "discount would change it.")
    m1, m2 = st.columns([1, 1.4])
    with m1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f",
                    "font": {"color": tone_color, "size": 54}},
            title={"text": "Estimated conversion probability",
                   "font": {"color": TEXT, "size": 16}},
            gauge={"axis": {"range": [0, 100], "tickcolor": MUTED,
                            "tickfont": {"color": MUTED}},
                   "bar": {"color": tone_color, "thickness": 0.35},
                   "bgcolor": "rgba(0,0,0,0)",
                   "borderwidth": 0,
                   "steps": [
                       {"range": [0, 40], "color": "rgba(251,113,133,0.25)"},
                       {"range": [40, 70], "color": "rgba(251,191,36,0.25)"},
                       {"range": [70, 100], "color": "rgba(163,230,53,0.25)"}],
                   "threshold": {"line": {"color": "#ffffff", "width": 4},
                                 "thickness": 0.8,
                                 "value": probability * 100}}))
        gauge.update_layout(height=340, margin=dict(l=30, r=30, t=80, b=10),
                            paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color=TEXT))
        st.plotly_chart(gauge, width="stretch")
        st.markdown(
            f'<div style="text-align:center;">'
            f'<span class="badge" style="--accent:{tone_color}; '
            f'--glow:{tone_color}88;">{tone}</span>'
            f'<div style="color:#cbd5e1; margin-top:10px;">{tone_text}</div>'
            f'</div>', unsafe_allow_html=True)
    with m2:
        # What-if curve: vary only the discount, keep everything else
        lo, hi = int(data["discount"].min()), int(data["discount"].max())
        sweep_values = np.unique(np.linspace(lo, hi, 15).astype(int))
        sweep = inputs.loc[inputs.index.repeat(len(sweep_values))].copy()
        sweep["discount"] = sweep_values
        sweep["probability"] = model.predict_proba(sweep)[:, 1]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sweep["discount"], y=sweep["probability"], mode="lines+markers",
            line=dict(color=CYAN, width=4, shape="spline"),
            marker=dict(size=9, color=PINK,
                        line=dict(color="#0a101e", width=2)),
            fill="tozeroy", fillcolor="rgba(34,211,238,0.14)",
            name="Probability",
            hovertemplate="Discount %{x}%<br>Probability %{y:.1%}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=[discount], y=[probability], mode="markers",
            marker=dict(size=18, color=AMBER, symbol="diamond",
                        line=dict(color="#ffffff", width=2)),
            name="Your scenario",
            hovertemplate="Your scenario<br>%{y:.1%}<extra></extra>"))
        fig.update_layout(title_text="What-if: Probability vs Discount",
                          xaxis_title="Discount (%)",
                          yaxis_title="Conversion probability")
        st.plotly_chart(tidy(fig, CYAN, percent=True, legend=True,
                             height=420), width="stretch")

    section("Scenario Profile", VIOLET)
    st.dataframe(inputs, width="stretch", hide_index=True)
    st.caption("This probability is a model estimate based on past campaign "
               "data. It is not a guarantee, a causal effect, or a "
               "validated market forecast.")

    with st.expander("How to use the simulator"):
        st.markdown(
            "1. Change one input at a time and note the estimate.\n"
            "2. Keep the first scenario as a baseline.\n"
            "3. Change another input and compare.\n"
            "4. Changing several inputs together makes it harder to "
            "interpret which change drove the difference."
        )

