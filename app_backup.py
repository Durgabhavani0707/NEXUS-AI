
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# =====================================================
# NEXUS AI | ENTERPRISE MANUFACTURING CONTROL TOWER
# =====================================================

st.set_page_config(
    page_title="NEXUS AI | Smart Manufacturing",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- PREMIUM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #07111F;
    color: #EDF4FF;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #0B1929;
    border-right: 1px solid #20364F;
}

[data-testid="stSidebar"] * {
    color: #E5F0FF;
}

.block-container {
    max-width: 1600px;
    padding-top: 1.5rem;
}

.hero {
    background: linear-gradient(115deg,#153650,#10243B,#0C1B2C);
    border: 1px solid #31516C;
    border-radius: 18px;
    padding: 26px;
    margin-bottom: 24px;
}

.hero-label {
    color: #42D6E8;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero-title {
    color: white;
    font-size: 32px;
    font-weight: 800;
    margin-top: 8px;
}

.hero-sub {
    color: #A8BCD2;
    font-size: 13px;
}

.kpi {
    background: linear-gradient(145deg,#142A40,#0F1F32);
    border: 1px solid #2B455E;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
}

.kpi-label {
    color: #94AAC1;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.kpi-value {
    color: #42D6E8;
    font-size: 30px;
    font-weight: 800;
    margin-top: 12px;
}

.kpi-foot {
    color: #8DA6C0;
    font-size: 11px;
    margin-top: 5px;
}

.panel {
    background: #101F32;
    border: 1px solid #263D55;
    border-radius: 15px;
    padding: 18px;
}

.panel-title {
    color: #F2F7FF;
    font-size: 17px;
    font-weight: 800;
    margin-bottom: 12px;
}

.stButton button {
    background: linear-gradient(90deg,#16A6B8,#20C7A1);
    color: #061521;
    border: none;
    border-radius: 9px;
    font-weight: 800;
    min-height: 40px;
}

.stButton button:hover {
    background: #55E0D0;
    color: #061521;
}

div[data-testid="stMetric"] {
    background: #142A40;
    border: 1px solid #2C455E;
    padding: 14px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #A5B9CF;
}

div[data-testid="stMetricValue"] {
    color: #F5FAFF;
}

div[data-baseweb="select"] > div,
.stTextInput input,
.stTextArea textarea {
    background: #0C1B2B !important;
    color: white !important;
    border-color: #304A64 !important;
}

hr {
    border-color: #263D55;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SAMPLE DATA ----------------

def generate_data():

    rng = np.random.default_rng(42)

    machines = ["M-001", "M-002", "M-003",
                "M-004", "M-005", "M-006"]

    rows = []

    for machine in machines:

        for hour in range(72):

            timestamp = datetime.now() - timedelta(
                hours=71-hour
            )

            temperature = rng.normal(75, 9)
            vibration = rng.normal(3.2, 1.1)
            downtime = max(0, rng.normal(4, 3))
            defect = max(0, rng.normal(2.5, 1.2))
            inventory = rng.uniform(15, 100)
            workforce = rng.uniform(65, 100)
            demand = rng.uniform(45, 100)

            # Create a few deliberately stressed assets
            if machine == "M-002":
                temperature += hour * 0.08
                vibration += hour * 0.012

            if machine == "M-004":
                temperature += 10
                vibration += 1.8
                inventory -= 15

            rows.append([
                timestamp,
                machine,
                temperature,
                vibration,
                downtime,
                defect,
                inventory,
                workforce,
                demand
            ])

    return pd.DataFrame(rows, columns=[
        "timestamp",
        "machine_id",
        "machine_temp",
        "vibration",
        "downtime",
        "defect_rate",
        "inventory",
        "workforce",
        "demand_pressure"
    ])


# ---------------- DATA PROCESSING ----------------

def process_data(df):

    df = df.copy()

    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]

    required = [
        "machine_id",
        "machine_temp",
        "vibration",
        "downtime",
        "defect_rate",
        "inventory",
        "workforce",
        "demand_pressure"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        st.error("Missing CSV columns: " + ", ".join(missing))
        st.stop()

    if "timestamp" not in df.columns:
        df["timestamp"] = pd.date_range(
            end=datetime.now(),
            periods=len(df),
            freq="h"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    for col in required[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required + ["timestamp"])

    if df.empty:
        st.error("No valid records in dataset.")
        st.stop()

    def scale(series, low, high):
        return ((series-low)/(high-low)).clip(0,1)

    df["risk_score"] = 100 * (
        .22 * scale(df["machine_temp"],65,100)
        + .20 * scale(df["vibration"],1.5,7)
        + .18 * scale(df["downtime"],0,15)
        + .15 * scale(df["defect_rate"],0,8)
        + .12 * (1-scale(df["inventory"],10,100))
        + .06 * (1-scale(df["workforce"],50,100))
        + .07 * scale(df["demand_pressure"],40,100)
    )

    df["status"] = np.select(
        [
            df["risk_score"] >= 70,
            df["risk_score"] >= 45
        ],
        ["CRITICAL","WARNING"],
        default="NORMAL"
    )

    return df


# ---------------- REUSABLE UI ----------------

def metric_card(label, value, note, color="#42D6E8"):

    st.markdown(f"""
    <div class="kpi">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="color:{color}">
            {value}
        </div>
        <div class="kpi-foot">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def style_chart(fig, height=320):

    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#B8C9DC"),
        margin=dict(l=10,r=10,t=25,b=10),
        xaxis=dict(gridcolor="#25394F"),
        yaxis=dict(gridcolor="#25394F"),
        legend=dict(orientation="h",y=1.12)
    )

    return fig


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# ⚙️ NEXUS AI")

    st.caption("SMART MANUFACTURING INTELLIGENCE")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Executive Dashboard",
            "Plant Analytics",
            "Machine Intelligence",
            "Alert Centre",
            "Data Management"
        ]
    )

    st.divider()

    st.markdown("### DATA SOURCE")

    uploaded = st.file_uploader(
        "Upload manufacturing CSV",
        type=["csv"]
    )


# ---------------- LOAD DATA ----------------

if uploaded is not None:

    try:
        raw = pd.read_csv(uploaded)
        df = process_data(raw)
        source_name = uploaded.name

    except Exception as e:
        st.error(f"CSV error: {e}")
        st.stop()

else:

    df = process_data(generate_data())
    source_name = "Synthetic demonstration data"


latest = (
    df.sort_values("timestamp")
    .groupby("machine_id")
    .tail(1)
)

critical = int((latest["status"]=="CRITICAL").sum())
warning = int((latest["status"]=="WARNING").sum())
normal = int((latest["status"]=="NORMAL").sum())

avg_risk = latest["risk_score"].mean()
total_machines = latest["machine_id"].nunique()

if "alerts" not in st.session_state:
    st.session_state.alerts = []


# ---------------- HEADER ----------------

st.markdown(f"""
<div class="hero">

    <div class="hero-label">
        INDUSTRY 4.0 • INTELLIGENT OPERATIONS
    </div>

    <div class="hero-title">
        Manufacturing Command Centre
    </div>

    <div class="hero-sub">
        AI-enabled production disruption early warning
        and operational decision intelligence
    </div>

    <br>

    <span style="color:#42D6E8">
        ● SYSTEM OPERATIONAL
    </span>

    &nbsp;&nbsp;
    <span style="color:#A8BCD2">
        DATA SOURCE: {source_name}
    </span>

</div>
""", unsafe_allow_html=True)


# =====================================================
# 1. EXECUTIVE DASHBOARD
# =====================================================

if page == "Executive Dashboard":

    st.markdown("## Executive Overview")

    st.caption(
        "Real-time-style visibility into manufacturing health, "
        "asset risk and emerging operational issues."
    )

    c1,c2,c3,c4,c5 = st.columns(5)

    with c1:
        metric_card(
            "MONITORED ASSETS",
            total_machines,
            "Machines monitored"
        )

    with c2:
        metric_card(
            "CRITICAL ASSETS",
            critical,
            "Immediate attention",
            "#FF6878"
        )

    with c3:
        metric_card(
            "WARNING ASSETS",
            warning,
            "Elevated risk",
            "#FFBD59"
        )

    with c4:
        metric_card(
            "HEALTHY ASSETS",
            normal,
            "Normal operating status",
            "#29D3A6"
        )

    with c5:
        metric_card(
            "AVERAGE RISK",
            f"{avg_risk:.1f}",
            "Indicative index / 100",
            "#42D6E8"
        )

    st.write("")

    left,right = st.columns([1.6,1])

    with left:

        st.markdown(
            '<div class="panel"><div class="panel-title">'
            'Production Risk Trend</div></div>',
            unsafe_allow_html=True
        )

        trend = (
            df.groupby(pd.Grouper(key="timestamp",freq="3h"))
            ["risk_score"].mean().reset_index()
        )

        fig = px.area(
            trend,
            x="timestamp",
            y="risk_score"
        )

        fig.update_traces(
            line_color="#42D6E8",
            fillcolor="rgba(66,214,232,0.15)"
        )

        fig.update_yaxes(range=[0,100])

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        st.markdown(
            '<div class="panel"><div class="panel-title">'
            'Asset Health Distribution</div></div>',
            unsafe_allow_html=True
        )

        counts = latest["status"].value_counts().reset_index()

        counts.columns = ["status","count"]

        fig = px.pie(
            counts,
            names="status",
            values="count",
            hole=.65,
            color="status",
            color_discrete_map={
                "CRITICAL":"#FF6878",
                "WARNING":"#FFBD59",
                "NORMAL":"#29D3A6"
            }
        )

        fig.update_traces(
            textinfo="label+value",
            textposition="outside"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.markdown("## Machine Risk Ranking")

    machine_risk = (
        latest.groupby("machine_id")["risk_score"]
        .mean().reset_index()
        .sort_values("risk_score")
    )

    fig = px.bar(
        machine_risk,
        x="risk_score",
        y="machine_id",
        orientation="h",
        color="risk_score",
        color_continuous_scale=["#29D3A6","#FFBD59","#FF6878"],
        text="risk_score"
    )

    fig.update_traces(texttemplate="%{text:.1f}",textposition="outside")
    fig.update_xaxes(range=[0,110],title="Risk index")
    fig.update_coloraxes(showscale=False)

    st.plotly_chart(
        style_chart(fig,280),
        use_container_width=True
    )

    st.markdown("## Machine Status Register")

    display = latest[[
        "machine_id",
        "status",
        "risk_score",
        "machine_temp",
        "vibration",
        "downtime",
        "inventory"
    ]].copy()

    display.columns = [
        "Machine","Status","Risk Index",
        "Temperature","Vibration","Downtime","Inventory"
    ]

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 2. PLANT ANALYTICS
# =====================================================

elif page == "Plant Analytics":

    st.markdown("## Plant Analytics")

    st.caption(
        "Analyze trends across machine sensors and production conditions."
    )

    selected = st.selectbox(
        "Choose production indicator",
        [
            "machine_temp",
            "vibration",
            "downtime",
            "defect_rate",
            "inventory",
            "workforce",
            "demand_pressure"
        ]
    )

    fig = px.line(
        df,
        x="timestamp",
        y=selected,
        color="machine_id"
    )

    st.plotly_chart(
        style_chart(fig,400),
        use_container_width=True
    )

    left,right = st.columns(2)

    with left:

        st.markdown("### Quality Performance")

        fig = px.box(
            df,
            x="machine_id",
            y="defect_rate",
            color="machine_id"
        )

        st.plotly_chart(
            style_chart(fig,320),
            use_container_width=True
        )

    with right:

        st.markdown("### Downtime Analysis")

        downtime = (
            df.groupby("machine_id")["downtime"]
            .mean().reset_index()
        )

        fig = px.bar(
            downtime,
            x="machine_id",
            y="downtime",
            color="downtime"
        )

        st.plotly_chart(
            style_chart(fig,320),
            use_container_width=True
        )


# =====================================================
# 3. MACHINE INTELLIGENCE
# =====================================================

elif page == "Machine Intelligence":

    st.markdown("## Machine Intelligence")

    machine = st.selectbox(
        "Select machine",
        sorted(df["machine_id"].unique())
    )

    data = df[df["machine_id"]==machine].sort_values("timestamp")

    last = data.iloc[-1]

    a,b,c,d = st.columns(4)

    with a:
        st.metric("Risk Index",f"{last['risk_score']:.1f}/100")

    with b:
        st.metric("Temperature",f"{last['machine_temp']:.1f}")

    with c:
        st.metric("Vibration",f"{last['vibration']:.2f}")

    with d:
        st.metric("Downtime",f"{last['downtime']:.1f}")

    st.markdown("### Sensor Telemetry")

    signal = st.selectbox(
        "Select sensor",
        [
            "machine_temp",
            "vibration",
            "downtime",
            "defect_rate",
            "inventory"
        ]
    )

    fig = px.line(
        data,
        x="timestamp",
        y=signal,
        markers=True
    )

    fig.update_traces(line_color="#42D6E8")

    st.plotly_chart(
        style_chart(fig,350),
        use_container_width=True
    )

    st.markdown("### Latest Machine Readings")

    st.dataframe(
        data.tail(15).sort_values("timestamp",ascending=False),
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 4. ALERT CENTRE
# =====================================================

elif page == "Alert Centre":

    st.markdown("## Alert & Action Centre")

    candidates = latest[latest["risk_score"]>=45]

    st.markdown("### Recommended Intervention")

    st.dataframe(
        candidates[[
            "machine_id",
            "status",
            "risk_score",
            "machine_temp",
            "vibration",
            "inventory"
        ]],
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Create New Action")

    with st.form("alert_form"):

        machine = st.selectbox(
            "Machine",
            sorted(df["machine_id"].unique())
        )

        category = st.selectbox(
            "Action category",
            [
                "Machine Inspection",
                "Preventive Maintenance",
                "Quality Investigation",
                "Inventory Replenishment",
                "Production Rescheduling"
            ]
        )

        priority = st.selectbox(
            "Priority",
            ["Critical","High","Medium"]
        )

        description = st.text_area(
            "Action description",
            "Inspect machine condition and verify corrective action."
        )

        submitted = st.form_submit_button(
            "CREATE ACTION ITEM",
            use_container_width=True
        )

        if submitted:

            st.session_state.alerts.append({
                "ID":f"NX-{1001+len(st.session_state.alerts)}",
                "Machine":machine,
                "Category":category,
                "Priority":priority,
                "Description":description,
                "Status":"Open",
                "Created":datetime.now().strftime("%d-%m-%Y %H:%M")
            })

            st.success("Action successfully created!")

    st.markdown("### Action Register")

    if st.session_state.alerts:

        for i,alert in enumerate(st.session_state.alerts):

            with st.container(border=True):

                c1,c2,c3 = st.columns([1,2,1])

                with c1:
                    st.markdown(f"**{alert['ID']}**")
                    st.caption(alert["Machine"])

                with c2:
                    st.markdown(f"**{alert['Category']}**")
                    st.caption(alert["Description"])

                with c3:

                    status = st.selectbox(
                        "Update status",
                        ["Open","Acknowledged","In Progress","Resolved"],
                        index=[
                            "Open","Acknowledged",
                            "In Progress","Resolved"
                        ].index(alert["Status"]),
                        key=f"status_{i}"
                    )

                    st.session_state.alerts[i]["Status"] = status

        st.download_button(
            "DOWNLOAD ACTION REGISTER",
            pd.DataFrame(st.session_state.alerts).to_csv(index=False),
            "nexus_ai_actions.csv",
            "text/csv"
        )

    else:

        st.info("No action items yet. Create an action above.")


# =====================================================
# 5. DATA MANAGEMENT
# =====================================================

elif page == "Data Management":

    st.markdown("## Data Management")

    st.markdown("### Dataset Information")

    c1,c2,c3 = st.columns(3)

    with c1:
        st.metric("Total Records",len(df))

    with c2:
        st.metric("Unique Machines",total_machines)

    with c3:
        st.metric("Missing Values",int(df.isna().sum().sum()))

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.tail(50),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "EXPORT ANALYZED DATA",
        df.to_csv(index=False),
        "nexus_ai_analyzed.csv",
        "text/csv"
    )


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div style="text-align:center;color:#829BB5;font-size:11px">
NEXUS AI | INTELLIGENT MANUFACTURING OPERATIONS
<br>
AI-Enabled Production Disruption Early Warning System
<br>
Hackathon Prototype • Decision Support Platform
</div>
""",unsafe_allow_html=True)
