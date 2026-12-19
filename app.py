import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ============================================================
# NEXUS AI | ENTERPRISE MANUFACTURING INTELLIGENCE PLATFORM
# ============================================================

st.set_page_config(
    page_title="NEXUS AI | Manufacturing Control Tower",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = Path(__file__).with_name("nexus_ai.db")

# ============================================================
# PROFESSIONAL THEME & STYLING
# ============================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #060E1A;
    color: #F1F5F9;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stSidebar"] {
    background: #0B1626;
    border-right: 1px solid #1E293B;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.block-container {
    max-width: 1560px;
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
}

.header-banner {
    background: linear-gradient(120deg, #0F2537 0%, #0B192C 55%, #081220 100%);
    border: 1px solid #1E3A52;
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 22px;
}

.header-tag {
    color: #38BDF8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}

.header-title {
    color: #FFFFFF;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin-top: 6px;
}

.header-sub {
    color: #94A3B8;
    font-size: 14px;
    margin-top: 4px;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    margin-top: 14px;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid #263B54;
    font-size: 12px;
    color: #CBD5E1;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #22C55E;
    display: inline-block;
}

.kpi-card {
    background: #0D1B2E;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 16px 18px;
    min-height: 118px;
}

.kpi-label {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.kpi-value {
    font-size: 28px;
    font-weight: 800;
    margin-top: 10px;
    line-height: 1.1;
}

.kpi-note {
    color: #64748B;
    font-size: 12px;
    margin-top: 6px;
}

.stButton button {
    background: linear-gradient(90deg, #0284C7, #0EA5E9);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    font-weight: 700;
    min-height: 40px;
}

.stButton button:hover {
    background: #38BDF8;
    color: #060E1A;
}

div[data-testid="stMetric"] {
    background: #0D1B2E;
    border: 1px solid #1E293B;
    padding: 14px;
    border-radius: 12px;
}

div[data-baseweb="select"] > div,
.stTextInput input,
.stTextArea textarea {
    background: #0B1626 !important;
    color: #F8FAFC !important;
    border-color: #27384E !important;
}

hr {
    border-color: #1E293B;
}
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# CONFIGURATION & SCHEMA MAPPING
# ============================================================

REQUIRED_COLUMNS = [
    "machine_id",
    "machine_temp",
    "vibration",
    "downtime",
    "defect_rate",
    "inventory",
    "workforce",
    "demand_pressure",
]

FEATURES = REQUIRED_COLUMNS[1:]

COLUMN_ALIASES = {
    "machine": "machine_id",
    "asset_id": "machine_id",
    "equipment_id": "machine_id",
    "line_id": "machine_id",
    "temp": "machine_temp",
    "temperature": "machine_temp",
    "machine_temperature": "machine_temp",
    "vib": "vibration",
    "vibration_level": "vibration",
    "downtime_mins": "downtime",
    "downtime_minutes": "downtime",
    "defects": "defect_rate",
    "scrap_rate": "defect_rate",
    "quality_defect": "defect_rate",
    "stock": "inventory",
    "material_inventory": "inventory",
    "inventory_level": "inventory",
    "staff": "workforce",
    "workforce_availability": "workforce",
    "shift_coverage": "workforce",
    "demand": "demand_pressure",
    "order_pressure": "demand_pressure",
    "time": "timestamp",
    "datetime": "timestamp",
    "date": "timestamp",
    "is_disruption": "disruption",
    "failure": "disruption",
    "target": "disruption",
}

DEFAULT_FILLS = {
    "machine_temp": 75.0,
    "vibration": 3.0,
    "downtime": 2.0,
    "defect_rate": 2.0,
    "inventory": 65.0,
    "workforce": 85.0,
    "demand_pressure": 55.0,
}

WEIGHTS = {
    "Temperature": 0.22,
    "Vibration": 0.20,
    "Downtime": 0.18,
    "Defect Rate": 0.15,
    "Low Inventory": 0.12,
    "Workforce Shortage": 0.06,
    "Demand Pressure": 0.07,
}

RISK_RECOMMENDATIONS = {
    "Temperature": (
        "High machine temperature detected",
        "Inspect cooling loops, coolant flow, lubrication levels, and thermal sensors.",
    ),
    "Vibration": (
        "Elevated machine vibration detected",
        "Check shaft alignment, bearing wear, mounts, and rotating assembly balance.",
    ),
    "Downtime": (
        "Elevated machine downtime detected",
        "Review recent stoppages, fault codes, and preventive maintenance logs.",
    ),
    "Defect Rate": (
        "Quality deviations trending upward",
        "Audit tooling calibration, process parameters, and inline quality checkpoints.",
    ),
    "Low Inventory": (
        "Low raw material or component stock",
        "Verify buffer stock levels, expedite supplier deliveries, or re-sequence batches.",
    ),
    "Workforce Shortage": (
        "Shift staffing or operator coverage gap",
        "Reassign cross-trained operators or adjust shift schedules for critical lines.",
    ),
    "Demand Pressure": (
        "High production demand relative to capacity",
        "Prioritize high-SLA orders, balance line loads, and evaluate overtime windows.",
    ),
}

# ============================================================
# PERSISTENT ACTION DATABASE
# ============================================================


def init_database():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                action_id TEXT UNIQUE,
                machine TEXT,
                category TEXT,
                priority TEXT,
                description TEXT,
                status TEXT,
                created TEXT
            )
            """
        )


def save_action(machine, category, priority, description):
    with sqlite3.connect(DB_PATH) as conn:
        next_id = conn.execute(
            "SELECT COALESCE(MAX(id), 0) + 1001 FROM actions"
        ).fetchone()[0]
        action_id = f"NX-{next_id}"
        conn.execute(
            """
            INSERT INTO actions (
                action_id, machine, category,
                priority, description, status, created
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                action_id,
                machine,
                category,
                priority,
                description,
                "Open",
                datetime.now().strftime("%d-%m-%Y %H:%M"),
            ),
        )


def load_actions():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            "SELECT * FROM actions ORDER BY id DESC",
            conn,
        )


def update_action(action_id, status):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE actions SET status=? WHERE action_id=?",
            (status, action_id),
        )


init_database()

# ============================================================
# SYNTHETIC DEMONSTRATION DATA
# ============================================================


def generate_data():
    rng = np.random.default_rng(42)
    machines = ["M-001", "M-002", "M-003", "M-004", "M-005", "M-006"]
    rows = []

    for machine in machines:
        for hour in range(168):
            timestamp = datetime.now() - timedelta(hours=167 - hour)
            temperature = rng.normal(74, 7)
            vibration = rng.normal(3.0, 0.8)
            downtime = max(0.0, rng.normal(3.5, 2.0))
            defect = max(0.0, rng.normal(2.0, 0.8))
            inventory = rng.uniform(20, 100)
            workforce = rng.uniform(70, 100)
            demand = rng.uniform(40, 95)

            if machine == "M-002":
                temperature += hour * 0.04
                vibration += hour * 0.006

            if machine == "M-004":
                temperature += 12
                vibration += 1.8
                inventory -= 12

            if machine == "M-006" and hour > 120:
                downtime += 5
                defect += 2

            disruption = int(
                (temperature > 96 and vibration > 4.6)
                or (downtime > 11 and defect > 4.2)
            )

            rows.append(
                [
                    timestamp,
                    machine,
                    temperature,
                    vibration,
                    downtime,
                    defect,
                    inventory,
                    workforce,
                    demand,
                    disruption,
                ]
            )

    return pd.DataFrame(
        rows,
        columns=["timestamp", *REQUIRED_COLUMNS, "disruption"],
    )


# ============================================================
# DATA VALIDATION, NORMALIZATION & RISK SCORING
# ============================================================


def normalize_disruption(series):
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int)
    text = series.astype(str).str.strip().str.lower()
    return text.isin(
        ["1", "true", "yes", "y", "disruption", "critical", "fail", "failed"]
    ).astype(int)


def process_data(data):
    data = data.copy()
    notes = []

    data.columns = [
        COLUMN_ALIASES.get(
            str(c).strip().lower().replace(" ", "_"),
            str(c).strip().lower().replace(" ", "_"),
        )
        for c in data.columns
    ]

    if "machine_id" not in data.columns:
        data["machine_id"] = "M-001"
        notes.append("Added default 'machine_id' (M-001) because column was not present.")

    for col, default_val in DEFAULT_FILLS.items():
        if col not in data.columns:
            data[col] = default_val
            notes.append(f"Filled missing '{col}' with neutral baseline ({default_val}).")

    if "timestamp" not in data.columns:
        data["timestamp"] = pd.date_range(
            end=datetime.now(), periods=len(data), freq="h"
        )
        notes.append("Generated sequential hourly timestamps.")
    else:
        parsed_ts = pd.to_datetime(data["timestamp"], errors="coerce")
        if parsed_ts.isna().all():
            data["timestamp"] = pd.date_range(
                end=datetime.now(), periods=len(data), freq="h"
            )
            notes.append(
                "Generated sequential timestamps because source timestamps were unparseable."
            )
        else:
            data["timestamp"] = parsed_ts.ffill().bfill()

    data["machine_id"] = data["machine_id"].astype("string").str.strip()
    data = data[data["machine_id"].notna() & (data["machine_id"] != "")]

    for col in FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].isna().all():
            data[col] = DEFAULT_FILLS[col]
        else:
            data[col] = data[col].fillna(data[col].median())

    data = data.replace([np.inf, -np.inf], np.nan).dropna(
        subset=REQUIRED_COLUMNS + ["timestamp"]
    )

    if data.empty:
        raise ValueError("No valid data records found after cleaning.")

    ranges = {
        "machine_temp": (0, 250),
        "vibration": (0, 100),
        "downtime": (0, 100),
        "defect_rate": (0, 100),
        "inventory": (0, 100),
        "workforce": (0, 100),
        "demand_pressure": (0, 100),
    }

    for col, (low, high) in ranges.items():
        if not data[col].between(low, high).all():
            data[col] = data[col].clip(low, high)
            notes.append(f"Clipped '{col}' values to valid range [{low}, {high}].")

    if "disruption" in data.columns:
        data["disruption"] = normalize_disruption(data["disruption"])

    data = data.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    def scale(series, low, high):
        return ((series - low) / (high - low)).clip(0, 1)

    factors = pd.DataFrame(index=data.index)
    factors["Temperature"] = 0.22 * scale(data["machine_temp"], 65, 100)
    factors["Vibration"] = 0.20 * scale(data["vibration"], 1.5, 7)
    factors["Downtime"] = 0.18 * scale(data["downtime"], 0, 15)
    factors["Defect Rate"] = 0.15 * scale(data["defect_rate"], 0, 8)
    factors["Low Inventory"] = 0.12 * (1 - scale(data["inventory"], 10, 100))
    factors["Workforce Shortage"] = 0.06 * (1 - scale(data["workforce"], 50, 100))
    factors["Demand Pressure"] = 0.07 * scale(data["demand_pressure"], 40, 100)

    data["risk_score"] = factors.sum(axis=1) * 100
    data["risk_driver"] = factors.idxmax(axis=1)
    data["risk_reason"] = data["risk_driver"].map(
        {k: v[0] for k, v in RISK_RECOMMENDATIONS.items()}
    )
    data["recommended_action"] = data["risk_driver"].map(
        {k: v[1] for k, v in RISK_RECOMMENDATIONS.items()}
    )

    data["status"] = np.select(
        [data["risk_score"] >= 70, data["risk_score"] >= 45],
        ["CRITICAL", "WARNING"],
        default="NORMAL",
    )

    data.attrs["schema_notes"] = notes
    return data


# ============================================================
# MACHINE LEARNING: ISOLATION FOREST + DISRUPTION CLASSIFIER
# ============================================================


def detect_anomalies(data):
    data = data.copy()
    data["ml_anomaly"] = "INSUFFICIENT DATA"
    data["anomaly_score"] = np.nan
    data["disruption_prob"] = np.nan

    if len(data) < 10:
        return data, None, None, None

    X = data[FEATURES].astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.08,
        random_state=42,
    )
    predictions = model.fit_predict(X_scaled)
    scores = model.decision_function(X_scaled)

    data["ml_anomaly"] = np.where(predictions == -1, "ANOMALY", "NORMAL")
    data["anomaly_score"] = -scores

    clf = None
    if "disruption" in data.columns and data["disruption"].nunique() >= 2:
        clf = RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced",
        )
        clf.fit(X_scaled, data["disruption"])
        data["disruption_prob"] = clf.predict_proba(X_scaled)[:, 1] * 100

    return data, model, scaler, clf


# ============================================================
# HELPER FUNCTIONS
# ============================================================


def metric_card(label, value, note, color="#38BDF8"):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{color}">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_chart(fig, height=330):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1", family="Inter, sans-serif"),
        margin=dict(l=12, r=16, t=32, b=12),
        xaxis=dict(gridcolor="#1E293B"),
        yaxis=dict(gridcolor="#1E293B"),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def get_latest(data):
    return data.sort_values("timestamp").groupby("machine_id").tail(1).copy()


def calculate_risk(temp, vibration, downtime, defect, inventory, workforce, demand):
    values = [
        0.22 * np.clip((temp - 65) / 35, 0, 1),
        0.20 * np.clip((vibration - 1.5) / 5.5, 0, 1),
        0.18 * np.clip(downtime / 15, 0, 1),
        0.15 * np.clip(defect / 8, 0, 1),
        0.12 * (1 - np.clip((inventory - 10) / 90, 0, 1)),
        0.06 * (1 - np.clip((workforce - 50) / 50, 0, 1)),
        0.07 * np.clip((demand - 40) / 60, 0, 1),
    ]
    return sum(values) * 100


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown("## ⚙️ NEXUS AI")
    st.caption("Manufacturing Disruption Early Warning")
    st.divider()

    page = st.radio(
        "Workspace",
        [
            "Executive Dashboard",
            "Plant Analytics",
            "Machine Intelligence",
            "Early Warning Centre",
            "ML Anomaly Detection",
            "What-If Simulator",
            "Alert Centre",
            "Data Management",
        ],
    )

    st.divider()
    st.markdown("### Dataset Input")

    uploaded = st.file_uploader(
        "Upload CSV or TSV dataset",
        type=["csv", "tsv", "txt"],
    )

    st.caption(
        "Supports standard or aliased columns including optional "
        "'timestamp', 'machine_id', and 'disruption'."
    )

# ============================================================
# LOAD AND ANALYZE DATA
# ============================================================

if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded, sep=None, engine="python")
        df = process_data(raw)
        source_name = uploaded.name
    except Exception as error:
        st.error(f"Dataset error: {error}")
        st.stop()
else:
    try:
        df = process_data(generate_data())
        source_name = "Synthetic Demonstration Dataset"
    except Exception as error:
        st.error(str(error))
        st.stop()

for note in df.attrs.get("schema_notes", []):
    st.toast(note, icon="ℹ️")

df, ml_model, ml_scaler, disruption_clf = detect_anomalies(df)
latest = get_latest(df)

total_machines = latest["machine_id"].nunique()
critical = int((latest["status"] == "CRITICAL").sum())
warning = int((latest["status"] == "WARNING").sum())
normal = int((latest["status"] == "NORMAL").sum())
ml_anomaly_count = int((latest["ml_anomaly"] == "ANOMALY").sum())
avg_risk = float(latest["risk_score"].mean())
has_disruption_col = "disruption" in df.columns

# ============================================================
# TOP HEADER BANNER
# ============================================================

st.markdown(
    f"""
    <div class="header-banner">
        <div class="header-tag">Manufacturing Control Tower • Early Warning Intelligence</div>
        <div class="header-title">NEXUS AI Operations Dashboard</div>
        <div class="header-sub">
            Proactive detection of production risk drivers, anomalous sensor behavior, and escalation workflows
        </div>
        <div class="status-pill">
            <span class="status-dot"></span>
            <span>Active Source: <strong>{source_name}</strong></span>
            <span>•</span>
            <span>{len(df):,} Records</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 1. EXECUTIVE DASHBOARD
# ============================================================

if page == "Executive Dashboard":
    st.markdown("### Executive Overview")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        metric_card("Monitored Assets", total_machines, "Active equipment units")
    with c2:
        metric_card("Critical Assets", critical, "Immediate intervention", "#F87171")
    with c3:
        metric_card("Warning Assets", warning, "Elevated risk index", "#FBBF24")
    with c4:
        metric_card("Healthy Assets", normal, "Within normal bounds", "#34D399")
    with c5:
        metric_card("Average Risk", f"{avg_risk:.1f}", "Composite score / 100")
    with c6:
        metric_card("ML Anomalies", ml_anomaly_count, "Latest reading flags", "#F87171")

    if has_disruption_col:
        total_disruptions = int(df["disruption"].sum())
        latest_prob = (
            float(latest["disruption_prob"].mean())
            if latest["disruption_prob"].notna().any()
            else 0.0
        )
        st.info(
            f"**Disruption Labels Detected:** {total_disruptions:,} historical disruption events "
            f"across {len(df):,} records • Mean Latest Disruption Probability: **{latest_prob:.1f}%**"
        )

    st.write("")
    left, right = st.columns([1.6, 1])

    with left:
        st.markdown("#### Production Risk Trend (3-Hour Window)")
        trend = (
            df.groupby(pd.Grouper(key="timestamp", freq="3h"))["risk_score"]
            .mean()
            .reset_index()
        )
        fig = px.area(trend, x="timestamp", y="risk_score")
        fig.update_traces(
            line_color="#38BDF8",
            fillcolor="rgba(56, 189, 248, 0.16)",
        )
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with right:
        st.markdown("#### Current Asset Health")
        counts = (
            latest["status"]
            .value_counts()
            .reindex(["CRITICAL", "WARNING", "NORMAL"], fill_value=0)
            .rename_axis("Status")
            .reset_index(name="Count")
        )
        fig = px.pie(
            counts,
            names="Status",
            values="Count",
            hole=0.65,
            color="Status",
            color_discrete_map={
                "CRITICAL": "#F87171",
                "WARNING": "#FBBF24",
                "NORMAL": "#34D399",
            },
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

    st.markdown("#### Machine Risk Ranking")
    ranking = latest.sort_values("risk_score", ascending=True)
    fig = px.bar(
        ranking,
        x="risk_score",
        y="machine_id",
        orientation="h",
        color="risk_score",
        color_continuous_scale=["#34D399", "#FBBF24", "#F87171"],
        text="risk_score",
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig.update_xaxes(range=[0, 110])
    fig.update_coloraxes(showscale=False)
    st.plotly_chart(style_chart(fig, 300), use_container_width=True)

    st.markdown("#### Operational Asset Register")
    columns = [
        "machine_id",
        "status",
        "risk_score",
        "risk_driver",
        "ml_anomaly",
        "machine_temp",
        "vibration",
        "downtime",
    ]
    if has_disruption_col and latest["disruption_prob"].notna().any():
        columns.insert(3, "disruption_prob")

    st.dataframe(
        latest[columns].sort_values("risk_score", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

# ============================================================
# 2. PLANT ANALYTICS
# ============================================================

elif page == "Plant Analytics":
    st.markdown("### Plant Analytics")

    metric_options = FEATURES + ["risk_score", "anomaly_score"]
    if has_disruption_col and df["disruption_prob"].notna().any():
        metric_options.append("disruption_prob")

    signal = st.selectbox("Select operational indicator", metric_options)
    fig = px.line(df, x="timestamp", y=signal, color="machine_id")
    st.plotly_chart(style_chart(fig, 400), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown("#### Defect Rate Distribution by Machine")
        fig = px.box(df, x="machine_id", y="defect_rate", color="machine_id")
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with right:
        st.markdown("#### Mean Downtime by Machine")
        downtime = df.groupby("machine_id")["downtime"].mean().reset_index()
        fig = px.bar(downtime, x="machine_id", y="downtime", color="downtime")
        st.plotly_chart(style_chart(fig), use_container_width=True)

# ============================================================
# 3. MACHINE INTELLIGENCE
# ============================================================

elif page == "Machine Intelligence":
    st.markdown("### Machine Intelligence")

    machine = st.selectbox("Select machine", sorted(df["machine_id"].unique()))
    data = df[df["machine_id"] == machine].sort_values("timestamp")
    last = data.iloc[-1]

    a, b, c, d = st.columns(4)
    a.metric("Risk Index", f"{last['risk_score']:.1f}/100")
    b.metric("Temperature", f"{last['machine_temp']:.1f}")
    c.metric("Vibration", f"{last['vibration']:.2f}")
    d.metric("Downtime", f"{last['downtime']:.1f}")

    if pd.notna(last.get("disruption_prob")):
        st.metric("Supervised Disruption Probability", f"{last['disruption_prob']:.1f}%")

    st.markdown("#### Operational Risk Diagnosis")
    if last["status"] == "CRITICAL":
        st.error(last["risk_reason"])
    elif last["status"] == "WARNING":
        st.warning(last["risk_reason"])
    else:
        st.success("No elevated operational risk detected.")

    st.markdown(f"**Primary Risk Driver:** {last['risk_driver']}")
    st.markdown(f"**Recommended Action:** {last['recommended_action']}")

    st.markdown("#### Isolation Forest Anomaly Status")
    if last["ml_anomaly"] == "ANOMALY":
        st.error("Anomalous machine behavior detected in the latest reading.")
    else:
        st.success("Latest reading aligns with normal operating patterns.")

    st.metric(
        "Anomaly Score",
        f"{last['anomaly_score']:.4f}" if pd.notna(last["anomaly_score"]) else "N/A",
    )

    st.markdown("#### Risk Factor Contribution")
    factor_values = {
        "Temperature": 0.22 * np.clip((last["machine_temp"] - 65) / 35, 0, 1),
        "Vibration": 0.20 * np.clip((last["vibration"] - 1.5) / 5.5, 0, 1),
        "Downtime": 0.18 * np.clip(last["downtime"] / 15, 0, 1),
        "Defect Rate": 0.15 * np.clip(last["defect_rate"] / 8, 0, 1),
        "Low Inventory": 0.12 * (1 - np.clip((last["inventory"] - 10) / 90, 0, 1)),
        "Workforce Shortage": 0.06 * (1 - np.clip((last["workforce"] - 50) / 50, 0, 1)),
        "Demand Pressure": 0.07 * np.clip((last["demand_pressure"] - 40) / 60, 0, 1),
    }

    factor_df = pd.DataFrame(
        {
            "Factor": factor_values.keys(),
            "Contribution": [v * 100 for v in factor_values.values()],
        }
    ).sort_values("Contribution")

    fig = px.bar(
        factor_df,
        x="Contribution",
        y="Factor",
        orientation="h",
        text="Contribution",
    )
    fig.update_traces(
        marker_color="#38BDF8",
        texttemplate="%{text:.1f}",
        textposition="outside",
    )
    st.plotly_chart(style_chart(fig, 350), use_container_width=True)

    st.markdown("#### Sensor Telemetry")
    sensor = st.selectbox("Select sensor series", FEATURES + ["risk_score"])
    fig = px.line(data, x="timestamp", y=sensor, markers=True)
    fig.update_traces(line_color="#38BDF8")
    st.plotly_chart(style_chart(fig, 350), use_container_width=True)

# ============================================================
# 4. EARLY WARNING CENTRE
# ============================================================

elif page == "Early Warning Centre":
    st.markdown("### Early Warning Intelligence")
    st.caption("Tracks short-horizon risk progression across recent observations.")

    results = []
    for machine_name, group in df.groupby("machine_id"):
        group = group.sort_values("timestamp")
        if len(group) < 2:
            continue

        recent = group.tail(min(6, len(group)))
        earlier = float(recent.iloc[0]["risk_score"])
        current = float(recent.iloc[-1]["risk_score"])
        change = current - earlier

        if change >= 10:
            signal = "RAPID INCREASE"
        elif change >= 4:
            signal = "INCREASING"
        elif change <= -4:
            signal = "IMPROVING"
        else:
            signal = "STABLE"

        results.append(
            {
                "Machine": machine_name,
                "Earlier Risk": round(earlier, 2),
                "Current Risk": round(current, 2),
                "Risk Change": round(change, 2),
                "Trend": signal,
            }
        )

    trend_df = pd.DataFrame(results)
    if not trend_df.empty:
        a, b, c = st.columns(3)
        a.metric("Machines Analyzed", len(trend_df))
        b.metric("Increasing Risk", int((trend_df["Risk Change"] >= 4).sum()))
        c.metric("Rapid Increases", int((trend_df["Trend"] == "RAPID INCREASE").sum()))

        st.dataframe(
            trend_df.sort_values("Risk Change", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

        fig = px.bar(
            trend_df,
            x="Machine",
            y="Risk Change",
            color="Trend",
            text="Risk Change",
        )
        st.plotly_chart(style_chart(fig, 350), use_container_width=True)
    else:
        st.info("Insufficient sequential readings for trend analysis.")

# ============================================================
# 5. ML ANOMALY DETECTION
# ============================================================

elif page == "ML Anomaly Detection":
    st.markdown("### Machine Learning Anomaly Detection")
    st.caption("Unsupervised outlier detection via Isolation Forest.")

    if ml_model is None:
        st.warning("At least 10 valid observations are required to fit Isolation Forest.")
    else:
        anomaly_data = df[df["ml_anomaly"] == "ANOMALY"].copy()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Observations", len(df))
        c2.metric("Detected Anomalies", len(anomaly_data))
        c3.metric("Anomaly Share", f"{len(anomaly_data) / len(df) * 100:.1f}%")

        st.markdown("#### Anomalies by Machine")
        distribution = (
            df.groupby("machine_id")
            .apply(lambda x: (x["ml_anomaly"] == "ANOMALY").sum(), include_groups=False)
            .reset_index(name="Anomalies")
        )
        fig = px.bar(
            distribution,
            x="machine_id",
            y="Anomalies",
            color="Anomalies",
            text="Anomalies",
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

        st.markdown("#### Anomaly Score Distribution")
        fig = px.histogram(
            df,
            x="anomaly_score",
            color="ml_anomaly",
            nbins=35,
            barmode="overlay",
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

        st.markdown("#### Flagged Records")
        if anomaly_data.empty:
            st.success("No anomalies flagged in the current dataset.")
        else:
            st.dataframe(
                anomaly_data[
                    [
                        "timestamp",
                        "machine_id",
                        *FEATURES,
                        "risk_score",
                        "anomaly_score",
                    ]
                ].sort_values("anomaly_score", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("#### Model Summary")
        st.write(
            {
                "Unsupervised Model": "Isolation Forest (n_estimators=200, contamination=0.08)",
                "Supervised Disruption Model": (
                    "Random Forest Classifier (Active)"
                    if disruption_clf is not None
                    else "Inactive (requires labelled 'disruption' with >= 2 classes)"
                ),
                "Features": FEATURES,
            }
        )

# ============================================================
# 6. WHAT-IF SIMULATOR
# ============================================================

elif page == "What-If Simulator":
    st.markdown("### Production What-If Simulator")

    machine = st.selectbox("Select machine", sorted(df["machine_id"].unique()))
    record = latest[latest["machine_id"] == machine].iloc[0]
    st.caption("Adjust operational inputs to simulate risk reduction.")

    left, right = st.columns(2)
    with left:
        temp = st.slider("Temperature", 0.0, 250.0, float(record["machine_temp"]))
        vibration = st.slider("Vibration", 0.0, 100.0, float(record["vibration"]))
        downtime = st.slider("Downtime", 0.0, 100.0, float(record["downtime"]))
        defect = st.slider("Defect Rate", 0.0, 100.0, float(record["defect_rate"]))

    with right:
        inventory = st.slider("Inventory", 0.0, 100.0, float(record["inventory"]))
        workforce = st.slider("Workforce", 0.0, 100.0, float(record["workforce"]))
        demand = st.slider("Demand Pressure", 0.0, 100.0, float(record["demand_pressure"]))

    simulated = calculate_risk(
        temp, vibration, downtime, defect, inventory, workforce, demand
    )
    original = float(record["risk_score"])
    improvement = original - simulated

    a, b, c = st.columns(3)
    a.metric("Current Risk", f"{original:.1f}")
    b.metric("Simulated Risk", f"{simulated:.1f}")
    c.metric("Risk Reduction", f"{improvement:+.1f}", delta=f"{improvement:.1f}")

    if simulated >= 70:
        st.error("Simulated State: CRITICAL")
    elif simulated >= 45:
        st.warning("Simulated State: WARNING")
    else:
        st.success("Simulated State: NORMAL")

# ============================================================
# 7. ALERT CENTRE
# ============================================================

elif page == "Alert Centre":
    st.markdown("### Alert & Action Centre")

    candidates = latest[latest["risk_score"] >= 45]
    st.markdown("#### Recommended Intervention Queue")
    st.dataframe(
        candidates[
            [
                "machine_id",
                "status",
                "risk_score",
                "risk_driver",
                "recommended_action",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Create Maintenance / Escalation Action")
    with st.form("action_form"):
        machine = st.selectbox("Machine", sorted(df["machine_id"].unique()))
        category = st.selectbox(
            "Action Category",
            [
                "Machine Inspection",
                "Preventive Maintenance",
                "Quality Investigation",
                "Inventory Replenishment",
                "Production Rescheduling",
                "Workforce Allocation",
            ],
        )
        priority = st.selectbox("Priority", ["Critical", "High", "Medium"])
        description = st.text_area(
            "Action Description",
            "Inspect asset telemetry, verify root cause, and execute mitigation.",
        )
        submit = st.form_submit_button("CREATE ACTION", use_container_width=True)

        if submit:
            if not description.strip():
                st.error("Please enter an action description.")
            else:
                save_action(machine, category, priority, description.strip())
                st.success("Action saved to register.")
                st.rerun()

    st.markdown("#### Persistent Action Register")
    actions = load_actions()
    if not actions.empty:
        for _, alert in actions.iterrows():
            with st.container(border=True):
                c1, c2, c3 = st.columns([1, 2, 1])
                with c1:
                    st.markdown(f"**{alert['action_id']}**")
                    st.caption(alert["machine"])
                with c2:
                    st.markdown(f"**{alert['category']}**")
                    st.caption(alert["description"])
                    st.caption(
                        f"Priority: {alert['priority']} | Created: {alert['created']}"
                    )
                with c3:
                    options = ["Open", "Acknowledged", "In Progress", "Resolved"]
                    new_status = st.selectbox(
                        "Status",
                        options,
                        index=options.index(alert["status"]),
                        key=f"status_{alert['action_id']}",
                    )
                    if new_status != alert["status"]:
                        update_action(alert["action_id"], new_status)
                        st.rerun()

        st.download_button(
            "DOWNLOAD ACTION REGISTER",
            actions.to_csv(index=False),
            "nexus_ai_actions.csv",
            "text/csv",
        )
    else:
        st.info("No actions logged yet.")

# ============================================================
# 8. DATA MANAGEMENT
# ============================================================

elif page == "Data Management":
    st.markdown("### Data Management")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", len(df))
    c2.metric("Machines", total_machines)
    c3.metric("Risk Factors", len(WEIGHTS))
    c4.metric("ML Anomalies", int((df["ml_anomaly"] == "ANOMALY").sum()))

    st.markdown("#### Dataset Preview")
    st.dataframe(df.tail(50), use_container_width=True, hide_index=True)

    st.download_button(
        "EXPORT ANALYZED DATA",
        df.to_csv(index=False),
        "nexus_ai_analyzed.csv",
        "text/csv",
    )

    st.markdown("#### Risk Weight Configuration")
    weights_df = pd.DataFrame(
        {
            "Factor": WEIGHTS.keys(),
            "Weight (%)": [v * 100 for v in WEIGHTS.values()],
        }
    )
    st.dataframe(weights_df, use_container_width=True, hide_index=True)

# ============================================================
# FOOTER
# ============================================================

st.divider()
st.markdown(
    """
    <div style="text-align:center;color:#64748B;font-size:12px">
        NEXUS AI • Manufacturing Disruption Early Warning & Decision Support Platform
    </div>
    """,
    unsafe_allow_html=True,
)