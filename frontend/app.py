import os
import sys
import base64
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from auth import load_local_environment  # noqa: E402

load_local_environment()

from api_client import (
    DashboardAPIError,
    authenticate_dashboard,
    logout_dashboard,
    load_dashboard_snapshot,
    load_evaluation_summary,
    load_prediction_history,
)

API_BASE_URL = os.environ.get(
    "DATA_CENTER_API_URL",
    "http://127.0.0.1:8080",
).rstrip("/")
LOGIN_ART = base64.b64encode(
    (Path(__file__).resolve().parent / "cooling-room.svg").read_bytes()
).decode("ascii")


st.set_page_config(
    page_title="Neon Data Center Cooling Dashboard",
    page_icon="❄",
    layout="wide",
)

st.markdown(
    """
    <style>
    :html, body, [class*="css"] { font-family: "Segoe UI", sans-serif; }
    .stApp {
        background:
            radial-gradient(circle at 75% -10%, rgba(0, 198, 255, .18), transparent 28%),
            linear-gradient(135deg, #07112d 0%, #121642 50%, #071126 100%);
        color: #edf5ff;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(10, 25, 67, .98), rgba(7, 14, 45, .98));
        border-right: 1px solid rgba(81, 184, 255, .15);
    }
    [data-testid="stSidebar"] * { color: #eef6ff; }
    [data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }
    .block-container { padding: 1.2rem 1.5rem 2rem 1.5rem; max-width: 100%; }
    .topbar {
        height: 78px; display: flex; align-items: center; justify-content: space-between;
        border: 1px solid rgba(91, 180, 255, .16); border-radius: 16px;
        background: linear-gradient(90deg, rgba(15, 35, 91, .94), rgba(20, 34, 91, .78));
        box-shadow: 0 10px 36px rgba(0, 0, 0, .20); margin-bottom: 12px; padding: 10px 18px;
    }
    .brand { display: flex; align-items: center; gap: 14px; }
    .brand-mark {
        width: 48px; height: 48px; border-radius: 12px; display: grid; place-items: center;
        background: linear-gradient(135deg, #22c8ff, #6571ff); font-size: 25px;
        box-shadow: 0 0 22px rgba(63, 190, 255, .45);
    }
    .brand-title { font-size: 21px; font-weight: 800; line-height: 1.05; }
    .brand-sub { color: #a9b8db; font-size: 12px; margin-top: 5px; }
    .title { display: flex; flex-direction: column; }
    .title h1 {
        margin: 0; font-size: 30px; font-weight: 800; letter-spacing: -.5px;
        background: linear-gradient(90deg, #ecf8ff, #55d7ff);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .title p { margin: 2px 0 0; color: #bbcae9; font-size: 14px; }
    .date-box {
        border-radius: 10px; padding: 9px 12px; min-width: 150px;
        background: rgba(90, 111, 183, .16); border: 1px solid rgba(115, 177, 255, .12);
    }
    .date-box strong { display: block; font-size: 13px; }
    .date-box span { color: #a8b5d7; font-size: 11px; }
    .neon-card {
        border: 1px solid rgba(91, 169, 255, .22); border-radius: 14px;
        background: linear-gradient(135deg, rgba(25, 46, 111, .94), rgba(24, 31, 79, .96));
        box-shadow: 0 12px 28px rgba(2, 8, 31, .25);
        min-height: 115px; padding: 14px;
    }
    .metric-card {
        display: grid; grid-template-columns: 52px 1fr auto; gap: 10px; align-items: center;
        min-height: 82px;
    }
    .metric-icon {
        width: 48px; height: 48px; border-radius: 12px; display: grid; place-items: center;
        font-size: 24px; background: rgba(73, 177, 255, .12); color: #67d9ff;
    }
    .metric-label { color: #b7c5e5; font-size: 13px; }
    .metric-value { font-size: 23px; line-height: 1.1; font-weight: 800; color: #fff; margin-top: 5px; }
    .panel {
        border: 1px solid rgba(91, 169, 255, .20); border-radius: 14px;
        background: linear-gradient(145deg, rgba(22, 43, 104, .88), rgba(18, 26, 72, .96));
        box-shadow: 0 10px 28px rgba(2, 8, 31, .22); padding: 12px 14px;
    }
    .panel-title { color: #f4f8ff; font-size: 16px; font-weight: 800; margin: 0 0 8px; }
    .prediction-card {
        border: 1px solid rgba(174, 111, 255, .28); border-radius: 12px;
        background: linear-gradient(135deg, rgba(87, 51, 144, .42), rgba(32, 56, 121, .45));
        padding: 10px 12px;
    }
    .forecast-card {
        border-radius: 12px; text-align: center; padding: 12px 6px;
        border: 1px solid rgba(91, 218, 255, .24);
        background: linear-gradient(135deg, rgba(20, 132, 150, .38), rgba(38, 60, 124, .58));
    }
    .forecast-card.purple { background: linear-gradient(135deg, rgba(83, 75, 166, .50), rgba(57, 46, 121, .55)); }
    .forecast-card.magenta { background: linear-gradient(135deg, rgba(120, 58, 150, .48), rgba(66, 49, 135, .58)); }
    .forecast-card strong { display: block; font-size: 21px; margin-top: 5px; }
    .status {
        border-radius: 12px; padding: 16px; border: 1px solid rgba(62, 241, 178, .18);
        background: rgba(9, 37, 75, .82); text-align: center;
    }
    .status-dot {
        display: inline-grid; place-items: center; width: 38px; height: 38px;
        border-radius: 50%; background: #0fd2a1; color: #06382d; font-weight: 900;
    }
    div[data-testid="stMetric"] {
        background: rgba(0, 0, 0, 0); border: none; padding: 0;
    }
    div[data-testid="stMetric"] label, div[data-testid="stMetric"] div { color: #edf5ff; }
    .stButton > button {
        width: 100%; border: 0; border-radius: 10px; min-height: 48px;
        background: linear-gradient(90deg, #3b63f4, #6f43ed);
        color: white; font-weight: 800; box-shadow: 0 8px 24px rgba(91, 84, 242, .28);
    }
    .stButton > button:hover { color: white; border: 0; filter: brightness(1.08); }
    .insight {
        color: #bfcae7; font-size: 12px; margin: 7px 0;
    }
    .insight b { color: #55e0ff; }
    .small-note { color: #aeb9d6; font-size: 11px; }
    .signin-hero {
        min-height: 570px; height: 100%; padding: 28px;
        display: flex; flex-direction: column; justify-content: flex-end;
        border: 1px solid rgba(75, 186, 239, .22); border-radius: 18px;
        background: linear-gradient(140deg, #0b3152, #061126 70%);
        box-shadow: 0 20px 55px rgba(0,0,0,.24);
    }
    .signin-hero h2 { margin: 0; font-size: 32px; line-height: 1.08; }
    .signin-hero h2 span { color: #4bd8fa; }
    .signin-hero p { color: #c5d6e8; font-size: 12px; }
    .signin-feature {
        margin-top: 7px; padding: 10px 12px; border: 1px solid rgba(84,191,244,.24);
        border-radius: 9px; background: rgba(5,23,45,.76); color: #e4f2ff;
        font-size: 11px;
    }
    div[data-testid="stForm"] {
        border: 1px solid rgba(96,166,225,.29); border-radius: 17px;
        background: linear-gradient(150deg, rgba(25,52,83,.91), rgba(10,27,51,.94));
        padding: 22px;
    }
    div[data-testid="stTextInput"] input {
        border: 1px solid rgba(113,165,211,.32); border-radius: 8px;
        background: rgba(8,24,46,.72); color: #f3f8ff;
    }
    @media (max-width: 700px) {
        .signin-hero { min-height: 250px; margin-bottom: 12px; }
        .signin-hero h2 { font-size: 26px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

session_cookie = st.session_state.get("dashboard_cookie")
if not session_cookie:
    st.session_state.pop("dashboard_username", None)
    art_uri = f"data:image/svg+xml;base64,{LOGIN_ART}"
    visual_column, form_column = st.columns([1.1, 1])
    with visual_column:
        st.markdown(
            f"""
            <div class="signin-hero" style="background-image:
              linear-gradient(0deg, rgba(3,12,27,.92), rgba(4,17,36,.12) 90%),
              url('{art_uri}'), linear-gradient(140deg, #0b3152, #061126 70%)">
              <p style="color:#45d7f6;font-weight:800;letter-spacing:.15em">
                INTELLIGENT COOLING INSIGHTS
              </p>
              <h2>See the trend.<br><span>Plan ahead.</span></h2>
              <p>Temperature forecasting from historical data center sensor readings.</p>
              <div class="signin-feature">⌁ &nbsp; ANN temperature prediction</div>
              <div class="signin-feature">▥ &nbsp; 10, 30 and 60-minute forecasts</div>
              <div class="signin-feature">◉ &nbsp; Model comparison and evaluation</div>
              <div class="signin-feature">❄ &nbsp; Cooling risk indicators</div>
              <p>Historical dataset · Not connected to live telemetry</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with form_column:
        st.markdown(
            """
            <div style="text-align:center;margin:14px 0 20px;">
              <div style="font-size:38px;color:#55d7ff;">❄</div>
              <p style="color:#45d7f6;font-size:10px;font-weight:800;letter-spacing:.18em;">
                DATA CENTER COOLING
              </p>
              <h1 style="font-size:28px;margin:0;">Temperature <span style="color:#42d4f4;">Prediction</span></h1>
              <p style="color:#bbcee1;font-size:13px;">Forecasting system · ANN and Linear Regression</p>
            </div>
            <h2 style="margin:0 0 4px;">◉ Sign in</h2>
            <p style="color:#adc1d4;font-size:12px;">Enter your account details to continue.</p>
            """,
            unsafe_allow_html=True,
        )
        with st.form("dashboard_signin"):
            username = st.text_input("Username", value="gokul swain")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", use_container_width=True)
        st.caption("Secure session · Automatically expires after 8 hours")
        if submitted:
            try:
                st.session_state["dashboard_cookie"] = authenticate_dashboard(
                    API_BASE_URL,
                    username,
                    password,
                )
                st.session_state["dashboard_username"] = username.strip()
                st.rerun()
            except DashboardAPIError as error:
                st.error(str(error))
    st.stop()

session_cookie = st.session_state["dashboard_cookie"]


@st.cache_data(ttl=120, show_spinner=False)
def load_dashboard_snapshot_cached(base_url, cookie):
    return load_dashboard_snapshot(
        base_url,
        timeout=8,
        history_limit=7 * 24 * 6,
        cookie=cookie,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_evaluation_summary_cached(base_url, cookie):
    return load_evaluation_summary(base_url, timeout=8, cookie=cookie)


@st.cache_data(ttl=3600, show_spinner=False)
def load_prediction_history_cached(base_url, cookie):
    return load_prediction_history(base_url, timeout=8, cookie=cookie)


def temperature_chart(data):
    chart_data = data.tail(7 * 144).reset_index().rename(columns={"index": "timestamp"})
    chart_data["timestamp"] = pd.to_datetime(chart_data["timestamp"])

    inlet = alt.Chart(chart_data).mark_line(
        point=False,
        strokeWidth=2,
        color="#30bbed",
    ).encode(
        x=alt.X("timestamp:T", title=None),
        y=alt.Y("inlet:Q", title="Temperature (°C)", scale=alt.Scale(zero=False)),
        tooltip=["timestamp:T", alt.Tooltip("inlet:Q", format=".2f")],
    )
    outlet = alt.Chart(chart_data).mark_line(
        point=False,
        strokeWidth=2,
        color="#ff49c8",
    ).encode(
        x=alt.X("timestamp:T", title=None),
        y=alt.Y("outlet:Q", title="Temperature (°C)", scale=alt.Scale(zero=False)),
        tooltip=["timestamp:T", alt.Tooltip("outlet:Q", format=".2f")],
    )

    combined = alt.layer(inlet, outlet).resolve_scale(y="shared").properties(
        height=205,
        background="rgba(0,0,0,0)",
    ).configure_view(
        stroke=None,
    ).configure_axis(
        labelColor="#aeb9d6",
        titleColor="#aeb9d6",
        gridColor="rgba(130,160,220,.12)",
        domainColor="rgba(130,160,220,.18)",
    ).configure(
        background="rgba(0,0,0,0)",
    )
    return combined


def sensor_history_chart(data, feature, color):
    if data.empty:
        return None
    chart_data = (
        data[[feature]]
        .tail(7 * 144)
        .reset_index()
        .rename(columns={feature: "reading"})
    )
    return alt.Chart(chart_data).mark_line(
        point=False,
        strokeWidth=2,
        color=color,
    ).encode(
        x=alt.X("timestamp:T", title=None),
        y=alt.Y("reading:Q", title=None, scale=alt.Scale(zero=False)),
        tooltip=["timestamp:T", alt.Tooltip("reading:Q", format=".2f")],
    ).properties(
        height=160,
        background="rgba(0,0,0,0)",
    ).configure_view(stroke=None).configure_axis(
        labelColor="#aeb9d6",
        titleColor="#aeb9d6",
        gridColor="rgba(130,160,220,.12)",
        domainColor="rgba(130,160,220,.18)",
    )


def forecast_visualization_chart(data, forecasts):
    if data.empty or not forecasts:
        return None

    actual = (
        data[["outlet"]]
        .tail(7 * 144)
        .reset_index()
        .rename(columns={"outlet": "temperature"})
    )
    predicted = pd.DataFrame(
        [
            {
                "timestamp": forecast["timestamp"],
                "temperature": forecast["predicted_outlet"],
                "horizon": (
                    f'{forecast["horizon_minutes"]} min '
                    f'({forecast["model_name"]})'
                ),
                "model_name": forecast["model_name"],
            }
            for forecast in forecasts
        ]
    )

    actual_line = alt.Chart(actual).mark_line(
        strokeWidth=2,
        color="#41c4e9",
    ).encode(
        x=alt.X("timestamp:T", title=None),
        y=alt.Y("temperature:Q", title="Outlet temperature (°C)", scale=alt.Scale(zero=False)),
        tooltip=["timestamp:T", alt.Tooltip("temperature:Q", format=".2f")],
    )
    forecast_points = alt.Chart(predicted).mark_point(
        filled=True,
        size=110,
    ).encode(
        x=alt.X("timestamp:T", title=None),
        y=alt.Y("temperature:Q", title="Outlet temperature (°C)", scale=alt.Scale(zero=False)),
        color=alt.Color("horizon:N", title="Forecast model and horizon"),
        tooltip=[
            "timestamp:T",
            "horizon:N",
            "model_name:N",
            alt.Tooltip("temperature:Q", format=".2f"),
        ],
    )
    return alt.layer(actual_line, forecast_points).resolve_scale(
        y="shared",
    ).properties(
        height=220,
        background="rgba(0,0,0,0)",
    ).configure_view(stroke=None).configure_axis(
        labelColor="#aeb9d6",
        titleColor="#aeb9d6",
        gridColor="rgba(130,160,220,.12)",
        domainColor="rgba(130,160,220,.18)",
    )


def actual_vs_predicted_chart(predictions):
    chart_data = predictions.iloc[-600:].copy()
    chart_data = chart_data.melt(
        id_vars="timestamp",
        value_vars=["actual", "predicted"],
        var_name="Series",
        value_name="Temperature",
    )
    return alt.Chart(chart_data).mark_line(
        strokeWidth=2,
    ).encode(
        x=alt.X("timestamp:T", title=None),
        y=alt.Y("Temperature:Q", title="Temperature (°C)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "Series:N",
            scale=alt.Scale(
                domain=["actual", "predicted"],
                range=["#41c4e9", "#ffb52e"],
            ),
            legend=alt.Legend(title=None, orient="top", labelColor="#cbd6ef"),
        ),
        tooltip=["timestamp:T", "Series:N", alt.Tooltip("Temperature:Q", format=".2f")],
    ).properties(
        height=160,
        background="rgba(0,0,0,0)",
    ).configure_view(stroke=None).configure_axis(
        labelColor="#aeb9d6",
        titleColor="#aeb9d6",
        gridColor="rgba(130,160,220,.12)",
        domainColor="rgba(130,160,220,.18)",
    )


with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:10px;margin:8px 0 22px;">
          <div class="brand-mark" style="width:42px;height:42px;font-size:21px;">❄</div>
          <div><b>Data Center</b><br><b>Cooling AI</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Temperature Prediction",
            "Forecasting",
            "Model Analytics",
            "Sensor & Reports",
        ],
        label_visibility="collapsed",
    )
    st.caption(f"API: {API_BASE_URL}")
    st.caption(f"Signed in as {st.session_state.get('dashboard_username', 'user')}")
    if st.button("Sign out", use_container_width=True):
        try:
            logout_dashboard(API_BASE_URL, session_cookie)
        except DashboardAPIError:
            st.warning("The backend could not confirm sign-out.")
        st.session_state.pop("dashboard_cookie", None)
        st.session_state.pop("dashboard_username", None)
        st.cache_data.clear()
        st.rerun()
    if st.button("↻ Refresh sensor data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.markdown("<div style='height:180px'></div>", unsafe_allow_html=True)
    api_status = st.empty()


try:
    with st.spinner("Loading actual sensor readings and model forecasts..."):
        snapshot = load_dashboard_snapshot_cached(
            API_BASE_URL,
            session_cookie,
        )
except DashboardAPIError as error:
    if "HTTP 401" in str(error) or "returned 401" in str(error):
        st.session_state.pop("dashboard_cookie", None)
        st.session_state.pop("dashboard_username", None)
        st.rerun()
    api_status.error("Backend API unavailable")
    st.error(f"Unable to load dashboard data: {error}")
    st.info("Start the backend with `python backend/static_server.py`.")
    st.stop()

evaluations = None
evaluation_error = None
try:
    with st.spinner("Loading walk-forward evaluation metrics..."):
        evaluations = load_evaluation_summary_cached(
            API_BASE_URL,
            session_cookie,
        )
except DashboardAPIError as error:
    evaluation_error = str(error)

prediction_history = []
prediction_history_error = None
try:
    prediction_history = load_prediction_history_cached(
        API_BASE_URL,
        session_cookie,
    )
except DashboardAPIError as error:
    prediction_history_error = str(error)

api_status.markdown(
    '<div class="status"><span class="status-dot">✓</span>'
    '<div style="margin-top:8px;"><b>Backend API</b><br>'
    '<span style="color:#57efb4;font-weight:800;">Connected</span></div></div>',
    unsafe_allow_html=True,
)

dashboard = snapshot["dashboard"]
history = snapshot["history"]
forecasts = snapshot["forecasts"]
ann_prediction = snapshot["ann_prediction"]
latest_timestamp = dashboard["timestamp"]
if history:
    data = pd.DataFrame(history).set_index("timestamp").sort_index()
else:
    data = pd.DataFrame(
        columns=["inlet", "outlet", "power"],
        index=pd.DatetimeIndex([], name="timestamp"),
    )

if page == "Temperature Prediction":
    st.markdown(
        f"""
        <div class="topbar">
          <div class="brand">
            <div class="brand-mark">❄</div>
            <div><div class="brand-title">Data Center<br>Cooling AI</div></div>
          </div>
          <div class="title">
            <h1>Temperature Prediction</h1>
            <p>ANN next-step estimate and timestamp-based Linear Regression forecasts</p>
          </div>
          <div class="date-box">
            <strong>Historical input</strong>
            <span>Latest observation: {latest_timestamp.strftime("%Y-%m-%d %H:%M")}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        f"Forecasts use {len(snapshot['observations'])} actual observations, "
        "10 minutes apart. The source dataset ends on 2019-12-31; this is not "
        "a live telemetry feed."
    )
    if st.button("↻ Refresh prediction"):
        st.cache_data.clear()
        st.rerun()

    input_metrics = st.columns(4)
    input_metrics[0].metric("ANN input window", f"{len(snapshot['observations'])} readings")
    input_metrics[1].metric("Latest inlet", f'{dashboard["inlet"]:.2f} °C')
    input_metrics[2].metric("Latest outlet", f'{dashboard["outlet"]:.2f} °C')
    input_metrics[3].metric("Latest power", f'{dashboard["power"]:.2f} W')

    st.subheader("Predicted outlet temperature")
    st.caption(
        f"Input window ends {latest_timestamp:%Y-%m-%d %H:%M}; "
        f"the 10-minute target is {ann_prediction['timestamp']:%Y-%m-%d %H:%M}."
    )
    ann_column, *horizon_columns = st.columns(4)
    ann_column.metric(
        "ANN · 10 minutes",
        f'{ann_prediction["predicted_outlet"]:.2f} °C',
        ann_prediction["model_name"],
    )
    horizon_metrics = {
        row["horizon_minutes"]: row
        for row in (evaluations["multi_step"] if evaluations else [])
        if row["model"] == "Linear Regression"
    }
    for column, forecast in zip(horizon_columns, forecasts):
        validation = horizon_metrics.get(forecast["horizon_minutes"])
        delta = (
            f'MAE {validation["mae"]:.4f} °C'
            if validation
            else forecast["model_name"]
        )
        column.metric(
            f'{forecast["horizon_minutes"]}-minute · {forecast["model_name"]}',
            f'{forecast["predicted_outlet"]:.2f} °C',
            delta,
        )
        column.caption(f'Target: {forecast["timestamp"]:%Y-%m-%d %H:%M}')

    st.subheader("ANN holdout evaluation")
    ann_metrics = next(
        (
            row for row in (evaluations["model_comparison"] if evaluations else [])
            if row["model"] == "ANN MLP"
        ),
        None,
    )
    if ann_metrics:
        metric_columns = st.columns(3)
        metric_columns[0].metric("Walk-forward MAE", f'{ann_metrics["mae"]:.4f} °C')
        metric_columns[1].metric("Walk-forward RMSE", f'{ann_metrics["rmse"]:.4f} °C')
        metric_columns[2].metric("Walk-forward R²", f'{ann_metrics["r2"]:.4f}')
        st.caption(
            f'{evaluations["evaluation_method"]} '
            f'{evaluations["fold_count"]} folds; '
            f'{evaluations["test_period_start"]:%Y-%m-%d} to '
            f'{evaluations["test_period_end"]:%Y-%m-%d}.'
        )
    elif evaluation_error:
        st.warning(f"Validation metrics unavailable: {evaluation_error}")
    else:
        st.info("No ANN validation metrics are currently available.")

    st.subheader("Latest actual input observations")
    st.dataframe(
        pd.DataFrame(snapshot["observations"]).rename(
            columns={
                "timestamp": "Timestamp",
                "inlet": "Inlet (°C)",
                "outlet": "Outlet (°C)",
                "power": "Power (W)",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    risk = ann_prediction["risk"]
    st.subheader("Cooling threshold assessment")
    st.write(f'Classification: **{risk["classification"]}**')
    st.caption(risk["reason"])
    if risk["thresholds"]:
        st.warning(
            "The configured thresholds are provisional only, not facility-validated."
        )
    else:
        st.info("No engineering limits are configured; risk remains unclassified.")
    if prediction_history:
        st.subheader("Actual vs predicted on held-out historical data")
        st.altair_chart(
            actual_vs_predicted_chart(pd.DataFrame(prediction_history)),
            use_container_width=True,
        )
    st.stop()


if page == "Forecasting":
    st.markdown(
        """
        <div class="topbar">
          <div class="brand"><div class="brand-mark">◷</div>
            <div><div class="brand-title">Data Center<br>Cooling AI</div></div>
          </div>
          <div class="title"><h1>Forecasting</h1>
            <p>Direct 10-, 30-, and 60-minute outlet-temperature forecasts</p>
          </div>
          <div class="date-box"><strong>Historical forecasting</strong>
            <span>Dataset observations only</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "These direct-horizon values use the latest 12 chronological observations "
        "(exactly 10 minutes apart) and trained Linear Regression artifacts."
    )
    forecast_chart = forecast_visualization_chart(data, forecasts)
    if forecast_chart:
        st.altair_chart(forecast_chart, use_container_width=True)

    cards = st.columns(3)
    styles = {10: "", 30: "purple", 60: "magenta"}
    for column, forecast in zip(cards, forecasts):
        horizon = forecast["horizon_minutes"]
        metrics = next(
            (
                row for row in (evaluations["multi_step"] if evaluations else [])
                if row["horizon_minutes"] == horizon
                and row["model"] == forecast["model_name"]
            ),
            None,
        )
        with column:
            st.markdown(
                f'<div class="forecast-card {styles[horizon]}">◷ {horizon}-minute horizon'
                f'<strong>{forecast["predicted_outlet"]:.2f} °C</strong>'
                f'<span style="font-size:11px">{forecast["model_name"]}<br>'
                f'Target: {forecast["timestamp"]:%Y-%m-%d %H:%M}</span></div>',
                unsafe_allow_html=True,
            )
            if metrics:
                st.metric("Walk-forward MAE", f'{metrics["mae"]:.4f} °C')
                st.caption(
                    f'RMSE {metrics["rmse"]:.4f} °C · R² {metrics["r2"]:.4f}'
                )
            else:
                st.caption("Walk-forward metrics unavailable")

    st.subheader("Forecast inputs")
    st.dataframe(
        pd.DataFrame(snapshot["observations"]).rename(
            columns={
                "timestamp": "Timestamp",
                "inlet": "Inlet (°C)",
                "outlet": "Outlet (°C)",
                "power": "Power (W)",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.stop()


if page == "Model Analytics":
    st.markdown(
        """
        <div class="topbar">
          <div class="brand"><div class="brand-mark">▥</div>
            <div><div class="brand-title">Data Center<br>Cooling AI</div></div>
          </div>
          <div class="title"><h1>Model Analytics</h1>
            <p>Chronological validation and model comparison</p>
          </div>
          <div class="date-box"><strong>Walk-forward testing</strong>
            <span>No shuffled train/test split</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if evaluations:
        st.info(
            f'{evaluations["evaluation_method"]} · {evaluations["fold_count"]} folds · '
            f'Test period {evaluations["test_period_start"]:%Y-%m-%d} to '
            f'{evaluations["test_period_end"]:%Y-%m-%d}'
        )
        comparison = pd.DataFrame(evaluations["model_comparison"]).rename(
            columns={
                "model": "Model",
                "mae": "MAE (°C)",
                "rmse": "RMSE (°C)",
                "r2": "R²",
            }
        )
        st.subheader("Baseline model comparison")
        st.dataframe(
            comparison.style.format(
                {"MAE (°C)": "{:.4f}", "RMSE (°C)": "{:.4f}", "R²": "{:.4f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )

        st.subheader("Direct-horizon comparison")
        horizon_frame = pd.DataFrame(evaluations["multi_step"]).rename(
            columns={
                "horizon_minutes": "Horizon (min)",
                "model": "Model",
                "mae": "MAE (°C)",
                "rmse": "RMSE (°C)",
                "r2": "R²",
            }
        )
        st.dataframe(
            horizon_frame.style.format(
                {"MAE (°C)": "{:.4f}", "RMSE (°C)": "{:.4f}", "R²": "{:.4f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )

        best = comparison.sort_values("MAE (°C)").iloc[0]
        st.subheader("Interpretation")
        st.success(
            f'{best["Model"]} has the lowest recorded baseline MAE '
            f'({best["MAE (°C)"]:.4f} °C) in this evaluation.'
        )
        st.caption(
            "MAE measures average absolute error, RMSE penalizes larger errors, "
            "and R² indicates variance explained. Historical metrics are not "
            "guarantees of future equipment performance."
        )
    elif evaluation_error:
        st.error(f"Model analytics unavailable: {evaluation_error}")
    else:
        st.warning("No evaluation data is available.")
    st.stop()


if page == "Sensor & Reports":
    st.markdown(
        """
        <div class="topbar">
          <div class="brand"><div class="brand-mark">◉</div>
            <div><div class="brand-title">Data Center<br>Cooling AI</div></div>
          </div>
          <div class="title"><h1>Sensor Monitoring & Reports</h1>
            <p>Latest aggregate readings, data coverage, and downloadable results</p>
          </div>
          <div class="date-box"><strong>Historical telemetry</strong>
            <span>Observations end 2019-12-31</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    sensor_columns = st.columns(3)
    sensor_cards = [
        ("Inlet temperature", dashboard["inlet"], "°C"),
        ("Outlet temperature", dashboard["outlet"], "°C"),
        ("Power consumption", dashboard["power"], "W"),
    ]
    for column, (label, value, unit) in zip(sensor_columns, sensor_cards):
        column.metric(label, f"{value:.2f} {unit}")
    st.caption(
        f'Latest observation timestamp: {latest_timestamp:%Y-%m-%d %H:%M}'
    )

    st.subheader("Recent sensor history")
    history_table = pd.DataFrame(history).rename(
        columns={
            "timestamp": "Timestamp",
            "inlet": "Inlet (°C)",
            "outlet": "Outlet (°C)",
            "power": "Power (W)",
        }
    )
    st.dataframe(history_table, hide_index=True, use_container_width=True)

    st.subheader("Reports")
    report_columns = st.columns(3)
    report_columns[0].download_button(
        "Download sensor history CSV",
        history_table.to_csv(index=False).encode("utf-8"),
        "sensor_history.csv",
        "text/csv",
        use_container_width=True,
    )
    if prediction_history:
        prediction_table = pd.DataFrame(prediction_history)
        report_columns[1].download_button(
            "Download ANN predictions CSV",
            prediction_table.to_csv(index=False).encode("utf-8"),
            "ann_holdout_predictions.csv",
            "text/csv",
            use_container_width=True,
        )
    if evaluations:
        report_columns[2].download_button(
            "Download model metrics CSV",
            pd.DataFrame(evaluations["model_comparison"]).to_csv(index=False).encode("utf-8"),
            "model_comparison.csv",
            "text/csv",
            use_container_width=True,
        )

    st.subheader("Data and system information")
    st.markdown(
        """
        - **Dataset:** historical aggregated sensor readings  
        - **Aggregation:** mean of numeric sensor columns per timestamp  
        - **Forecast method:** ANN MLP and direct horizon Linear Regression  
        - **Validation:** expanding chronological walk-forward evaluation  
        - **Live status:** this project is not connected to live telemetry
        """
    )
    st.stop()


st.markdown(
    f"""
    <div class="topbar">
      <div class="brand">
        <div class="brand-mark">❄</div>
        <div>
          <div class="brand-title">Data Center<br>Cooling AI</div>
        </div>
      </div>
      <div class="title">
        <h1>Data Center Cooling Temperature Prediction</h1>
        <p>Historical sensor data · Not connected to a live sensor feed</p>
      </div>
      <div class="date-box">
        <strong>📅 {latest_timestamp.strftime("%b %d, %Y")}</strong>
        <span>Latest available: {latest_timestamp.strftime("%Y-%m-%d %H:%M")} (historical)</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


metric_columns = st.columns(4)
metric_cards = [
    ("▦", "ANN Input Window", f'{len(snapshot["observations"])} observations'),
    ("♨", "Latest Inlet Temperature", f'{dashboard["inlet"]:,.2f} °C'),
    ("♨", "Latest Outlet Temperature", f'{dashboard["outlet"]:,.2f} °C'),
    ("ϟ", "Power Consumption", f'{dashboard["power"]:,.2f} W'),
]

for column, (icon, label, value) in zip(metric_columns, metric_cards):
    column.markdown(
        f"""
        <div class="neon-card metric-card">
          <div class="metric-icon">{icon}</div>
          <div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


row1_left, row1_right = st.columns([1.65, 1])

with row1_left:
    st.markdown('<div class="panel"><p class="panel-title">↗ Temperature Trend (Inlet vs Outlet)</p>',
                unsafe_allow_html=True)
    if data.empty:
        st.info("No sensor history is available from the API.")
    else:
        st.altair_chart(temperature_chart(data), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with row1_right:
    st.markdown('<div class="panel"><p class="panel-title">◎ Temperature Prediction</p>',
                unsafe_allow_html=True)
    input_col, result_col = st.columns([1.35, 1])
    with input_col:
        st.markdown(
            f'<div class="prediction-card">♨ Inlet temperature (°C)<br>'
            f'<b>{dashboard["inlet"]:,.2f}</b></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="prediction-card" style="margin-top:8px;">♨ Outlet temperature (°C)<br>'
            f'<b>{dashboard["outlet"]:,.2f}</b></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="prediction-card" style="margin-top:8px;">ϟ Power consumption (W)<br>'
            f'<b>{dashboard["power"]:,.2f}</b></div>',
            unsafe_allow_html=True,
        )
    with result_col:
        st.markdown(
            f"""
            <div style="height:100%;min-height:170px;display:grid;place-items:center;
                        border:1px solid rgba(255,255,255,.10);border-radius:12px;
                        background:rgba(88,58,132,.22);text-align:center;">
              <div>
                <div style="font-size:25px;">♨</div>
                <div style="color:#bfc9e5;font-size:12px;">ANN · 10-minute<br>outlet prediction</div>
                <div style="font-size:27px;font-weight:800;color:#fff;margin-top:5px;">
                  {ann_prediction["predicted_outlet"]:.2f} °C
                </div>
                <div style="color:#aeb9d6;font-size:10px;margin-top:6px;">
                  {ann_prediction["timestamp"].strftime("%Y-%m-%d %H:%M")}
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if st.button("↻ Refresh prediction"):
        st.cache_data.clear()
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


row2_left, row2_right = st.columns([1.65, 1])

with row2_left:
    st.markdown('<div class="panel"><p class="panel-title">◎ Actual vs Predicted Outlet Temperature (ANN · 10-minute holdout)</p>',
                unsafe_allow_html=True)
    if prediction_history:
        predictions = pd.DataFrame(prediction_history)
        st.altair_chart(actual_vs_predicted_chart(predictions), use_container_width=True)
        st.caption("Actual and ANN predictions are from the held-out evaluation period; timestamps are dataset timestamps.")
    elif prediction_history_error:
        st.warning(f"ANN holdout series unavailable: {prediction_history_error}")
    else:
        st.info("The API has no held-out ANN predictions to display.")
    st.markdown("</div>", unsafe_allow_html=True)

with row2_right:
    st.markdown('<div class="panel"><p class="panel-title">▣ Multi-Step Forecasting</p>',
                unsafe_allow_html=True)
    cards = st.columns(3)
    styles = {10: "", 30: "purple", 60: "magenta"}
    for column, forecast in zip(cards, forecasts):
        horizon = forecast["horizon_minutes"]
        metrics = None
        if evaluations:
            metrics = next(
                (
                    row for row in evaluations["multi_step"]
                    if row["horizon_minutes"] == horizon
                    and row["model"] == forecast["model_name"]
                ),
                None,
            )
        validation = (
            f'Walk-forward MAE {metrics["mae"]:.4f} °C'
            if metrics else "Validation metrics unavailable"
        )
        column.markdown(
            f'<div class="forecast-card {styles[horizon]}">◷ {horizon} Minutes'
            f'<strong>{forecast["predicted_outlet"]:.2f} °C</strong>'
            f'<span style="font-size:10px">Status: available · {forecast["model_name"]}<br>'
            f'Forecast: {forecast["timestamp"].strftime("%Y-%m-%d %H:%M")}<br>'
            f'{validation}</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="panel"><p class="panel-title">▤ Actual Sensor History</p>',
            unsafe_allow_html=True)
history_columns = st.columns(3)
history_specs = [
    ("inlet", "Inlet temperature (°C)", "#41c4e9"),
    ("outlet", "Outlet temperature (°C)", "#a78bfa"),
    ("power", "Power consumption (W)", "#f5a623"),
]
for column, (feature, title, color) in zip(history_columns, history_specs):
    with column:
        st.markdown(f"**{title}**")
        chart = sensor_history_chart(data, feature, color)
        if chart is None:
            st.info("No observations available.")
        else:
            st.altair_chart(chart, use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="panel"><p class="panel-title">↗ Actual Outlet History and Forecasts</p>',
            unsafe_allow_html=True)
forecast_chart = forecast_visualization_chart(data, forecasts)
if forecast_chart is None:
    st.info("Forecast values are available, but actual history is empty.")
else:
    st.altair_chart(forecast_chart, use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)


row3_left, row3_right = st.columns([1.25, 1])

with row3_left:
    st.markdown('<div class="panel"><p class="panel-title">▥ Model Performance (walk-forward averages)</p>',
                unsafe_allow_html=True)
    if evaluations:
        st.caption(
            f'{evaluations["evaluation_method"]} '
            f'{evaluations["fold_count"]} folds; '
            f'test period {evaluations["test_period_start"]:%Y-%m-%d} to '
            f'{evaluations["test_period_end"]:%Y-%m-%d}. Target: {evaluations["target"]}.'
        )
        comparison_frame = pd.DataFrame(evaluations["model_comparison"]).rename(
            columns={
                "model": "Model",
                "mae": "MAE (°C)",
                "rmse": "RMSE (°C)",
                "r2": "R²",
            }
        )
        st.dataframe(
            comparison_frame.style.format(
                {"MAE (°C)": "{:.4f}", "RMSE (°C)": "{:.4f}", "R²": "{:.4f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )
    elif evaluation_error:
        st.warning(f"Model evaluation metrics unavailable: {evaluation_error}")
    else:
        st.info("No evaluation results are available from the backend.")
    st.markdown("</div>", unsafe_allow_html=True)

with row3_right:
    st.markdown('<div class="panel"><p class="panel-title">△ Cooling Risk Analysis (provisional)</p>',
                unsafe_allow_html=True)
    risk = ann_prediction["risk"]
    risk_columns = st.columns(3)
    risk_columns[0].metric("Observed outlet", f'{risk["observed_outlet"]:.2f} °C')
    risk_columns[1].metric("ANN prediction", f'{risk["predicted_outlet"]:.2f} °C')
    risk_columns[2].metric(
        "Difference",
        f'{risk["temperature_difference"]:+.2f} °C',
    )
    st.markdown(f'**Classification:** {risk["classification"]}')
    st.caption(risk["reason"])
    if risk["thresholds"]:
        st.caption(
            "Provisional limits only: "
            f'warning {risk["thresholds"]["warning_c"]:.2f} °C; '
            f'critical {risk["thresholds"]["critical_c"]:.2f} °C. '
            "This is not an equipment-failure prediction."
        )
    else:
        st.info("No validated engineering limits are configured; risk remains unclassified.")
    st.markdown("</div>", unsafe_allow_html=True)

row4_left, row4_right = st.columns([1.25, 1])

with row4_left:
    st.markdown('<div class="panel"><p class="panel-title">◉ Sensor Monitoring (historical aggregates)</p>',
                unsafe_allow_html=True)
    sensor_frame = pd.DataFrame(
        [
            {
                "Aggregated channel": "Inlet temperature mean",
                "Latest reading": f'{dashboard["inlet"]:.2f} °C',
                "Data status": "Available",
                "Observed at": latest_timestamp.strftime("%Y-%m-%d %H:%M"),
            },
            {
                "Aggregated channel": "Outlet temperature mean",
                "Latest reading": f'{dashboard["outlet"]:.2f} °C',
                "Data status": "Available",
                "Observed at": latest_timestamp.strftime("%Y-%m-%d %H:%M"),
            },
            {
                "Aggregated channel": "Power consumption mean",
                "Latest reading": f'{dashboard["power"]:.2f} W',
                "Data status": "Available",
                "Observed at": latest_timestamp.strftime("%Y-%m-%d %H:%M"),
            },
        ]
    )
    st.dataframe(sensor_frame, hide_index=True, use_container_width=True)
    st.caption(
        "Values are actual dataset aggregates. Individual sensor names and "
        "per-sensor missingness are not exposed by the current preprocessing API."
    )
    st.markdown("</div>", unsafe_allow_html=True)

with row4_right:
    st.markdown('<div class="panel"><p class="panel-title">▤ Horizon Evaluation</p>',
                unsafe_allow_html=True)
    if evaluations:
        horizon_frame = pd.DataFrame(evaluations["multi_step"]).rename(
            columns={
                "horizon_minutes": "Horizon (min)",
                "model": "Model",
                "mae": "MAE (°C)",
                "rmse": "RMSE (°C)",
                "r2": "R²",
            }
        )
        st.dataframe(
            horizon_frame.style.format(
                {"MAE (°C)": "{:.4f}", "RMSE (°C)": "{:.4f}", "R²": "{:.4f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )
    elif evaluation_error:
        st.warning(f"Horizon evaluation metrics unavailable: {evaluation_error}")
    else:
        st.info("No horizon evaluation results are available.")
    st.markdown("</div>", unsafe_allow_html=True)