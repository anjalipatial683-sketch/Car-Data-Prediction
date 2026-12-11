import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AutoValue | Car Price Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- THEME / CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0b1020; color: #edf2ff; }
[data-testid="stSidebar"] { background: #10182b; border-right: 1px solid #26324b; }
[data-testid="stSidebar"] * { color: #eaf0ff !important; }
.hero {
  padding: 28px 32px; border-radius: 22px;
  background: linear-gradient(115deg,#172b4d 0%,#173f55 52%,#14635e 100%);
  border: 1px solid rgba(140,220,220,.22); margin-bottom: 22px;
}
.eyebrow { color:#8ee7d5; text-transform:uppercase; letter-spacing:2px; font-size:11px; font-weight:800; }
.hero h1 { color:#fff; font-family:Manrope,sans-serif; font-size:36px; margin:7px 0 5px; }
.hero p { color:#c6d8e8; margin:0; font-size:14px; }
.metric {
  background: linear-gradient(145deg,#151f35,#111a2c);
  border:1px solid #283752; border-radius:17px; padding:18px 20px;
}
.metric-label { color:#9aacc8; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:1px; }
.metric-value { color:#fff; font-size:27px; font-weight:800; margin-top:7px; }
.metric-note { color:#7f91ad; font-size:11px; margin-top:4px; }
.panel {
  background:#111a2c; border:1px solid #263650; border-radius:18px;
  padding:20px 22px; margin:8px 0 16px;
}
.section-title { color:#f3f6ff; font-size:20px; font-weight:800; margin:4px 0 3px; }
.section-sub { color:#91a3bf; font-size:12px; margin-bottom:14px; }
div.stButton > button {
  background:linear-gradient(100deg,#20b7a4,#39d0b7); color:#071a24;
  border:0; border-radius:12px; padding: .65rem 1.2rem; font-weight:800;
}
div.stButton > button:hover { background:#6ce4d2; color:#071a24; border:0; }
div[data-testid="stMetric"] { background:#151f35; border:1px solid #293953; padding:14px; border-radius:14px; }
.stTabs [data-baseweb="tab"] { color:#b8c7df; }
small, .muted { color:#91a3bf; }
</style>
""", unsafe_allow_html=True)

# ---------------- DATA + MODEL ----------------
@st.cache_data
def load_data():
    return pd.read_csv("cardata.csv")

@st.cache_resource
def train_model(data):
    features = ["Year", "Present_Price", "Kms_Driven"]
    X = data[features]
    y = data["Selling_Price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return model, X_test, y_test, predictions

try:
    df = load_data()
except FileNotFoundError:
    st.error("cardata.csv file nahi mili. app.py aur cardata.csv ko ek hi folder mein rakhein.")
    st.stop()

required = ["Year", "Selling_Price", "Present_Price", "Kms_Driven"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error(f"CSV mein required columns nahi mile: {', '.join(missing)}")
    st.stop()

model, X_test, y_test, y_pred = train_model(df)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🚘 AutoValue")
    st.caption("CAR PRICE INTELLIGENCE")
    st.divider()
    page = st.radio("NAVIGATION", ["Overview", "Price Predictor", "Explore Dataset", "Model Insights"])
    st.divider()
    st.markdown("**MODEL**")
    st.success("Linear Regression · Ready")
    st.caption("Inputs used: Year, Present Price, KMs Driven")
    st.markdown("---")
    st.caption("Built with Python · Streamlit · Scikit-learn")

# ---------------- HELPERS ----------------
def metric_card(label, value, note):
    st.markdown(
        f'<div class="metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True
    )

def chart_style(ax):
    ax.set_facecolor("#111a2c")
    ax.tick_params(colors="#aebbd0")
    ax.xaxis.label.set_color("#aebbd0")
    ax.yaxis.label.set_color("#aebbd0")
    ax.title.set_color("#f3f6ff")
    for spine in ax.spines.values():
        spine.set_color("#34445f")
    ax.grid(alpha=.15, color="#aebbd0")

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
 <div class="eyebrow">AUTOMOTIVE ANALYTICS • MACHINE LEARNING</div>
 <h1>Know Your Car's Worth.</h1>
 <p>A clean, data-driven view of the used-car market — explore trends and estimate a car's resale value.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- OVERVIEW ----------------
if page == "Overview":
    st.markdown('<div class="section-title">Market snapshot</div><div class="section-sub">A quick overview of the uploaded car dataset.</div>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("Cars in dataset", f"{len(df):,}", "Total records")
    with c2: metric_card("Average selling price", f"₹{df.Selling_Price.mean():.2f} L", "Across all listed cars")
    with c3: metric_card("Average present price", f"₹{df.Present_Price.mean():.2f} L", "Original/current listed price")
    with c4: metric_card("Model R²", f"{r2:.3f}", "Test-set performance")

    left,right = st.columns([1.35,1])
    with left:
        st.markdown('<div class="panel"><div class="section-title">Selling price distribution</div><div class="section-sub">How resale prices are spread across the dataset.</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8,3.5))
        fig.patch.set_facecolor("#111a2c")
        ax.hist(df["Selling_Price"], bins=24, color="#35c6b1", edgecolor="#d9fff8", alpha=.9)
        ax.set_xlabel("Selling Price (₹ lakh)"); ax.set_ylabel("Number of cars")
        chart_style(ax); st.pyplot(fig, use_container_width=True); plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel"><div class="section-title">Fuel type mix</div><div class="section-sub">Share of cars by fuel category.</div>', unsafe_allow_html=True)
        if "Fuel_Type" in df.columns:
            counts = df["Fuel_Type"].value_counts()
            fig, ax = plt.subplots(figsize=(5,3.5))
            fig.patch.set_facecolor("#111a2c")
            ax.pie(counts.values, labels=counts.index, autopct="%1.0f%%",
                   textprops={"color":"white"}, startangle=90,
                   colors=["#35c6b1","#4c83d8","#f0b45a","#a78bfa"][:len(counts)])
            ax.set_facecolor("#111a2c")
            st.pyplot(fig, use_container_width=True); plt.close(fig)
        else:
            st.info("Fuel_Type column is not available.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel"><div class="section-title">Dataset preview</div><div class="section-sub">First five records from cardata.csv.</div>', unsafe_allow_html=True)
    st.dataframe(df.head(), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- PREDICTOR ----------------
elif page == "Price Predictor":
    st.markdown('<div class="section-title">Used-car price estimator</div><div class="section-sub">Enter the three inputs used by your notebook’s Linear Regression model.</div>', unsafe_allow_html=True)
    form_col, result_col = st.columns([1,1.1], gap="large")
    with form_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### 🚗 Car details")
        min_year = int(df["Year"].min())
        max_year = int(df["Year"].max())
        year = st.slider("Manufacturing year", min_year, max_year, min(max_year, 2015))
        present_price = st.number_input("Present price (₹ lakh)", min_value=0.1, max_value=500.0, value=5.0, step=0.1)
        kms = st.number_input("Kilometres driven", min_value=0, max_value=1000000, value=30000, step=1000)
        predict_clicked = st.button("✨ Estimate resale price", use_container_width=True)
        st.caption("The estimate is based on the trained model and these three features only.")
        st.markdown("</div>", unsafe_allow_html=True)
    with result_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Your estimated value")
        if predict_clicked:
            new_car = pd.DataFrame([{
                "Year": year, "Present_Price": present_price, "Kms_Driven": kms
            }])
            estimate = float(model.predict(new_car)[0])
            st.markdown(f'<div style="font-size:42px;font-weight:800;color:#63e0cc;margin:18px 0 4px;">₹ {estimate:.2f} Lakh</div>', unsafe_allow_html=True)
            st.caption("Predicted selling price")
            st.divider()
            a,b = st.columns(2)
            a.metric("Model average error (MAE)", f"₹{mae:.2f} L")
            b.metric("Test R² score", f"{r2:.3f}")
            st.info("This is a model-based estimate, not a guaranteed market offer. Actual resale value can vary.")
        else:
            st.markdown('<div style="padding:35px 8px;text-align:center;color:#9aacc8;"><div style="font-size:48px;">✦</div><h3 style="color:#edf2ff;">Ready when you are</h3>Fill in the car details and click Estimate resale price.</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------- DATASET ----------------
elif page == "Explore Dataset":
    st.markdown('<div class="section-title">Explore the data</div><div class="section-sub">Filter, inspect and understand the records in cardata.csv.</div>', unsafe_allow_html=True)
    f1,f2,f3 = st.columns(3)
    with f1:
        if "Fuel_Type" in df.columns:
            fuel = st.multiselect("Fuel type", sorted(df.Fuel_Type.dropna().unique()), default=sorted(df.Fuel_Type.dropna().unique()))
        else: fuel = []
    with f2:
        if "Transmission" in df.columns:
            trans = st.multiselect("Transmission", sorted(df.Transmission.dropna().unique()), default=sorted(df.Transmission.dropna().unique()))
        else: trans = []
    with f3:
        price_range = st.slider("Selling price range (₹ lakh)", float(df.Selling_Price.min()), float(df.Selling_Price.max()), (float(df.Selling_Price.min()),float(df.Selling_Price.max())))
    filtered = df.copy()
    if fuel and "Fuel_Type" in filtered: filtered = filtered[filtered.Fuel_Type.isin(fuel)]
    if trans and "Transmission" in filtered: filtered = filtered[filtered.Transmission.isin(trans)]
    filtered = filtered[filtered.Selling_Price.between(*price_range)]
    st.caption(f"Showing {len(filtered):,} of {len(df):,} cars")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download filtered CSV", filtered.to_csv(index=False).encode("utf-8"), "filtered_cardata.csv", "text/csv")

# ---------------- MODEL INSIGHTS ----------------
elif page == "Model Insights":
    st.markdown('<div class="section-title">How the model performs</div><div class="section-sub">Evaluation follows the Linear Regression workflow in your notebook: 80/20 split and random_state=42.</div>', unsafe_allow_html=True)
    a,b,c = st.columns(3)
    with a: metric_card("Mean Absolute Error", f"₹{mae:.2f} L", "Average absolute prediction error")
    with b: metric_card("R² score", f"{r2:.3f}", "Closer to 1 generally indicates a better fit")
    with c: metric_card("Test records", f"{len(y_test)}", "20% held-out test data")

    left,right = st.columns(2)
    with left:
        st.markdown('<div class="panel"><div class="section-title">Actual vs predicted</div><div class="section-sub">Points closer to the diagonal indicate closer predictions.</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6,4)); fig.patch.set_facecolor("#111a2c")
        ax.scatter(y_test, y_pred, alpha=.75, color="#35c6b1", edgecolors="white", linewidths=.3)
        lo=min(float(y_test.min()),float(np.min(y_pred))); hi=max(float(y_test.max()),float(np.max(y_pred)))
        ax.plot([lo,hi],[lo,hi],"--",color="#f0b45a")
        ax.set_xlabel("Actual price (₹ lakh)"); ax.set_ylabel("Predicted price (₹ lakh)")
        chart_style(ax); st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel"><div class="section-title">Feature coefficients</div><div class="section-sub">Direction and size of each model coefficient.</div>', unsafe_allow_html=True)
        coef = pd.Series(model.coef_, index=["Year","Present_Price","Kms_Driven"]).sort_values()
        fig, ax = plt.subplots(figsize=(6,4)); fig.patch.set_facecolor("#111a2c")
        ax.barh(coef.index,coef.values,color="#35c6b1")
        ax.set_xlabel("Coefficient"); chart_style(ax)
        st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    compare = pd.DataFrame({"Actual": y_test.values, "Predicted": np.round(y_pred,2)})
    compare["Error"] = np.round(compare["Actual"]-compare["Predicted"],2)
    st.markdown('<div class="panel"><div class="section-title">Prediction check</div><div class="section-sub">Actual and predicted values for the held-out test records.</div>', unsafe_allow_html=True)
    st.dataframe(compare.head(20),use_container_width=True,hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div style='text-align:center;color:#71829e;font-size:11px;padding:22px 0 8px;'>AUTOVALUE • CAR PRICE INTELLIGENCE &nbsp; | &nbsp; Linear Regression project</div>", unsafe_allow_html=True)
