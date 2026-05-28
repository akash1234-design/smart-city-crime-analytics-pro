import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

st.set_page_config(page_title="Smart City Crime Analytics Pro", layout="wide", page_icon="🚨")
st.markdown("<h1 style='text-align:center'>🚨 Smart City Crime & Safety Analytics Pro</h1>", unsafe_allow_html=True)

DATA_PATH = "data/crime_data.csv"

# Complete city coordinates
CITY_COORDS = {
    "AGRA": [27.1767,78.0081], "AHMEDABAD": [23.0225,72.5714], "AJMER": [26.4499,74.6399],
    "ALIGARH": [27.8974,78.0880], "ALLAHABAD": [25.4358,81.8463], "PRAYAGRAJ": [25.4358,81.8463],
    "AMRITSAR": [31.6340,74.8723], "AURANGABAD": [19.8762,75.3433], "BANGALORE": [12.9716,77.5946],
    "BAREILLY": [28.3670,79.4304], "BHOPAL": [23.2599,77.4126], "BHUBANESWAR": [20.2961,85.8245],
    "CHANDIGARH": [30.7333,76.7794], "CHENNAI": [13.0827,80.2707], "COIMBATORE": [11.0168,76.9558],
    "DELHI": [28.6139,77.2090], "DHANBAD": [23.7957,86.4304], "FARIDABAD": [28.4089,77.3178],
    "GHAZIABAD": [28.6692,77.4538], "GUWAHATI": [26.1445,91.7362], "GWALIOR": [26.2183,78.1828],
    "HOWRAH": [22.5958,88.2636], "HYDERABAD": [17.3850,78.4867], "INDORE": [22.7196,75.8577],
    "JABALPUR": [23.1815,79.9864], "JAIPUR": [26.9124,75.7873], "JALANDHAR": [31.3260,75.5762],
    "JAMSHEDPUR": [22.8046,86.2029], "JODHPUR": [26.2389,73.0243], "KANPUR": [26.4499,80.3319],
    "KOCHI": [9.9312,76.2673], "KOLKATA": [22.5726,88.3639], "KOTA": [25.2138,75.8648],
    "LUCKNOW": [26.8467,80.9462], "LUDHIANA": [30.9010,75.8573], "MADURAI": [9.9252,78.1198],
    "MEERUT": [28.9845,77.7064], "MORADABAD": [28.8386,78.7733], "MUMBAI": [19.0760,72.8777],
    "MYSORE": [12.2958,76.6394], "NAGPUR": [21.1458,79.0882], "NASHIK": [19.9975,73.7898],
    "PATNA": [25.5941,85.1376], "PUNE": [18.5204,73.8567], "RAIPUR": [21.2514,81.6296],
    "RAJKOT": [22.3039,70.8022], "RANCHI": [23.3441,85.3096], "SOLAPUR": [17.6599,75.9064],
    "SRINAGAR": [34.0837,74.7973], "SURAT": [21.1702,72.8311], "THANE": [19.2183,72.9781],
    "TIRUCHIRAPPALLI": [10.7905,78.7047], "VADODARA": [22.3072,73.1812], "VARANASI": [25.3176,82.9739],
    "VASAI": [19.4912,72.8054], "VIJAYAWADA": [16.5062,80.6480], "VISAKHAPATNAM": [17.6868,83.2185],
    "KALYAN": [19.2403,73.1305], "HUBLI": [15.3647,75.1240]
}

@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().upper() for c in df.columns]
    if "DATE OF OCCURRENCE" in df.columns:
        df["DATE OF OCCURRENCE"] = pd.to_datetime(df["DATE OF OCCURRENCE"], errors="coerce")
        df["YEAR"] = df["DATE OF OCCURRENCE"].dt.year
        df["MONTH"] = df["DATE OF OCCURRENCE"].dt.to_period("M").astype(str)
        df["MONTH_START"] = df["DATE OF OCCURRENCE"].dt.to_period("M").dt.start_time
    if "TIME OF OCCURRENCE" in df.columns:
        df["HOUR"] = pd.to_datetime(df["TIME OF OCCURRENCE"], errors="coerce").dt.hour
    df["CITY"] = df["CITY"].str.upper().str.strip()
    df["LAT"] = df["CITY"].map(lambda x: CITY_COORDS.get(x, [None,None])[0])
    df["LON"] = df["CITY"].map(lambda x: CITY_COORDS.get(x, [None,None])[1])
    return df

df = load_data(DATA_PATH)

st.sidebar.header("Filters")
cities = st.sidebar.multiselect("City", sorted(df["CITY"].dropna().unique()), default=sorted(df["CITY"].dropna().unique())[:6])
crimes = st.sidebar.multiselect("Crime Type", sorted(df["CRIME DESCRIPTION"].dropna().unique()), default=sorted(df["CRIME DESCRIPTION"].dropna().unique())[:5])
domains = st.sidebar.multiselect("Crime Domain", sorted(df["CRIME DOMAIN"].dropna().unique()), default=sorted(df["CRIME DOMAIN"].dropna().unique()))

mask = df["CITY"].isin(cities) & df["CRIME DESCRIPTION"].isin(crimes) & df["CRIME DOMAIN"].isin(domains)
fdf = df[mask].copy()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Dashboard","Safety Score","Predictive Forecast","Police Optimizer","PDF Report"])

with tab1:
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Total Reports", f"{len(fdf):,}")
    c2.metric("Cities", fdf["CITY"].nunique())
    c3.metric("Top Crime", fdf["CRIME DESCRIPTION"].mode()[0] if not fdf.empty else "-")
    c4.metric("Peak Hour", f"{int(fdf['HOUR'].mode()[0])}:00" if fdf["HOUR"].notna().any() else "-")
    c5.metric("Avg Police", f"{fdf['POLICE DEPLOYED'].mean():.1f}")

    st.subheader("🗺️ City Crime Map")
    map_df = fdf.dropna(subset=["LAT","LON"])
    if not map_df.empty:
        fig = px.scatter_mapbox(map_df, lat="LAT", lon="LON", color="CRIME DESCRIPTION",
                                size="POLICE DEPLOYED", hover_name="CITY",
                                hover_data=["CRIME DESCRIPTION","DATE OF OCCURRENCE"],
                                zoom=4, height=550)
        fig.update_layout(mapbox_style="open-street-map", margin={"r":0,"t":0,"l":0,"b":0})
        st.plotly_chart(fig, use_container_width=True)

    col1,col2 = st.columns(2)
    with col1:
        ct = fdf["CRIME DESCRIPTION"].value_counts().head(12).reset_index()
        ct.columns=["Crime","Count"]
        st.plotly_chart(px.bar(ct, x="Crime", y="Count", color="Crime", title="Crime by Type"), use_container_width=True)
    with col2:
        hr = fdf.groupby("HOUR").size().reset_index(name="Count")
        st.plotly_chart(px.line(hr, x="HOUR", y="Count", markers=True, title="Hourly Trend"), use_container_width=True)

with tab2:
    st.subheader("🏙️ Safety Score Calculator")
    city_stats = fdf.groupby("CITY").agg(
        crimes=("REPORT NUMBER","count"),
        avg_police=("POLICE DEPLOYED","mean"),
        violent_rate=("CRIME DOMAIN", lambda x: (x=="Violent Crime").mean()*100)
    ).reset_index()
    city_stats["crime_norm"] = (city_stats["crimes"] - city_stats["crimes"].min()) / (city_stats["crimes"].max() - city_stats["crimes"].min() + 1e-9)
    city_stats["Safety Score"] = (1 - city_stats["crime_norm"])*70 + (city_stats["avg_police"]/city_stats["avg_police"].max()*30)
    city_stats["Safety Score"] = city_stats["Safety Score"].clip(0,100).round(1)
    city_stats = city_stats.sort_values("Safety Score", ascending=False)
    st.dataframe(city_stats, use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(city_stats, x="CITY", y="Safety Score", color="Safety Score",
                           color_continuous_scale="RdYlGn", title="City Safety Ranking"), use_container_width=True)

with tab3:
    st.subheader("🔮 Predictive Hotspot Forecast")
    ts = fdf.groupby("MONTH_START").size().reset_index(name="Count").sort_values("MONTH_START")
    if len(ts) >= 6:
        trend = ts["Count"].diff().mean()
        last_val = ts["Count"].iloc[-1]
        future_months = pd.date_range(ts["MONTH_START"].max() + pd.offsets.MonthBegin(1), periods=3, freq="MS")
        forecast_vals = [max(0, last_val + trend*(i+1)) for i in range(3)]
        forecast_df = pd.DataFrame({"MONTH_START": future_months, "Count": forecast_vals, "Type":"Forecast"})
        ts["Type"] = "Actual"
        plot_df = pd.concat([ts[["MONTH_START","Count","Type"]], forecast_df])
        st.plotly_chart(px.line(plot_df, x="MONTH_START", y="Count", color="Type", markers=True,
                                title="Next 3 Months Crime Forecast"), use_container_width=True)
    hotspot = fdf.groupby("CITY").size().sort_values(ascending=False).head(10).reset_index(name="Count")
    st.plotly_chart(px.bar(hotspot, x="CITY", y="Count", color="Count", title="Top 10 Hotspot Cities"), use_container_width=True)

with tab4:
    st.subheader("👮 Police Deployment Optimizer")
    opt_df = fdf.groupby("CITY").agg(
        crimes=("REPORT NUMBER","count"),
        current_police=("POLICE DEPLOYED","mean"),
        peak_hour=("HOUR", lambda x: int(x.mode()[0]) if not x.mode().empty else 0)
    ).reset_index()
    opt_df["recommended_police"] = (opt_df["current_police"]*0.6 + opt_df["crimes"]*0.05).round(1)
    opt_df["gap"] = (opt_df["recommended_police"] - opt_df["current_police"]).round(1)
    opt_df["action"] = np.where(opt_df["gap"]>0, "Increase", np.where(opt_df["gap"]< -2, "Decrease","Optimal"))
    st.dataframe(opt_df, use_container_width=True, hide_index=True)
    st.plotly_chart(px.scatter(opt_df, x="crimes", y="recommended_police", size="current_police",
                               color="action", hover_name="CITY",
                               title="Crimes vs Recommended Police"), use_container_width=True)

with tab5:
    st.subheader("📄 PDF Export Report")
    def create_pdf():
        buffer = BytesIO()
        c = canvas.Canvas(buffer, pagesize=A4)
        w,h = A4
        c.setFont("Helvetica-Bold", 18)
        c.drawString(180, h-60, "Smart City Crime Report")
        c.setFont("Helvetica", 11)
        c.drawString(50, h-100, f"Total Reports: {len(fdf):,}")
        c.drawString(50, h-120, f"Cities Analyzed: {fdf['CITY'].nunique()}")
        c.drawString(50, h-140, f"Top Crime: {fdf['CRIME DESCRIPTION'].mode()[0] if not fdf.empty else '-'}")
        y = h-180
        c.drawString(50, y, "Top 5 Cities:")
        y -= 20
        for city,cnt in fdf["CITY"].value_counts().head(5).items():
            c.drawString(70, y, f"- {city}: {cnt}")
            y -= 18
        c.showPage()
        c.save()
        buffer.seek(0)
        return buffer
    if st.button("Generate PDF"):
        pdf = create_pdf()
        st.download_button("Download PDF Report", pdf, "crime_analytics_report.pdf", "application/pdf")

st.caption("Smart City Crime Analytics Pro | 60+ Cities | Safety Score + Forecast + Optimizer + PDF")