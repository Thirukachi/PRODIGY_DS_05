import os, sys, warnings, random
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                        # no display needed — saves PNG files
import matplotlib.pyplot   as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors   as mcolors
import matplotlib.patches  as mpatches
import seaborn as sns
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# STEP 0  ── FOLDER SETUP  (always relative to THIS script)
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output")
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR,  exist_ok=True)

# Search for Kaggle real file first
KAGGLE_NAMES = ["US_Accidents_March23.csv","US_Accidents_Dec21.csv",
                "US_Accidents.csv","us_accidents.csv","accidents.csv"]
CSV_PATH = None
for nm in KAGGLE_NAMES:
    p = os.path.join(DATASET_DIR, nm)
    if os.path.exists(p):
        CSV_PATH = p
        break

GENERATED = os.path.join(DATASET_DIR, "us_accidents_sample.csv")
if CSV_PATH is None and os.path.exists(GENERATED):
    CSV_PATH = GENERATED

print("=" * 68)
print("  Prodigy InfoTech — Task 05 : Traffic Accident Analysis")
print("=" * 68)
print(f"  Base    : {BASE_DIR}")
print(f"  Dataset : {DATASET_DIR}")
print(f"  Output  : {OUTPUT_DIR}\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1  ── AUTO-GENERATE Realistic US-style Accident Dataset
# ─────────────────────────────────────────────────────────────────────────────
if CSV_PATH is None:
    print("  [INFO] Generating realistic US Accidents dataset (10 000 rows)…")
    np.random.seed(42);  random.seed(42)
    N = 10_000

    # --- City clusters (lat, lng, share)
    CLUSTERS = [
        ("Los Angeles","CA", 34.05,-118.24,0.14),
        ("Houston",    "TX", 29.76, -95.37,0.11),
        ("Miami",      "FL", 25.77, -80.19,0.09),
        ("New York",   "NY", 40.71, -74.01,0.09),
        ("Chicago",    "IL", 41.88, -87.63,0.08),
        ("Dallas",     "TX", 32.78, -96.80,0.07),
        ("Atlanta",    "GA", 33.75, -84.39,0.06),
        ("Phoenix",    "AZ", 33.45,-112.07,0.06),
        ("Charlotte",  "NC", 35.23, -80.84,0.05),
        ("Seattle",    "WA", 47.61,-122.33,0.05),
        ("Denver",     "CO", 39.74,-104.98,0.05),
        ("Boston",     "MA", 42.36, -71.06,0.04),
        ("Philadelphia","PA",39.95, -75.17,0.04),
        ("San Antonio","TX", 29.42, -98.49,0.04),
        ("Other",      "XX", 38.00, -95.00,0.03),
    ]
    cp = np.array([c[4] for c in CLUSTERS]); cp /= cp.sum()
    ci = np.random.choice(len(CLUSTERS), N, p=cp)

    cities = [CLUSTERS[i][0] for i in ci]
    states = [CLUSTERS[i][1] for i in ci]
    lats   = np.array([CLUSTERS[i][2] for i in ci]) + np.random.normal(0,.3,N)
    lngs   = np.array([CLUSTERS[i][3] for i in ci]) + np.random.normal(0,.3,N)

    # --- Temporal
    dates = pd.date_range("2016-01-01","2023-03-31",periods=N)
    dates = dates + pd.to_timedelta(np.random.randint(0,86400,N), unit="s")
    hours   = dates.hour.values
    months  = dates.month.values
    weekday = dates.dayofweek.values
    years   = dates.year.values

    # --- Weather
    WEATHERS = ["Clear","Fair","Mostly Cloudy","Partly Cloudy","Overcast",
                "Light Rain","Heavy Rain","Snow","Fog","Thunderstorm",
                "Windy","Haze","Sleet","Drizzle","Freezing Rain"]
    WP = np.array([.22,.15,.14,.12,.08,.08,.04,.04,.04,.02,.02,.02,.01,.01,.01])
    WP /= WP.sum()
    weather = np.random.choice(WEATHERS, N, p=WP)

    ROADS = ["Dry","Wet","Snow/Ice","Sand/Mud","Unknown"]
    RP    = np.array([.55,.28,.10,.03,.04])
    road_cond = np.random.choice(ROADS, N, p=RP)

    LIGHT = ["Daylight","Dark - Not Lit","Dark - Road Lit","Dawn","Dusk","Unknown"]
    LP    = np.array([.52,.20,.16,.05,.05,.02])
    light = np.random.choice(LIGHT, N, p=LP)

    ROAD_TYPES = ["Intersection","Midblock","Ramp","Junction",
                  "Crossing","Station","Stop","Unknown"]
    road_type  = np.random.choice(ROAD_TYPES, N,
                                   p=[.38,.28,.10,.08,.06,.04,.03,.03])

    # --- Severity (1-4)
    severity = []
    for i in range(N):
        base = np.random.choice([1,2,3,4], p=[.05,.62,.28,.05])
        if weather[i]   in ["Heavy Rain","Snow","Fog","Sleet"]: base=min(4,base+1)
        if road_cond[i] in ["Wet","Snow/Ice","Sand/Mud"]:       base=min(4,base+1)
        if hours[i] in list(range(6,10))+list(range(17,20)):    base=min(4,base+0)
        severity.append(max(1, min(4, base)))
    severity = np.array(severity)

    # --- Numeric features
    temp_f   = np.clip(np.random.normal(62,20,N),  5,110)
    humidity = np.clip(np.random.normal(62,22,N),  0,100)
    pressure = np.clip(np.random.normal(29.9,.5,N),28, 32)
    visib    = np.clip(np.random.exponential(7,N),  0, 10)
    wind     = np.clip(np.random.exponential(8,N),  0, 60)
    precip   = np.where(
        np.isin(weather,["Light Rain","Heavy Rain","Snow","Sleet",
                          "Freezing Rain","Thunderstorm","Drizzle"]),
        np.clip(np.random.exponential(.3,N),0,4), 0.0)

    duration = np.clip(np.random.lognormal(2.8,1.1,N),1,300).round(1)
    distance = np.clip(np.random.exponential(0.8,N),0,20).round(2)

    # --- Road flags
    def rb(p): return (np.random.rand(N)<p).astype(int)
    has_junc  = rb(.15); has_stop=rb(.12); has_sig=rb(.18)
    has_cross = rb(.09); has_rnd =rb(.03); has_gw =rb(.05)
    has_rail  = rb(.04); has_amen=rb(.08)

    SIDE = np.random.choice(["R","L"],N,p=[.65,.35])
    LOCS = ["USA","UK","India","Canada","Australia",
            "Germany","France","Brazil","Japan","Unknown"]
    location = [random.choice(LOCS) for _ in range(N)]

    streets = [f"{np.random.randint(1,999)} "
               f"{random.choice(['Main','Oak','Pine','Elm','Cedar','Park','Lake'])} "
               f"{random.choice(['Rd','St','Ave','Blvd','Hwy','Dr'])}"
               for _ in range(N)]

    df_raw = pd.DataFrame({
        "ID"               :[f"A-{100000+i}" for i in range(N)],
        "Severity"         :severity,
        "Start_Time"       :dates.strftime("%Y-%m-%d %H:%M:%S"),
        "Start_Lat"        :lats.round(5),
        "Start_Lng"        :lngs.round(5),
        "Distance(mi)"     :distance,
        "Street"           :streets,
        "City"             :cities,
        "State"            :states,
        "Weather_Condition":weather,
        "Road_Condition"   :road_cond,
        "Lighting_Condition":light,
        "Road_Type"        :road_type,
        "Side"             :SIDE,
        "Temperature(F)"   :temp_f.round(1),
        "Humidity(%)"      :humidity.round(1),
        "Pressure(in)"     :pressure.round(2),
        "Visibility(mi)"   :visib.round(1),
        "Wind_Speed(mph)"  :wind.round(1),
        "Precipitation(in)":precip.round(2),
        "Hour"             :hours,
        "Month"            :months,
        "Year"             :years,
        "Weekday"          :weekday,
        "Duration_min"     :duration,
        "Junction"         :has_junc,"Stop":has_stop,
        "Traffic_Signal"   :has_sig, "Crossing":has_cross,
        "Roundabout"       :has_rnd, "Give_Way":has_gw,
        "Railway"          :has_rail,"Amenity":has_amen,
        "Location"         :location,
    })
    df_raw.to_csv(GENERATED, index=False)
    CSV_PATH = GENERATED
    print(f"  [OK]  Saved → {CSV_PATH}  ({N:,} rows)\n")
else:
    print(f"  [OK]  Found → {CSV_PATH}\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2  ── LOAD & CLEAN
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 68)
print("  STEP 2 — LOAD & PREPROCESS")
print("=" * 68)

df = pd.read_csv(CSV_PATH, low_memory=False)
print(f"  Raw shape  : {df.shape}")

# Sample if Kaggle (3 M+ rows)
if len(df) > 150_000:
    df = df.sample(150_000, random_state=42).reset_index(drop=True)
    print(f"  Sampled to : {len(df):,} rows")

# Extract temporal if needed
if "Hour" not in df.columns:
    df["Start_Time"] = pd.to_datetime(df["Start_Time"], errors="coerce")
    df["Hour"]    = df["Start_Time"].dt.hour
    df["Month"]   = df["Start_Time"].dt.month
    df["Year"]    = df["Start_Time"].dt.year
    df["Weekday"] = df["Start_Time"].dt.dayofweek

# Fill missing
for c in ["Weather_Condition","Road_Condition","Lighting_Condition",
          "City","State","Road_Type"]:
    if c in df.columns: df[c].fillna("Unknown", inplace=True)

for c in ["Temperature(F)","Humidity(%)","Visibility(mi)",
          "Wind_Speed(mph)","Pressure(in)","Distance(mi)","Duration_min"]:
    if c in df.columns:
        df[c].fillna(df[c].median(), inplace=True)

df.dropna(subset=["Severity","Start_Lat","Start_Lng"], inplace=True)
df["Severity"] = df["Severity"].astype(int)

# Derived columns
MONTH_MAP = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
             7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
DAY_MAP   = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}
SEASON_MAP= {1:"Winter",2:"Winter",3:"Spring",4:"Spring",5:"Spring",
             6:"Summer",7:"Summer",8:"Summer",9:"Fall",10:"Fall",
             11:"Fall",12:"Winter"}

df["Month_Name"]   = df["Month"].map(MONTH_MAP)
df["Weekday_Name"] = df["Weekday"].map(DAY_MAP)
df["Season"]       = df["Month"].map(SEASON_MAP)
df["IsWeekend"]    = df["Weekday"].isin([5,6])
df["Time_Period"]  = pd.cut(
    df["Hour"], bins=[-1,5,9,12,16,20,23],
    labels=["Night(0-5)","MorningRush(6-9)","Midday(10-12)",
            "Afternoon(13-16)","EveningRush(17-20)","Late(21-23)"])

if "Weather_Condition" in df.columns:
    def wgrp(w):
        w=str(w).lower()
        if any(x in w for x in ["snow","sleet","freez"]): return "Snow/Ice"
        if any(x in w for x in ["rain","drizzle","shower"]): return "Rain"
        if any(x in w for x in ["fog","haze","mist"]): return "Fog/Haze"
        if any(x in w for x in ["thunder","storm"]): return "Storm"
        if "wind" in w: return "Windy"
        if any(x in w for x in ["clear","fair"]): return "Clear"
        if any(x in w for x in ["cloud","overcast"]): return "Cloudy"
        return "Other"
    df["Weather_Group"] = df["Weather_Condition"].apply(wgrp)

print(f"  Final shape: {df.shape}")
print(f"  Severity   : {dict(df['Severity'].value_counts().sort_index())}")
print(f"  Years      : {sorted(df['Year'].unique())}")
print(f"  States     : {df['State'].nunique()}")
print()

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL THEME
# ─────────────────────────────────────────────────────────────────────────────
BG,AXBG = "#0d0d1a","#12122a"
C1,C2,C3,C4,C5,C6 = "#7c6aff","#ff6b9d","#00d9c0","#ffd166","#06d6a0","#ef476f"
PAL = [C1,C2,C3,C4,C5,C6]
SEV_C = {1:"#06d6a0",2:"#ffd166",3:"#ff6b9d",4:"#ef476f"}

plt.rcParams.update({
    "figure.facecolor":BG,"axes.facecolor":AXBG,
    "axes.edgecolor":"#333355","axes.labelcolor":"#ccccee",
    "axes.titlesize":13,"axes.titleweight":"bold","axes.titlecolor":"#fff",
    "xtick.color":"#9999bb","ytick.color":"#9999bb","text.color":"#ddddff",
    "grid.color":"#1e1e3a","grid.linestyle":"--","grid.alpha":0.7,
    "legend.framealpha":0.2,"legend.labelcolor":"white",
    "font.family":"DejaVu Sans",
})

MONTH_ORDER = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
DAY_ORDER   = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  [SAVED] {name}")

def nsp(ax):
    ax.spines[["top","right"]].set_visible(False)

# ═════════════════════════════════════════════════════════════════════════════
# CHART 1  ── OVERVIEW DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 68)
print("  STEP 3 — GENERATING CHARTS")
print("=" * 68)
print("  [1/7] Overview Dashboard …")

fig = plt.figure(figsize=(24,13))
fig.patch.set_facecolor(BG)
fig.suptitle("US Traffic Accident Analysis — Overview Dashboard",
             fontsize=20,fontweight="bold",color="white",y=1.01)
gs = gridspec.GridSpec(2,4,figure=fig,hspace=0.50,wspace=0.40)

# Severity donut
ax = fig.add_subplot(gs[0,0]); ax.set_facecolor(AXBG)
sv  = df["Severity"].value_counts().sort_index()
ax.pie(sv.values,
       labels=[f"Sev {i}" for i in sv.index],
       colors=[SEV_C.get(i,C1) for i in sv.index],
       autopct="%1.1f%%",startangle=90,pctdistance=0.78,
       wedgeprops={"edgecolor":"#0d0d1a","linewidth":2.5,"width":0.52},
       textprops={"color":"white","fontsize":9,"fontweight":"bold"})
ax.set_title("Severity Distribution")

# Accidents by hour
ax = fig.add_subplot(gs[0,1]); ax.set_facecolor(AXBG)
hrly = df.groupby("Hour").size()
ch   = [C6 if h in list(range(7,10))+list(range(17,20)) else C1 for h in hrly.index]
ax.bar(hrly.index, hrly.values, color=ch, edgecolor="#ffffff08", width=0.85)
ax.set_title("Accidents by Hour of Day")
ax.set_xlabel("Hour (24H)"); ax.set_ylabel("Count")
ax.set_xticks(range(0,24,2))
ax.legend(handles=[mpatches.Patch(color=C6,label="Rush hours"),
                   mpatches.Patch(color=C1,label="Other")], fontsize=8)
nsp(ax); ax.grid(axis="y")

# Day of week
ax = fig.add_subplot(gs[0,2]); ax.set_facecolor(AXBG)
daily = df.groupby("Weekday_Name").size().reindex(DAY_ORDER,fill_value=0)
cd    = [C6 if d in ["Fri","Sat","Sun"] else C1 for d in daily.index]
bars  = ax.bar(daily.index, daily.values, color=cd, edgecolor="#ffffff08", width=0.7)
for b,v in zip(bars,daily.values):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+8,
            str(v),ha="center",color="white",fontsize=8)
ax.set_title("Accidents by Day of Week"); ax.set_ylabel("Count")
nsp(ax); ax.grid(axis="y")

# Month
ax = fig.add_subplot(gs[0,3]); ax.set_facecolor(AXBG)
mly  = df.groupby("Month_Name").size().reindex(MONTH_ORDER,fill_value=0)
norm = plt.Normalize(mly.min(),mly.max())
for i,(m,v) in enumerate(zip(MONTH_ORDER,mly.values)):
    ax.bar(i,v,color=plt.cm.RdYlGn_r(norm(v)),edgecolor="#ffffff08",width=0.8)
ax.set_xticks(range(12)); ax.set_xticklabels(MONTH_ORDER,rotation=45,ha="right",fontsize=8)
ax.set_title("Accidents by Month"); ax.set_ylabel("Count")
nsp(ax); ax.grid(axis="y")

# Time period
ax = fig.add_subplot(gs[1,0:2]); ax.set_facecolor(AXBG)
tp  = df.groupby("Time_Period",observed=True)["Severity"].agg(["mean","count"])
bars= ax.bar(range(len(tp)),tp["mean"],
             color=[C6 if v>2 else C3 for v in tp["mean"]],
             edgecolor="#ffffff08",width=0.6)
ax2 = ax.twinx()
ax2.plot(range(len(tp)),tp["count"],color=C4,lw=2.5,marker="o",ms=6)
ax2.set_ylabel("Count",color=C4); ax2.tick_params(colors=C4)
for b,(_, row) in zip(bars,tp.iterrows()):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.01,
            f"{row['mean']:.2f}",ha="center",color="white",fontsize=9)
ax.set_xticks(range(len(tp))); ax.set_xticklabels(tp.index,fontsize=9)
ax.set_title("Avg Severity & Volume by Time Period")
ax.set_ylabel("Avg Severity"); nsp(ax); ax.grid(axis="y")

# Top 12 states
ax = fig.add_subplot(gs[1,2:]); ax.set_facecolor(AXBG)
top_st = df["State"].value_counts().head(12)
bars   = ax.barh(top_st.index[::-1],top_st.values[::-1],
                 color=[PAL[i%6] for i in range(12)][::-1],edgecolor="#ffffff08")
for b,v in zip(bars,top_st.values[::-1]):
    ax.text(v+10,b.get_y()+b.get_height()/2,str(v),va="center",color="white",fontsize=9)
ax.set_title("Top 12 States — Accident Count"); ax.set_xlabel("Accidents")
nsp(ax); ax.grid(axis="x")

save_fig(fig,"01_overview_dashboard.png")

# ═════════════════════════════════════════════════════════════════════════════
# CHART 2  ── WEATHER FACTORS
# ═════════════════════════════════════════════════════════════════════════════
print("  [2/7] Weather & Environmental Factors …")

fig,axes = plt.subplots(2,3,figsize=(24,13))
fig.patch.set_facecolor(BG)
fig.suptitle("Weather & Environmental Contributing Factors",
             fontsize=17,fontweight="bold",color="white",y=1.01)

# Weather frequency
ax = axes[0,0]; ax.set_facecolor(AXBG)
wc  = df["Weather_Condition"].value_counts().head(12)
ax.barh(wc.index[::-1],wc.values[::-1],
        color=[PAL[i%6] for i in range(len(wc))][::-1],edgecolor="#ffffff08")
for b,v in zip(ax.patches,wc.values[::-1]):
    ax.text(v+3,b.get_y()+b.get_height()/2,str(v),va="center",color="white",fontsize=8)
ax.set_title("Top Weather Conditions"); ax.set_xlabel("Accidents")
nsp(ax); ax.grid(axis="x")

# Weather group severity
ax = axes[0,1]; ax.set_facecolor(AXBG)
wg  = df.groupby("Weather_Group")["Severity"].mean().sort_values()
clr = [C6 if v>2.1 else C5 if v<1.9 else C4 for v in wg.values]
bars= ax.barh(wg.index,wg.values,color=clr,edgecolor="#ffffff08")
for b,v in zip(bars,wg.values):
    ax.text(v+0.01,b.get_y()+b.get_height()/2,f"{v:.2f}",va="center",color="white",fontsize=9)
ax.axvline(df["Severity"].mean(),color=C4,ls="--",lw=1.5,
           label=f"Avg {df['Severity'].mean():.2f}")
ax.set_title("Avg Severity by Weather Group"); ax.set_xlabel("Avg Severity")
ax.legend(fontsize=8); nsp(ax); ax.grid(axis="x")

# Temperature band boxplot
ax = axes[0,2]; ax.set_facecolor(AXBG)
if "Temperature(F)" in df.columns:
    df["Temp_Band"] = pd.cut(df["Temperature(F)"],
                              bins=[0,32,50,70,85,120],
                              labels=["Freeze\n≤32","Cold\n33-50",
                                      "Mild\n51-70","Warm\n71-85","Hot\n>85"])
    bands  = ["Freeze\n≤32","Cold\n33-50","Mild\n51-70","Warm\n71-85","Hot\n>85"]
    tdata  = [df[df["Temp_Band"]==b]["Severity"].values for b in bands
              if b in df["Temp_Band"].cat.categories]
    bp = ax.boxplot(tdata,patch_artist=True,labels=["Freeze","Cold","Mild","Warm","Hot"][:len(tdata)],
                    medianprops=dict(color="white",lw=2),
                    whiskerprops=dict(color="#aaaacc"),capprops=dict(color="#aaaacc"),
                    flierprops=dict(marker="o",alpha=0.3,ms=2,color=C2))
    for patch,color in zip(bp["boxes"],[C1,C3,C5,C4,C6][:len(tdata)]):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.set_title("Severity by Temperature Band")
    ax.set_xlabel("Temperature"); ax.set_ylabel("Severity")
    nsp(ax); ax.grid(axis="y")

# Visibility vs severity
ax = axes[1,0]; ax.set_facecolor(AXBG)
if "Visibility(mi)" in df.columns:
    for sev,color in SEV_C.items():
        sub = df[df["Severity"]==sev]
        ax.scatter(sub["Visibility(mi)"].clip(0,10),sub["Severity"],
                   alpha=0.2,s=8,color=color,label=f"Sev {sev}")
    ax.set_title("Visibility vs Severity")
    ax.set_xlabel("Visibility (miles)"); ax.set_ylabel("Severity")
    ax.legend(fontsize=8); nsp(ax); ax.grid(alpha=0.3)

# Wind speed KDE
ax = axes[1,1]; ax.set_facecolor(AXBG)
if "Wind_Speed(mph)" in df.columns:
    for sev,color in SEV_C.items():
        data = df[df["Severity"]==sev]["Wind_Speed(mph)"].clip(0,50)
        if len(data)>10:
            data.plot.kde(ax=ax,color=color,lw=2,label=f"Sev {sev}")
    ax.set_title("Wind Speed KDE by Severity")
    ax.set_xlabel("Wind Speed (mph)"); ax.legend(fontsize=8)
    nsp(ax); ax.grid(axis="y"); ax.set_xlim(0,50)

# Humidity band severity
ax = axes[1,2]; ax.set_facecolor(AXBG)
if "Humidity(%)" in df.columns:
    df["Hum_Band"] = pd.cut(df["Humidity(%)"].clip(0,100),bins=10)
    hb = df.groupby("Hum_Band",observed=True)["Severity"].mean()
    nm = plt.Normalize(hb.min(),hb.max())
    ax.bar(range(len(hb)),hb.values,
           color=[plt.cm.RdYlGn_r(nm(v)) for v in hb.values],edgecolor="#ffffff08")
    ax.set_xticks(range(len(hb)))
    ax.set_xticklabels([f"{int(b.left)}-{int(b.right)}%" for b in hb.index],
                        rotation=45,ha="right",fontsize=7)
    ax.set_title("Avg Severity by Humidity Band")
    ax.set_xlabel("Humidity (%)"); ax.set_ylabel("Avg Severity")
    nsp(ax); ax.grid(axis="y")

plt.tight_layout(pad=3)
save_fig(fig,"02_weather_factors.png")

# ═════════════════════════════════════════════════════════════════════════════
# CHART 3  ── ROAD CONDITIONS
# ═════════════════════════════════════════════════════════════════════════════
print("  [3/7] Road Conditions & Infrastructure …")

fig,axes = plt.subplots(2,3,figsize=(24,13))
fig.patch.set_facecolor(BG)
fig.suptitle("Road Conditions & Infrastructure Contributing Factors",
             fontsize=17,fontweight="bold",color="white",y=1.01)

# Road condition severity bar
ax = axes[0,0]; ax.set_facecolor(AXBG)
if "Road_Condition" in df.columns:
    rc = df.groupby("Road_Condition")["Severity"].agg(["mean","count"]).sort_values("mean",ascending=False)
    clr=[C6 if v>2.1 else C5 if v<1.9 else C4 for v in rc["mean"]]
    bars=ax.bar(rc.index,rc["mean"],color=clr,edgecolor="#ffffff08",width=0.6)
    for b,(idx,row) in zip(bars,rc.iterrows()):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.01,
                f"{row['mean']:.2f}\n(n={row['count']})",
                ha="center",va="bottom",color="white",fontsize=8)
    ax.set_title("Avg Severity by Road Condition"); ax.set_ylabel("Avg Severity")
    plt.setp(ax.get_xticklabels(),rotation=20,ha="right"); nsp(ax); ax.grid(axis="y")

# Road/infrastructure type count
ax = axes[0,1]; ax.set_facecolor(AXBG)
if "Road_Type" in df.columns:
    rt = df["Road_Type"].value_counts().head(8)
    ax.barh(rt.index[::-1],rt.values[::-1],
            color=[PAL[i%6] for i in range(len(rt))][::-1],edgecolor="#ffffff08")
    for b,v in zip(ax.patches,rt.values[::-1]):
        ax.text(v+3,b.get_y()+b.get_height()/2,str(v),va="center",color="white",fontsize=9)
    ax.set_title("Accidents by Road/Infrastructure Type"); ax.set_xlabel("Accidents")
    nsp(ax); ax.grid(axis="x")

# Lighting condition severity
ax = axes[0,2]; ax.set_facecolor(AXBG)
if "Lighting_Condition" in df.columns:
    lc = df.groupby("Lighting_Condition")["Severity"].mean().sort_values(ascending=False)
    clr=[C6 if v>2.1 else C5 if v<1.9 else C4 for v in lc.values]
    bars=ax.bar(range(len(lc)),lc.values,color=clr,edgecolor="#ffffff08",width=0.6)
    for b,v in zip(bars,lc.values):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.01,
                f"{v:.2f}",ha="center",color="white",fontsize=8)
    ax.set_xticks(range(len(lc))); ax.set_xticklabels(lc.index,rotation=20,ha="right",fontsize=8)
    ax.set_title("Avg Severity by Lighting Condition"); ax.set_ylabel("Avg Severity")
    nsp(ax); ax.grid(axis="y")

# Road feature impact
ax = axes[1,0]; ax.set_facecolor(AXBG)
bool_cols=[c for c in ["Junction","Stop","Traffic_Signal","Crossing",
                        "Roundabout","Give_Way","Railway","Amenity"] if c in df.columns]
if bool_cols:
    impact={}
    for col in bool_cols:
        sw = df[df[col]==1]["Severity"].mean()
        swo= df[df[col]==0]["Severity"].mean()
        impact[col] = sw-swo
    fi=pd.Series(impact).sort_values()
    clr=[C6 if v>0 else C5 for v in fi.values]
    bars=ax.barh(fi.index,fi.values,color=clr,edgecolor="#ffffff08")
    ax.axvline(0,color="#aaaacc",lw=1)
    for b,v in zip(bars,fi.values):
        ax.text(v+(.005 if v>=0 else -.005),b.get_y()+b.get_height()/2,
                f"{v:+.3f}",va="center",ha="left" if v>=0 else "right",color="white",fontsize=9)
    ax.set_title("Road Feature Impact on Severity"); ax.set_xlabel("Severity Diff")
    nsp(ax); ax.grid(axis="x")

# Duration violin by severity
ax = axes[1,1]; ax.set_facecolor(AXBG)
if "Duration_min" in df.columns:
    svs   = sorted(df["Severity"].unique())
    ddata = [df[df["Severity"]==s]["Duration_min"].clip(0,200).values for s in svs]
    parts = ax.violinplot(ddata,positions=range(len(svs)),showmedians=True)
    for pc,color in zip(parts["bodies"],[SEV_C.get(s,C1) for s in svs]):
        pc.set_facecolor(color); pc.set_alpha(0.7)
    parts["cmedians"].set_color("white")
    ax.set_xticks(range(len(svs))); ax.set_xticklabels([f"Sev {s}" for s in svs])
    ax.set_title("Accident Duration by Severity (capped 200 min)")
    ax.set_ylabel("Duration (min)"); nsp(ax); ax.grid(axis="y")

# Day×Hour heatmap
ax = axes[1,2]; ax.set_facecolor(AXBG)
hw = df.groupby(["Weekday","Hour"]).size().unstack(fill_value=0)
hw.index=[DAY_MAP[i] for i in hw.index]
sns.heatmap(hw,ax=ax,cmap="YlOrRd",linewidths=0.1,linecolor=BG,
            cbar_kws={"shrink":0.8,"label":"Accidents"})
ax.set_title("Accident Heatmap — Day × Hour")
ax.set_xlabel("Hour"); ax.set_ylabel("")
ax.tick_params(colors="white")
ax.set_xticklabels(ax.get_xticklabels(),color="white",fontsize=7,rotation=90)
ax.set_yticklabels(ax.get_yticklabels(),color="white",rotation=0)

plt.tight_layout(pad=3)
save_fig(fig,"03_road_conditions.png")

# ═════════════════════════════════════════════════════════════════════════════
# CHART 4  ── ACCIDENT HOTSPOT MAP
# ═════════════════════════════════════════════════════════════════════════════
print("  [4/7] Accident Hotspot Map …")

map_df = df[(df["Start_Lat"].between(24,50)) &
            (df["Start_Lng"].between(-126,-66))].copy()

fig,axes = plt.subplots(1,2,figsize=(24,10))
fig.patch.set_facecolor(BG)
fig.suptitle("Accident Hotspot Visualization — Geographic Distribution",
             fontsize=17,fontweight="bold",color="white",y=1.02)

# Scatter map
ax = axes[0]; ax.set_facecolor("#0a0a18")
ax.set_xlim(-126,-66); ax.set_ylim(24,50); ax.set_aspect("equal")
for sev in [1,2,3,4]:
    sub = map_df[map_df["Severity"]==sev]
    sub = sub.sample(min(1200,len(sub)),random_state=42) if len(sub)>1200 else sub
    ax.scatter(sub["Start_Lng"],sub["Start_Lat"],
               c=SEV_C.get(sev,C1),alpha=0.18+sev*0.07,s=1.5+sev*2,
               label=f"Severity {sev}",zorder=sev+1)
ax.set_title("Accident Locations by Severity\n(Contiguous USA)",color="white")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.legend(fontsize=9,loc="lower right",facecolor=AXBG,edgecolor="#333355")
ax.grid(alpha=0.2)

# Density 2D histogram
ax = axes[1]; ax.set_facecolor("#0a0a18")
ax.set_xlim(-126,-66); ax.set_ylim(24,50); ax.set_aspect("equal")
h,xe,ye = np.histogram2d(map_df["Start_Lng"],map_df["Start_Lat"],
                          bins=[120,60],range=[[-126,-66],[24,50]])
h = np.ma.masked_where(h==0,h)
pcm = ax.pcolormesh(xe,ye,h.T,cmap="inferno",alpha=0.88,shading="auto")
cb  = plt.colorbar(pcm,ax=ax,shrink=0.7,pad=0.02)
cb.set_label("Accident Density",color="white")
cb.ax.yaxis.set_tick_params(color="white")
plt.setp(cb.ax.yaxis.get_ticklabels(),color="white")
ax.set_title("Accident Density Heatmap\n(2D Histogram, USA)",color="white")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.grid(alpha=0.2)

plt.tight_layout(pad=3)
save_fig(fig,"04_hotspot_map.png")

# ═════════════════════════════════════════════════════════════════════════════
# CHART 5  ── TEMPORAL PATTERNS
# ═════════════════════════════════════════════════════════════════════════════
print("  [5/7] Temporal Deep Dive …")

fig,axes = plt.subplots(2,3,figsize=(24,13))
fig.patch.set_facecolor(BG)
fig.suptitle("Temporal Patterns — Hour, Weekday, Month & Season",
             fontsize=17,fontweight="bold",color="white",y=1.01)

# Month × Hour severity heatmap
ax = axes[0,0]; ax.set_facecolor(AXBG)
mh = df.groupby(["Month","Hour"])["Severity"].mean().unstack(fill_value=0)
mh.index=[MONTH_MAP[m] for m in mh.index]
sns.heatmap(mh,ax=ax,cmap="RdYlGn_r",linewidths=0.1,linecolor=BG,
            vmin=1,vmax=4,cbar_kws={"shrink":0.8,"label":"Avg Severity"})
ax.set_title("Avg Severity — Month × Hour")
ax.tick_params(colors="white")
ax.set_xticklabels(ax.get_xticklabels(),color="white",fontsize=6,rotation=90)
ax.set_yticklabels(ax.get_yticklabels(),color="white",rotation=0)

# Yearly monthly trend
ax = axes[0,1]; ax.set_facecolor(AXBG)
yrs = sorted(df["Year"].unique())[-6:]
for i,yr in enumerate(yrs):
    ym = df[df["Year"]==yr].groupby("Month").size().reindex(range(1,13),fill_value=0)
    ax.plot(range(1,13),ym.values,color=PAL[i%6],lw=2,marker="o",ms=4,label=str(yr))
ax.set_xticks(range(1,13)); ax.set_xticklabels(list(MONTH_MAP.values()),rotation=45,ha="right",fontsize=8)
ax.set_title("Monthly Accidents by Year"); ax.set_ylabel("Accidents")
ax.legend(fontsize=8); nsp(ax); ax.grid(alpha=0.4)

# Hour severity + count dual axis
ax = axes[0,2]; ax.set_facecolor(AXBG)
hs = df.groupby("Hour")["Severity"].agg(["mean","count"])
ax.plot(hs.index,hs["mean"],color=C6,lw=2.5,marker="o",ms=5,label="Avg Severity")
ax.fill_between(hs.index,hs["mean"],alpha=0.2,color=C6)
ax2b = ax.twinx()
ax2b.bar(hs.index,hs["count"],alpha=0.3,color=C1,width=0.8)
ax2b.set_ylabel("Count",color=C1); ax2b.tick_params(colors=C1)
ax.set_title("Severity & Volume by Hour")
ax.set_xlabel("Hour"); ax.set_ylabel("Avg Severity",color=C6)
ax.tick_params(colors=C6); ax.legend(fontsize=8); nsp(ax)
ax.set_xticks(range(0,24,2))

# Weekend vs weekday hourly
ax = axes[1,0]; ax.set_facecolor(AXBG)
wh = df.groupby(["IsWeekend","Hour"]).size().unstack(fill_value=0)
for iw,color,label in [(False,C1,"Weekday"),(True,C2,"Weekend")]:
    if iw in wh.index:
        ax.plot(wh.columns,wh.loc[iw],color=color,lw=2.5,label=label)
        ax.fill_between(wh.columns,wh.loc[iw],alpha=0.15,color=color)
ax.set_title("Hourly Accidents — Weekday vs Weekend")
ax.set_xlabel("Hour"); ax.set_ylabel("Accidents")
ax.set_xticks(range(0,24,2)); ax.legend(fontsize=9); nsp(ax); ax.grid(alpha=0.4)

# Season stacked bar
ax = axes[1,1]; ax.set_facecolor(AXBG)
seas_ord = ["Spring","Summer","Fall","Winter"]
sd = df.groupby(["Season","Severity"]).size().unstack(fill_value=0).reindex(seas_ord,fill_value=0)
sp = sd.div(sd.sum(axis=1),axis=0)*100
bot = np.zeros(len(sp))
for sev,color in SEV_C.items():
    if sev in sp.columns:
        ax.bar(seas_ord,sp[sev],bottom=bot,color=color,
               label=f"Sev {sev}",edgecolor="#ffffff08")
        bot += sp[sev].values
ax.set_title("Severity Distribution by Season (%)"); ax.set_ylabel("Percentage (%)")
ax.legend(fontsize=8,loc="upper right"); nsp(ax); ax.grid(axis="y")

# Duration by time period
ax = axes[1,2]; ax.set_facecolor(AXBG)
if "Duration_min" in df.columns:
    td = df.groupby("Time_Period",observed=True)["Duration_min"].agg(["mean","median"])
    x  = range(len(td)); w=0.38
    b1 = ax.bar([i-w/2 for i in x],td["mean"],  w,color=C1,label="Mean",  edgecolor="#ffffff08")
    b2 = ax.bar([i+w/2 for i in x],td["median"],w,color=C3,label="Median",edgecolor="#ffffff08")
    ax.set_xticks(list(x)); ax.set_xticklabels(td.index,rotation=10,ha="right",fontsize=8)
    for bg in [b1,b2]:
        ax.bar_label(bg,fmt="%.0f",label_type="center",color="white",fontsize=8)
    ax.set_title("Accident Duration by Time Period (min)")
    ax.set_ylabel("Duration (min)"); ax.legend(fontsize=8); nsp(ax); ax.grid(axis="y")

plt.tight_layout(pad=3)
save_fig(fig,"05_temporal_patterns.png")

# ═════════════════════════════════════════════════════════════════════════════
# CHART 6  ── CORRELATION & SEVERITY ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
print("  [6/7] Correlation & Severity Analysis …")

NUM_COLS=[c for c in ["Severity","Temperature(F)","Humidity(%)","Pressure(in)",
                       "Visibility(mi)","Wind_Speed(mph)","Precipitation(in)",
                       "Distance(mi)","Duration_min","Hour","Month","Weekday"]
          if c in df.columns]

fig,axes = plt.subplots(2,3,figsize=(24,13))
fig.patch.set_facecolor(BG)
fig.suptitle("Correlation Analysis & Severity Deep Dive",
             fontsize=17,fontweight="bold",color="white",y=1.01)

# Correlation heatmap
ax = axes[0,0]; ax.set_facecolor(AXBG)
corr = df[NUM_COLS].corr()
mask = np.triu(np.ones_like(corr,dtype=bool))
sns.heatmap(corr,mask=mask,ax=ax,cmap="coolwarm",center=0,
            annot=True,fmt=".2f",linewidths=0.4,linecolor="#0d0d1a",
            annot_kws={"size":7,"color":"white"},cbar_kws={"shrink":0.8})
ax.set_xticklabels(ax.get_xticklabels(),color="white",rotation=40,ha="right",fontsize=7)
ax.set_yticklabels(ax.get_yticklabels(),color="white",rotation=0,fontsize=7)
ax.tick_params(colors="white"); ax.set_title("Feature Correlation Heatmap")

# Severity correlation bar
ax = axes[0,1]; ax.set_facecolor(AXBG)
sc  = corr["Severity"].drop("Severity").sort_values()
clr = [C5 if v>0 else C6 for v in sc.values]
bars= ax.barh(sc.index,sc.values,color=clr,edgecolor="#ffffff08")
ax.axvline(0,color="#aaaacc",lw=1)
for b,v in zip(bars,sc.values):
    ax.text(v+(.003 if v>=0 else -.003),b.get_y()+b.get_height()/2,
            f"{v:.3f}",va="center",ha="left" if v>=0 else "right",color="white",fontsize=8)
ax.set_title("Feature Correlation with Severity"); ax.set_xlabel("Pearson r")
nsp(ax); ax.grid(axis="x")

# Distance distribution by severity
ax = axes[0,2]; ax.set_facecolor(AXBG)
if "Distance(mi)" in df.columns:
    for sev,color in SEV_C.items():
        data=df[df["Severity"]==sev]["Distance(mi)"].clip(0,5)
        if len(data)>10:
            data.plot.kde(ax=ax,color=color,lw=2,label=f"Sev {sev}")
    ax.set_title("Road Closure Distance by Severity (mi)")
    ax.set_xlabel("Distance (miles)"); ax.legend(fontsize=8)
    nsp(ax); ax.grid(axis="y"); ax.set_xlim(0,5)

# Top 10 cities
ax = axes[1,0]; ax.set_facecolor(AXBG)
if "City" in df.columns:
    tc = df["City"].value_counts().head(10)
    bars=ax.barh(tc.index[::-1],tc.values[::-1],
                 color=[PAL[i%6] for i in range(10)][::-1],edgecolor="#ffffff08")
    for b,v in zip(bars,tc.values[::-1]):
        ax.text(v+3,b.get_y()+b.get_height()/2,str(v),va="center",color="white",fontsize=9)
    ax.set_title("Top 10 Cities by Accident Count"); ax.set_xlabel("Accidents")
    nsp(ax); ax.grid(axis="x")

# Avg severity by state
ax = axes[1,1]; ax.set_facecolor(AXBG)
if "State" in df.columns:
    top15   = df["State"].value_counts().head(15).index
    st_sev  = df.groupby("State")["Severity"].mean().reindex(top15).sort_values()
    clr=[C6 if v>2.1 else C5 if v<1.9 else C4 for v in st_sev.values]
    bars=ax.barh(st_sev.index,st_sev.values,color=clr,edgecolor="#ffffff08")
    ax.axvline(df["Severity"].mean(),color=C4,ls="--",lw=1.5,
               label=f"National avg {df['Severity'].mean():.2f}")
    for b,v in zip(bars,st_sev.values):
        ax.text(v+0.01,b.get_y()+b.get_height()/2,f"{v:.2f}",va="center",color="white",fontsize=9)
    ax.set_title("Avg Severity — Top 15 States (by volume)")
    ax.set_xlabel("Avg Severity"); ax.legend(fontsize=8); nsp(ax); ax.grid(axis="x")

# Weather group severity stacked %
ax = axes[1,2]; ax.set_facecolor(AXBG)
if "Weather_Group" in df.columns:
    ws = df.groupby("Weather_Group")["Severity"].value_counts(normalize=True).unstack(fill_value=0)*100
    ws = ws.reindex(columns=[1,2,3,4],fill_value=0)
    bot=np.zeros(len(ws))
    for sev,color in SEV_C.items():
        if sev in ws.columns:
            ax.bar(ws.index,ws[sev],bottom=bot,color=color,
                   label=f"Sev {sev}",edgecolor="#ffffff08",width=0.7)
            bot+=ws[sev].values
    ax.set_title("Severity Mix by Weather Group (%)")
    ax.set_ylabel("Percentage (%)"); ax.legend(fontsize=8,loc="upper right")
    plt.setp(ax.get_xticklabels(),rotation=25,ha="right")
    nsp(ax); ax.grid(axis="y")

plt.tight_layout(pad=3)
save_fig(fig,"06_correlation_severity.png")

# ═════════════════════════════════════════════════════════════════════════════
# CHART 7  ── FINAL SUMMARY DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════
print("  [7/7] Final Summary Dashboard …")

fig = plt.figure(figsize=(26,15))
fig.patch.set_facecolor(BG)
fig.suptitle("Traffic Accident Analysis — Final Dashboard  |  Prodigy InfoTech Task-05",
             fontsize=20,fontweight="bold",color="white",y=1.01)
gs = gridspec.GridSpec(2,4,figure=fig,hspace=0.52,wspace=0.42)

# KPI cards
ax = fig.add_subplot(gs[0,0]); ax.set_facecolor(AXBG); ax.axis("off")
total   = len(df)
avg_sev = df["Severity"].mean()
sev3p   = (df["Severity"]>=3).mean()*100
peak_hr = df["Hour"].value_counts().idxmax()
peak_dy = DAY_MAP[df["Weekday"].value_counts().idxmax()]
worst_w = df.groupby("Weather_Group")["Severity"].mean().idxmax() if "Weather_Group" in df.columns else "N/A"

kpis=[("Total Accidents",f"{total:,}",C1),
      ("Avg Severity",f"{avg_sev:.2f}/4",C4),
      ("Severe (≥3)",f"{sev3p:.1f}%",C6),
      ("Peak Hour",f"{peak_hr:02d}:00",C2),
      ("Peak Day",peak_dy,C3),
      ("Worst Weather",worst_w,C5)]
for idx,(name,val,color) in enumerate(kpis):
    col=idx%2; row=idx//2
    ax.text(col*.52+.03,.93-row*.35,name,fontsize=10,color="#aaaacc",
            transform=ax.transAxes,va="top")
    ax.text(col*.52+.03,.82-row*.35,val,fontsize=17,fontweight="bold",color=color,
            transform=ax.transAxes,va="top")
ax.set_title("Key Performance Indicators",color="white")

# Hourly bar
ax = fig.add_subplot(gs[0,1]); ax.set_facecolor(AXBG)
hr2=df.groupby("Hour").size()
ch2=[C6 if h in list(range(7,10))+list(range(17,20)) else C1 for h in hr2.index]
ax.bar(hr2.index,hr2.values,color=ch2,edgecolor="#ffffff08",width=0.85)
ax.set_title("Accidents by Hour"); ax.set_xlabel("Hour"); ax.set_ylabel("Count")
ax.set_xticks(range(0,24,3)); nsp(ax); ax.grid(axis="y")

# Severity donut
ax = fig.add_subplot(gs[0,2]); ax.set_facecolor(AXBG)
sv2=df["Severity"].value_counts().sort_index()
ax.pie(sv2.values,
       labels=[f"Sev {i}\n({v:,})" for i,v in zip(sv2.index,sv2.values)],
       colors=[SEV_C.get(i,C1) for i in sv2.index],
       autopct="%1.1f%%",startangle=140,
       wedgeprops={"edgecolor":"#0d0d1a","linewidth":2,"width":0.55},
       textprops={"color":"white","fontsize":9})
ax.set_title("Severity Split")

# Weather group count
ax = fig.add_subplot(gs[0,3]); ax.set_facecolor(AXBG)
if "Weather_Group" in df.columns:
    wg2=df["Weather_Group"].value_counts()
    ax.barh(wg2.index[::-1],wg2.values[::-1],
            color=[PAL[i%6] for i in range(len(wg2))][::-1],edgecolor="#ffffff08")
    for b,v in zip(ax.patches,wg2.values[::-1]):
        ax.text(v+2,b.get_y()+b.get_height()/2,str(v),va="center",color="white",fontsize=9)
    ax.set_title("Accidents by Weather Group"); ax.set_xlabel("Count")
    nsp(ax); ax.grid(axis="x")

# Day × Hour heatmap
ax = fig.add_subplot(gs[1,0:2]); ax.set_facecolor(AXBG)
hw2=df.groupby(["Weekday","Hour"]).size().unstack(fill_value=0)
hw2.index=[DAY_MAP[i] for i in hw2.index]
sns.heatmap(hw2,ax=ax,cmap="YlOrRd",linewidths=0.1,linecolor=BG,
            cbar_kws={"shrink":0.8,"label":"Accidents"})
ax.set_title("Accident Volume Heatmap — Weekday × Hour")
ax.set_xlabel("Hour"); ax.set_ylabel("")
ax.tick_params(colors="white")
ax.set_xticklabels(ax.get_xticklabels(),color="white",fontsize=7,rotation=90)
ax.set_yticklabels(ax.get_yticklabels(),color="white",rotation=0)

# Mini scatter map
ax = fig.add_subplot(gs[1,2:]); ax.set_facecolor("#0a0a18")
ax.set_xlim(-126,-66); ax.set_ylim(24,50); ax.set_aspect("equal")
ms=map_df.sample(min(3000,len(map_df)),random_state=42)
for sev in [1,2,3,4]:
    sub=ms[ms["Severity"]==sev]
    ax.scatter(sub["Start_Lng"],sub["Start_Lat"],
               c=SEV_C.get(sev,C1),alpha=0.25+sev*.05,s=1+sev,
               label=f"Sev {sev}",zorder=sev+1)
ax.set_title("Accident Hotspots — USA",color="white")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.legend(fontsize=8,loc="lower right",facecolor=AXBG,edgecolor="#333355")
ax.grid(alpha=0.2)

plt.tight_layout(pad=3)
save_fig(fig,"07_summary_dashboard.png")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL REPORT
# ─────────────────────────────────────────────────────────────────────────────
sev1=(df["Severity"]==1).sum(); sev2=(df["Severity"]==2).sum()
sev3=(df["Severity"]==3).sum(); sev4=(df["Severity"]==4).sum()

print("\n" + "=" * 68)
print("  FINAL INSIGHTS REPORT")
print("=" * 68)
print(f"""
  Records Analysed   : {total:,}
  States Covered     : {df['State'].nunique()}
  Cities Covered     : {df['City'].nunique() if 'City' in df.columns else 'N/A'}
  Years Covered      : {sorted(df['Year'].unique())}

  ── Severity Distribution ────────────────────────────────────
  Severity 1 (Low)     : {sev1:,} ({sev1/total*100:.1f}%)
  Severity 2 (Moderate): {sev2:,} ({sev2/total*100:.1f}%)
  Severity 3 (High)    : {sev3:,} ({sev3/total*100:.1f}%)
  Severity 4 (Severe)  : {sev4:,} ({sev4/total*100:.1f}%)
  Average Severity     : {avg_sev:.3f} / 4.0

  ── Peak Times ───────────────────────────────────────────────
  Peak Hour            : {peak_hr:02d}:00
  Peak Day             : {peak_dy}
  Peak Month           : {MONTH_MAP.get(int(df['Month'].value_counts().idxmax()),'N/A')}

  ── Contributing Factors ─────────────────────────────────────
  Common Weather       : {df['Weather_Condition'].value_counts().idxmax()}
  Worst Weather Group  : {worst_w}
  Top State            : {df['State'].value_counts().idxmax()}
  Top City             : {df['City'].value_counts().idxmax() if 'City' in df.columns else 'N/A'}

  ── Output Charts ────────────────────────────────────────────
  01_overview_dashboard.png
  02_weather_factors.png
  03_road_conditions.png
  04_hotspot_map.png
  05_temporal_patterns.png
  06_correlation_severity.png
  07_summary_dashboard.png

  Saved to : {OUTPUT_DIR}
""")
print("=" * 68)
print("  ✅  Task 05 Complete!  7 charts saved to  output/  folder.")
print("=" * 68)
