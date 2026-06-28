# Prodigy InfoTech — Data Science Internship
## Task 05: Traffic Accident Data Analysis & Visualization

### 📁 Folder Structure
```
Prodigy_DS_Task05/
├── task05_accident_analysis.py      ← Main script (run this)
├── README.md                        ← This file
├── dataset/
│   └── us_accidents_sample.csv      ← Auto-generated (10,000 rows)
│       OR US_Accidents_March23.csv  ← Place real Kaggle file here
└── output/
    ├── 01_overview_dashboard.png
    ├── 02_weather_factors.png
    ├── 03_road_conditions.png
    ├── 04_hotspot_map.png
    ├── 05_temporal_patterns.png
    ├── 06_correlation_severity.png
    └── 07_summary_dashboard.png
```

### 🚀 How to Run (Windows / Mac / Linux)
```
pip install pandas matplotlib seaborn numpy scipy
python task05_accident_analysis.py
```

### 📊 7 Charts Generated
| # | File | What It Shows |
|---|------|---------------|
| 1 | overview_dashboard | Severity, hourly, daily, monthly, top states |
| 2 | weather_factors | Weather conditions, temp, visibility, humidity |
| 3 | road_conditions | Road surface, lighting, infrastructure impact |
| 4 | hotspot_map | Geographic scatter + density heatmap (USA) |
| 5 | temporal_patterns | Month×Hour heatmap, yearly trend, season analysis |
| 6 | correlation_severity | Pearson heatmap, city/state ranks, distance KDE |
| 7 | summary_dashboard | Full KPI summary, all key patterns combined |

### 🔑 Key Findings
- Snow/Ice road conditions → highest avg severity
- Peak accident hours: 7–9 AM and 5–7 PM (rush hours)
- Friday has highest accident volume
- Fog/Haze & Storm weather increases severity
- Dark unlighted roads → higher severity than daylight

### 🌐 Optional: Real Kaggle Dataset
1. Download from: https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
2. Place US_Accidents_March23.csv in dataset/ folder
3. Run the script — it will auto-detect and use the real data

### 🧰 Libraries Used
pandas · numpy · matplotlib · seaborn · scipy
