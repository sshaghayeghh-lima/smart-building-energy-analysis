# Smart Building Energy Analysis

Analysis and short-term prediction of household energy use from **IoT sensor data** (ZigBee temperature and humidity sensors in 9 rooms, energy meters, and outside weather), built with **Python, pandas, matplotlib and scikit-learn**.

## Business question
When and why does a home use the most energy, and can we predict its energy use from sensor data?
Knowing this helps with **energy planning**, **shifting usage to cheaper hours**, and **detecting unusual consumption**.

## Data
- About 4.5 months of data from a low-energy house in Belgium, one row every 10 minutes (~19,700 rows)
- Temperature and humidity in 9 rooms, appliance and lighting energy use, outside weather
- Source: L. Candanedo, *Appliances Energy Prediction*, UCI Machine Learning Repository, [doi.org/10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G) (CC BY 4.0). The CSV file is not included here; download it from the link and put `energydata_complete.csv` in this folder.

## Key findings

### 1. Energy use peaks around 18:00
![Energy by hour](energy_by_hour.png)
Usage is lowest at night and peaks in the early evening, when residents come home from work or school.

### 2. Weekends look different
![Weekday vs weekend](weekday_vs_weekend.png)
**Hypothesis:** if the evening peak comes from people returning home, weekends should differ.
**Result:** confirmed. On weekends, daytime usage is higher because the house is occupied during the day.

### 3. Behaviour matters more than room conditions
![Correlation](correlation.png)
- Time of day has the strongest positive correlation with energy use.
- Outside humidity has the strongest negative correlation, but this is likely **not causal**: humidity is higher at night, when people sleep. *Correlation is not causation.*
- The two random control variables in the dataset show a correlation of about 0, a useful sanity check.

## Prediction model

| Model | Mean absolute error |
|---|---|
| Baseline (always predict the average) | 52.6 Wh |
| Random Forest with all sensor data | 173.4 Wh (worse than baseline) |
| **Random Forest with lag features** | **40.3 Wh (about 23% better than baseline)** |

### What went wrong first, and how I fixed it
- The first model was **worse than the simple baseline**.
- **Diagnosis: data drift.** The model was trained on winter data (average outside temperature 5.9 °C) and tested on spring data (13.6 °C), so it saw temperatures it had never seen before.
- **Fix: feature engineering.** I removed season-dependent temperature features and added **lag features** (energy use 10 minutes ago and the average of the last hour).
- The train/test split is **by time** (first 80% to train, last 20% to test), so the model never sees the future.

![Prediction](prediction.png)

The most important input is energy use in the previous 10 minutes (about 61% of feature importance). The model follows the daily routine well, but it cannot predict sudden spikes (for example an oven or kettle being switched on), because these depend on momentary human decisions. Those unexpected spikes are a good starting point for **anomaly detection**.

**Limitation:** the model predicts 10 minutes ahead. Longer forecasts (for example next day) would need a different approach.

## How to run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 explore.py   # analysis and charts
python3 model.py     # prediction model
```

## Next steps
- Anomaly detection for unusual energy use
- Web dashboard (Node.js) to show the results
- Business case: estimated savings for an office building

## Author
Shaghayegh Ramezani Lima, Electrical Engineer and MBA (Smart Industry) student, Amsterdam
