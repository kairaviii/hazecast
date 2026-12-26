# Delhi AQI forecaster

## Run it in VS Code
1. Install Python 3.10 or newer and the VS Code "Python" extension.
2. Unzip, then File > Open Folder > delhi_aqi.
3. Open a terminal (Ctrl+`) and run:

       python -m venv .venv
       .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
       pip install -r requirements.txt
       streamlit run app.py

It opens at http://localhost:8501. Internet is needed.

## How it works
- data.py: downloads hourly data, converts it to daily Indian AQI (CPCB breakpoints).
- model.py: features = recent AQI, pollutants, forecast weather, season. One model per day ahead.
- app.py: the dashboard.

## Ideas to improve accuracy
- Train on official CPCB station data.
- Add stubble-fire counts (NASA FIRMS) and Diwali dates.
