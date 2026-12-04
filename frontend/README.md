# Disaster Response Management — Frontend

A simplified local frontend for the college disaster-response project. It opens directly to the dashboard: no login, signup, account, or password is required.

## Included screens

- Dashboard and disaster reports
- ML impact prediction
- Resource allocation and inventory
- Warehouses, response teams, and volunteers
- Analytics, notifications, and a response knowledge base

## Removed from the frontend

- Login, signup, profile, and token handling
- Multi-language translation UI and runtime requests
- Map tiles and external map/font requests
- Background polling; data refreshes when a screen opens or the user clicks Refresh

## Run locally

Start the cleaned backend first in a separate terminal:

```powershell
cd ..\backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Then start the frontend:

```powershell
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend calls the local API at `http://127.0.0.1:8000/api/v1` by default. Copy `.env.example` to `.env` only if you need to change that address.

## Notes

The route tab shows locally calculated distance and ETA estimates, not turn-by-turn navigation. Weather fields in new reports use local demonstration defaults unless entered. This is a college-project demo, not a production emergency response system.
