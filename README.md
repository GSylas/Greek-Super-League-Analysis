# Greek Super League - Data Analysis

Streamlit dashboard with team, player, matchday, and per-match analysis for the
Stoiximan Super League (Greece), built on data scraped from Sofascore.

## Contents

- `streamlit_app.py` - the Streamlit dashboard (entry point for deployment)
- `requirements.txt` - Python dependencies for the dashboard
- `output/` - scraped season data (CSV/JSON) that the dashboard reads
- `scrape_greek_super_league.py` - the scraper used to produce `output/` (not needed to run the dashboard itself; see note below)

## Run locally

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder's contents to a **new GitHub repository** (steps below).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **"New app"**, pick the repository, branch `main`, and set the main file path to `streamlit_app.py`.
4. Deploy. Streamlit Cloud installs `requirements.txt` automatically.

## Push to GitHub (first time)

From inside this folder:

```
git init
git add .
git commit -m "Initial commit: Greek Super League dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

(Create the empty repository on GitHub first - no README/license/.gitignore selected there, since this folder already has its own.)

## Updating data for a new matchday

Re-run the scraper (needs its own extra dependencies - `pip install ScraperFC pandas tqdm pyyaml`):

```
python scrape_greek_super_league.py --year "26/27"
```

Then commit and push the updated `output/` folder - Streamlit Cloud redeploys automatically on every push to the connected branch.
