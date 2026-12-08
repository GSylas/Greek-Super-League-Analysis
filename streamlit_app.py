"""
Greek Super League - Player Stats Dashboard

Δύο tabs:
  1. Player Total Stats     -> output/<season>/season_player_stats_total.csv
  2. Player Stats per 90mins -> output/<season>/season_player_stats_per90.csv

Σε κάθε tab: top 10 expected goals (bar chart + table), και από κάτω
το ίδιο αλλά με expected goals χωρίς penalties (npxG).
"""

import ast
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_element_key_counter = itertools.count()


def _next_key(prefix: str) -> str:
    """Μοναδικό key για κάθε st.plotly_chart/st.dataframe - νεότερα Streamlit απαιτούν
    μοναδικό element id, και πολλά reusable render functions καλούνται επανειλημμένα
    (π.χ. total vs per90 tab) με πανομοιότυπους τίτλους, οπότε το auto-generated id
    μπορεί να συγκρούεται (StreamlitDuplicateElementId)."""
    return f"{prefix}_{next(_element_key_counter)}"


DATA_DIR = Path(__file__).parent / "output"
PENALTY_XG = 0.79  # τυπική μέση xG τιμή ενός penalty, χρησιμοποιείται για τον υπολογισμό του npxG

# Ενδεικτικά χρώματα ομάδων (primary club color) για τα γραφήματα.
# Πρόσθεσε/άλλαξε ελεύθερα ανά ομάδα.
TEAM_COLORS = {
    "AEK Athens": "#FFD500",
    "AE Kifisia": "#0B387C",
    "APO Levadiakos": "#A0EC73",
    "APS Atromitos Athinon": "#13C9E9",
    "Aris Thessaloniki": "#C9A227",
    "Asteras Aktor": "#C7D833",
    "GFS Panetolikos": "#686905",
    "NPS Volos": "#F0535B",
    "OFI Crete": "#F3642B",
    "Olympiacos FC": "#E2231A",
    "PAOK": "#1A1A1A",
    "POT Iraklis": "#0047E0",
    "PS Kalamata": "#B627AF",
    "Panathinaikos FC": "#1E7B34",
}
DEFAULT_TEAM_COLOR = "#888888"

st.set_page_config(page_title="Greek Super League - Data Analysis", layout="wide")


def get_seasons() -> list[str]:
    if not DATA_DIR.exists():
        return []
    return sorted((p.name for p in DATA_DIR.iterdir() if p.is_dir()), reverse=True)


# Βασικά "απόλυτα" στατιστικά (goals/assists/passes/shots) - στο per-90 tab είναι decimal
# rates, παραπλανητικά σε top10 table, οπότε τα παίρνουμε πάντα από το total csv.
# Το minutesPlayed μπαίνει κι αυτό εδώ ώστε να είναι πάντα τα πραγματικά season minutes
# (χρησιμοποιείται και για το >180 λεπτών φίλτρο, ίδιο και στα δύο tabs).
# Τα υπόλοιπα προστιθέμενα stats (dribbles, tackles, cards, saves κλπ.) ΔΕΝ μπαίνουν εδώ -
# στο per90 tab παραμένουν per-90 rates από το δικό τους csv, όπως έχει νόημα εκεί.
ABSOLUTE_COUNT_COLS = ["goals", "assists", "totalShots", "keyPasses", "accuratePasses", "totalPasses", "minutesPlayed", "penaltyGoals"]
ALL_TEAMS_OPTION = "All Teams"


@st.cache_data
def get_min_minutes_filter(season: str) -> int:
    """Μισά λεπτά από τα διαθέσιμα παιχνίδια της σεζόν μέχρι τώρα (ολοκληρωμένα rounds * 90 / 2).
    Χρησιμοποιείται σε rate-based top10 (pass accuracy, rating κλπ.) για να αποφύγουμε
    μικρό-δείγμα θόρυβο. Μεγαλώνει αυτόματα καθώς προχωράει η σεζόν."""
    matches_df = pd.read_csv(DATA_DIR / season / "season_matches.csv")
    games_played = matches_df.loc[matches_df["status"] == "Ended", "round"].nunique()
    return int(games_played * 90 / 2)


@st.cache_data
def load_stats(season: str, kind: str) -> pd.DataFrame:
    path = DATA_DIR / season / f"season_player_stats_{kind}.csv"
    df = pd.read_csv(path)

    # Λόγοι/ποσοστά (xG/shot, pass accuracy %, dribble success %) υπολογίζονται ΠΡΙΝ
    # αντικατασταθούν οι απόλυτες στήλες - μαθηματικά ισοδύναμο (το per-90 scaling
    # ακυρώνεται στον λόγο), οπότε δεν επηρεάζεται από το merge που ακολουθεί.
    df["npxG"] = (df["expectedGoals"] - df["penaltiesTaken"].fillna(0) * PENALTY_XG).clip(lower=0)
    df["xgPerShot"] = df["expectedGoals"] / df["totalShots"].replace(0, np.nan)
    df["npxgPerShot"] = df["npxG"] / df["totalShots"].replace(0, np.nan)
    df["passAccuracyPct"] = df["accuratePasses"] / df["totalPasses"].replace(0, np.nan) * 100

    # Διατηρούμε τη "φυσική" βάση των goals (per-90 rate στο per90 tab, total στο total
    # tab) πριν το merge, ώστε το Goals-vs-xG scatter να συγκρίνει μεγέθη ίδιας βάσης.
    df["goalsForScatter"] = df["goals"]

    if kind == "per90":
        total_df = pd.read_csv(DATA_DIR / season / "season_player_stats_total.csv")
        df = df.drop(columns=ABSOLUTE_COUNT_COLS).merge(
            total_df[["player id", *ABSOLUTE_COUNT_COLS]], on="player id", how="left"
        )

    df["defensiveActions"] = df["tackles"].fillna(0).astype(int) + df["interceptions"].fillna(0).astype(int)
    df["totalCards"] = df["yellowCards"].fillna(0).astype(int) + df["redCards"].fillna(0).astype(int)
    df["goalsExcludingPenalties"] = df["goals"].fillna(0) - df["penaltyGoals"].fillna(0)

    return df


@st.cache_data
def load_team_stats(season: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / season / "season_team_stats.csv")
    df["defensiveActions"] = df["tackles"].fillna(0).astype(int) + df["interceptions"].fillna(0).astype(int)
    df["totalCards"] = (
        df["yellowCards"].fillna(0).astype(int)
        + df["redCards"].fillna(0).astype(int)
        + df["yellowRedCards"].fillna(0).astype(int)
    )
    df["shotsPerMatch"] = df["shots"] / df["matches"].replace(0, np.nan)
    df["bigChancesCreatedPerMatch"] = df["bigChancesCreated"] / df["matches"].replace(0, np.nan)
    df = df.merge(compute_team_xg_conceded(season), on="teamName", how="left")
    df["expectedGoalsDiff"] = df["expectedGoals"] - df["expectedGoalsConceded"]
    return df


@st.cache_data
def compute_standings(season: str) -> pd.DataFrame:
    """Standings (Played/Won/Drawn/Lost/GF/GA/GD/Points) από τα ολοκληρωμένα ματς
    του season_matches.csv - δεν υπάρχει έτοιμο στο season_team_stats.csv."""
    matches_df = pd.read_csv(DATA_DIR / season / "season_matches.csv")
    played = matches_df[matches_df["status"] == "Ended"].copy()

    records: dict[str, dict] = {}

    def team_record(team: str) -> dict:
        return records.setdefault(
            team, {"Team": team, "Played": 0, "Won": 0, "Drawn": 0, "Lost": 0, "GF": 0, "GA": 0}
        )

    for row in played.itertuples():
        home_score, away_score = int(row.home_score), int(row.away_score)
        home, away = team_record(row.home_team), team_record(row.away_team)

        home["Played"] += 1
        away["Played"] += 1
        home["GF"] += home_score
        home["GA"] += away_score
        away["GF"] += away_score
        away["GA"] += home_score

        if home_score > away_score:
            home["Won"] += 1
            away["Lost"] += 1
        elif home_score < away_score:
            away["Won"] += 1
            home["Lost"] += 1
        else:
            home["Drawn"] += 1
            away["Drawn"] += 1

    standings = pd.DataFrame(records.values())
    standings["GD"] = standings["GF"] - standings["GA"]
    standings["Points"] = standings["Won"] * 3 + standings["Drawn"]
    standings = standings.sort_values(
        ["Points", "GD", "GF"], ascending=False
    ).reset_index(drop=True)
    standings.insert(0, "Position", range(1, len(standings) + 1))
    return standings


@st.cache_data
def compute_team_xg_conceded(season: str) -> pd.DataFrame:
    """xG Conceded ανά ομάδα (= το xG που δημιούργησε ο αντίπαλος σε κάθε αγώνα) -
    δεν υπάρχει έτοιμη 'expectedGoalsAgainst' στήλη στο season_team_stats.csv, οπότε το
    αθροίζουμε από το 'Match overview' group του team_stats.csv κάθε αγώνα."""
    matches_df = pd.read_csv(DATA_DIR / season / "season_matches.csv")
    played = matches_df[matches_df["status"] == "Ended"]

    conceded: dict[str, float] = {}

    def add(team: str, value: float) -> None:
        conceded[team] = conceded.get(team, 0.0) + value

    for row in played.itertuples():
        team_stats = load_match_team_stats(season, int(row.match_id))
        xg_row = team_stats[
            (team_stats["period"] == "ALL")
            & (team_stats["group"] == "Match overview")
            & (team_stats["key"] == "expectedGoals")
        ]
        if xg_row.empty:
            continue
        home_xg = float(xg_row["homeValue"].iloc[0])
        away_xg = float(xg_row["awayValue"].iloc[0])
        add(row.home_team, away_xg)
        add(row.away_team, home_xg)

    return pd.DataFrame({"teamName": list(conceded.keys()), "expectedGoalsConceded": list(conceded.values())})


@st.cache_data
def compute_points_progression(season: str) -> pd.DataFrame:
    """Αθροιστικοί πόντοι ανά ομάδα/αγωνιστική, από τα ολοκληρωμένα ματς. Γεμίζει τις
    αγωνιστικές χωρίς αγώνα (π.χ. αναβολή) με forward-fill ώστε οι γραμμές να μη σπάνε."""
    matches_df = pd.read_csv(DATA_DIR / season / "season_matches.csv")
    played = matches_df[matches_df["status"] == "Ended"].copy()

    records = []
    for row in played.itertuples():
        home_score, away_score = int(row.home_score), int(row.away_score)
        if home_score > away_score:
            home_pts, away_pts = 3, 0
        elif home_score < away_score:
            home_pts, away_pts = 0, 3
        else:
            home_pts, away_pts = 1, 1
        records.append({"team": row.home_team, "round": int(row.round), "points": home_pts})
        records.append({"team": row.away_team, "round": int(row.round), "points": away_pts})

    points_df = pd.DataFrame(records).groupby(["team", "round"], as_index=False)["points"].sum()

    teams = sorted(points_df["team"].unique())
    max_round = int(points_df["round"].max())
    full_index = pd.MultiIndex.from_product([teams, range(1, max_round + 1)], names=["team", "round"])
    points_df = (
        points_df.set_index(["team", "round"])
        .reindex(full_index, fill_value=0)
        .reset_index()
        .sort_values(["team", "round"])
    )
    points_df["cumulativePoints"] = points_df.groupby("team")["points"].cumsum()
    return points_df


def render_points_progression_chart(season: str) -> None:
    st.markdown("**Points per Matchday**")
    progression_df = compute_points_progression(season)
    team_order = list(compute_standings(season)["Team"])  # ήδη sorted από τη μεγαλύτερη στη μικρότερη βαθμολογία

    fig = px.line(
        progression_df,
        x="round",
        y="cumulativePoints",
        color="team",
        color_discrete_map=TEAM_COLORS,
        category_orders={"team": team_order},
        markers=True,
        labels={"round": "Matchday", "cumulativePoints": "Points", "team": "Team"},
    )
    fig.update_xaxes(dtick=1)
    fig.update_layout(height=550, legend=dict(font=dict(size=10)))
    st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))


def render_top10_section(
    df: pd.DataFrame,
    sort_col: str,
    table_cols: list[str],
    column_labels: dict[str, str],
    numeric_cols: list[str],
    chart_title: str,
    table_title: str,
) -> None:
    top10 = (
        df.nlargest(10, sort_col)[["player", "team", *table_cols]]
        .reset_index(drop=True)
    )

    col_chart, col_table = st.columns([1, 1])

    with col_chart:
        fig = px.bar(
            top10,
            x=sort_col,
            y="player",
            orientation="h",
            color="team",
            color_discrete_map=TEAM_COLORS,
            category_orders={"player": list(top10["player"])},
            title=chart_title,
            labels={sort_col: column_labels.get(sort_col, sort_col), "player": ""},
            text=top10[sort_col].round(2),
        )
        fig.update_traces(marker_cornerradius=8, textangle=0, textposition="outside")
        fig.update_layout(showlegend=False, height=420)
        st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))

    with col_table:
        st.markdown(f"**{table_title}**")
        display_df = top10.rename(columns={"player": "Name", "team": "Team", **column_labels})
        column_config = {
            column_labels.get(col, col): st.column_config.NumberColumn(format="%.2f")
            for col in numeric_cols
        }
        st.dataframe(
            display_df,
            hide_index=True,
            use_container_width=True,
            column_config=column_config,
            height=420,
            key=_next_key("table"),
        )


def render_goals_assists_leaderboard(df: pd.DataFrame, column_labels: dict[str, str]) -> None:
    goals_df = (
        df[["player", "team", "goals"]]
        .sort_values("goals", ascending=False)
        .reset_index(drop=True)
        .rename(columns={"player": "Name", "team": "Team", **column_labels})
    )
    assists_df = (
        df[["player", "team", "assists"]]
        .sort_values("assists", ascending=False)
        .reset_index(drop=True)
        .rename(columns={"player": "Name", "team": "Team", **column_labels})
    )

    col_goals, col_assists = st.columns(2)

    with col_goals:
        st.markdown("**Goals per Player**")
        st.dataframe(goals_df, hide_index=True, use_container_width=True, height=420, key=_next_key("table"))

    with col_assists:
        st.markdown("**Assists per Player**")
        st.dataframe(assists_df, hide_index=True, use_container_width=True, height=420, key=_next_key("table"))


def render_xg_overperformance_scatter(df: pd.DataFrame, kind: str, min_minutes: int) -> None:
    goals_label = "Goals" if kind == "total" else "Goals (per 90)"
    xg_label = "Expected Goals" if kind == "total" else "Expected Goals (per 90)"

    st.markdown("**Goals vs Expected Goals (Overperformance)**")
    st.caption(
        f"Πάνω από τη διακεκομμένη γραμμή = σκοράρει πάνω απ' το αναμενόμενο (xG) - φαίνεται "
        f"και το όνομα. Παίκτες με {min_minutes}+ λεπτά."
    )

    plot_df = df[df["minutesPlayed"] > min_minutes].copy()
    plot_df["label"] = np.where(plot_df["goalsForScatter"] > plot_df["expectedGoals"], plot_df["player"], "")

    fig = px.scatter(
        plot_df,
        x="expectedGoals",
        y="goalsForScatter",
        color="team",
        color_discrete_map=TEAM_COLORS,
        hover_name="player",
        text="label",
        labels={"expectedGoals": xg_label, "goalsForScatter": goals_label},
    )

    max_val = float(max(plot_df["expectedGoals"].max(), plot_df["goalsForScatter"].max())) * 1.05
    fig.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(dash="dash", color="gray"))
    fig.update_traces(
        marker=dict(size=10, line=dict(width=1, color="white")),
        textposition="top center",
        textfont=dict(size=10),
    )
    fig.update_layout(showlegend=False, height=500)
    st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))


def render_team_metric_section(
    df: pd.DataFrame,
    sort_col: str,
    column_labels: dict[str, str],
    numeric_cols: list[str],
    chart_title: str,
    table_title: str,
    extra_table_cols: list[str] | None = None,
) -> None:
    """Bar chart + table με ΟΛΕΣ τις ομάδες (14 - δεν χρειάζεται top10 truncation), sorted desc."""
    table_cols = [sort_col, *(extra_table_cols or [])]
    ranked = (
        df[["teamName", *table_cols]]
        .sort_values(sort_col, ascending=False)
        .reset_index(drop=True)
    )

    col_chart, col_table = st.columns([1, 1])

    with col_chart:
        fig = px.bar(
            ranked,
            x=sort_col,
            y="teamName",
            orientation="h",
            color="teamName",
            color_discrete_map=TEAM_COLORS,
            category_orders={"teamName": list(ranked["teamName"])},
            title=chart_title,
            labels={sort_col: column_labels.get(sort_col, sort_col), "teamName": ""},
            text=ranked[sort_col].round(2),
        )
        fig.update_traces(marker_cornerradius=8, textangle=0, textposition="outside")
        fig.update_layout(showlegend=False, height=480)
        st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))

    with col_table:
        st.markdown(f"**{table_title}**")
        display_df = ranked.rename(columns={"teamName": "Team", **column_labels})
        column_config = {
            column_labels.get(col, col): st.column_config.NumberColumn(format="%.2f")
            for col in numeric_cols
        }
        st.dataframe(
            display_df,
            hide_index=True,
            use_container_width=True,
            column_config=column_config,
            height=480,
            key=_next_key("table"),
        )


def render_team_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    title: str,
    caption: str,
    diagonal_reference: bool = False,
    quadrant_reference: bool = False,
    quadrant_labels: tuple[str, str, str, str] | None = None,
) -> None:
    """quadrant_labels, αν δοθούν, είναι (top-left, top-right, bottom-left, bottom-right)."""
    st.markdown(f"**{title}**")
    st.caption(caption)

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color="teamName",
        color_discrete_map=TEAM_COLORS,
        text="teamName",
        labels={x_col: x_label, y_col: y_label},
    )

    if diagonal_reference:
        max_val = float(max(df[x_col].max(), df[y_col].max())) * 1.05
        fig.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(dash="dash", color="gray"))

    if quadrant_reference:
        x_mean, y_mean = df[x_col].mean(), df[y_col].mean()
        fig.add_vline(x=x_mean, line_dash="dash", line_color="gray")
        fig.add_hline(y=y_mean, line_dash="dash", line_color="gray")

        if quadrant_labels:
            top_left, top_right, bottom_left, bottom_right = quadrant_labels
            x_min, x_max = df[x_col].min(), df[x_col].max()
            y_min, y_max = df[y_col].min(), df[y_col].max()
            pad_x, pad_y = (x_max - x_min) * 0.03, (y_max - y_min) * 0.03
            for x, y, text, xanchor, yanchor in [
                (x_min + pad_x, y_max - pad_y, top_left, "left", "top"),
                (x_max - pad_x, y_max - pad_y, top_right, "right", "top"),
                (x_min + pad_x, y_min + pad_y, bottom_left, "left", "bottom"),
                (x_max - pad_x, y_min + pad_y, bottom_right, "right", "bottom"),
            ]:
                fig.add_annotation(
                    x=x, y=y, text=text, showarrow=False, xanchor=xanchor, yanchor=yanchor,
                    font=dict(size=11, color="gray"),
                )

    fig.update_traces(
        marker=dict(size=12, line=dict(width=1, color="white")),
        textposition="top center",
        textfont=dict(size=10),
    )
    fig.update_layout(showlegend=False, height=550)
    st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))


def render_standings_table(season: str) -> None:
    st.subheader("Standings")
    standings = compute_standings(season)
    st.dataframe(
        standings.rename(columns={"GF": "Goals For", "GA": "Goals Against"}),
        hide_index=True,
        use_container_width=True,
        height=(len(standings) + 1) * 35 + 3,
        key=_next_key("table"),
    )


def render_team_tab(season: str) -> None:
    df = load_team_stats(season)

    labels = {
        "goalsScored": "Goals Scored",
        "expectedGoals": "Expected Goals",
        "expectedGoalsConceded": "Expected Goals Conceded",
        "expectedGoalsDiff": "Expected Goals Differential",
        "shots": "Shots",
        "shotsPerMatch": "Shots per Match",
        "bigChancesCreated": "Big Chances Created",
        "bigChancesCreatedPerMatch": "Big Chances Created per Match",
        "goalsConceded": "Goals Conceded",
        "cleanSheets": "Clean Sheets",
        "goalsPrevented": "Goals Prevented",
        "defensiveActions": "Defensive Actions",
        "averageBallPossession": "Possession %",
        "accuratePassesPercentage": "Pass Accuracy %",
        "fouls": "Fouls",
        "totalCards": "Total Cards",
        "duelsWonPercentage": "Duels Won %",
        "aerialDuelsWonPercentage": "Aerial Duels Won %",
        "groundDuelsWonPercentage": "Ground Duels Won %",
        "accurateCrossesPercentage": "Cross Accuracy %",
        "accurateCrosses": "Accurate Crosses",
        "totalCrosses": "Total Crosses",
        "accurateLongBallsPercentage": "Long Ball Accuracy %",
        "accurateLongBalls": "Accurate Long Balls",
        "totalLongBalls": "Total Long Balls",
        "kilometersCovered": "Kilometers Covered",
        "numberOfSprints": "Number of Sprints",
    }

    render_standings_table(season)

    st.divider()

    render_points_progression_chart(season)

    st.divider()

    st.subheader("Attack Ranking")

    render_team_metric_section(
        df, sort_col="goalsScored", column_labels=labels, numeric_cols=[],
        chart_title="Goals Scored", table_title="Goals Scored",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="expectedGoals", column_labels=labels, numeric_cols=["expectedGoals"],
        chart_title="Expected Goals", table_title="Expected Goals",
    )

    st.divider()

    render_team_scatter(
        df, x_col="expectedGoals", y_col="goalsScored",
        x_label="Expected Goals", y_label="Goals Scored",
        title="Goals vs Expected Goals (Attack Efficiency)",
        caption="Πάνω από τη διακεκομμένη γραμμή = σκοράρει πάνω απ' το αναμενόμενο (xG).",
        diagonal_reference=True,
    )

    st.divider()

    render_team_metric_section(
        df, sort_col="expectedGoalsConceded", column_labels=labels, numeric_cols=["expectedGoalsConceded"],
        chart_title="Expected Goals Conceded", table_title="Expected Goals Conceded",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="expectedGoalsDiff", column_labels=labels, numeric_cols=["expectedGoalsDiff"],
        chart_title="Expected Goals Differential (xG For - xG Against)",
        table_title="Expected Goals Differential (xG For - xG Against)",
    )

    st.divider()

    render_team_scatter(
        df, x_col="expectedGoals", y_col="expectedGoalsConceded",
        x_label="Expected Goals (For)", y_label="Expected Goals Conceded (Against)",
        title="Expected Goals For vs Against",
        caption="Οι διακεκομμένες γραμμές είναι ο μέσος όρος της σεζόν σε κάθε άξονα - δείχνουν πού τοποθετείται κάθε ομάδα σε σχέση με τον μέσο όρο.",
        quadrant_reference=True,
        quadrant_labels=("Struggling", "High Tempo / Open", "Low Event / Cagey", "Dominant"),
    )

    st.divider()

    render_team_metric_section(
        df, sort_col="shotsPerMatch", column_labels=labels, numeric_cols=["shotsPerMatch"],
        chart_title="Shots per Match", table_title="Shots per Match",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="bigChancesCreatedPerMatch", column_labels=labels, numeric_cols=["bigChancesCreatedPerMatch"],
        chart_title="Big Chances Created per Match", table_title="Big Chances Created per Match",
    )

    st.divider()

    st.subheader("Defense Ranking")

    render_team_metric_section(
        df, sort_col="goalsConceded", column_labels=labels, numeric_cols=[],
        chart_title="Goals Conceded", table_title="Goals Conceded",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="cleanSheets", column_labels=labels, numeric_cols=[],
        chart_title="Clean Sheets", table_title="Clean Sheets",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="goalsPrevented", column_labels=labels, numeric_cols=["goalsPrevented"],
        chart_title="Goals Prevented", table_title="Goals Prevented",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="defensiveActions", column_labels=labels, numeric_cols=[],
        chart_title="Defensive Actions (Tackles + Interceptions)",
        table_title="Defensive Actions (Tackles + Interceptions)",
    )

    st.divider()

    render_team_scatter(
        df, x_col="averageBallPossession", y_col="accuratePassesPercentage",
        x_label="Possession %", y_label="Pass Accuracy %",
        title="Possession vs Pass Accuracy",
        caption="Στυλ παιχνιδιού ανά ομάδα - ποιες ομάδες κρατάνε την μπάλα και περνάνε με ακρίβεια.",
    )

    st.divider()

    st.subheader("Discipline & Duels")

    render_team_metric_section(
        df, sort_col="fouls", column_labels=labels, numeric_cols=[],
        chart_title="Fouls", table_title="Fouls",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="totalCards", column_labels=labels, numeric_cols=[],
        chart_title="Total Cards", table_title="Total Cards",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="duelsWonPercentage", column_labels=labels, numeric_cols=["duelsWonPercentage"],
        chart_title="Duels Won %", table_title="Duels Won %",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="aerialDuelsWonPercentage", column_labels=labels, numeric_cols=["aerialDuelsWonPercentage"],
        chart_title="Aerial Duels Won %", table_title="Aerial Duels Won %",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="groundDuelsWonPercentage", column_labels=labels, numeric_cols=["groundDuelsWonPercentage"],
        chart_title="Ground Duels Won %", table_title="Ground Duels Won %",
    )

    st.divider()

    st.subheader("Crosses & Long Balls Accuracy")

    render_team_metric_section(
        df, sort_col="accurateCrossesPercentage", column_labels=labels,
        numeric_cols=["accurateCrossesPercentage"],
        extra_table_cols=["accurateCrosses", "totalCrosses"],
        chart_title="Cross Accuracy %", table_title="Cross Accuracy %",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="accurateLongBallsPercentage", column_labels=labels,
        numeric_cols=["accurateLongBallsPercentage"],
        extra_table_cols=["accurateLongBalls", "totalLongBalls"],
        chart_title="Long Ball Accuracy %", table_title="Long Ball Accuracy %",
    )

    st.divider()

    st.subheader("Physical")

    render_team_metric_section(
        df, sort_col="kilometersCovered", column_labels=labels, numeric_cols=["kilometersCovered"],
        chart_title="Kilometers Covered", table_title="Kilometers Covered",
    )
    st.divider()
    render_team_metric_section(
        df, sort_col="numberOfSprints", column_labels=labels, numeric_cols=[],
        chart_title="Number of Sprints", table_title="Number of Sprints",
    )


# ----------------------------------------------------------------------------
# Match Stats tab
# ----------------------------------------------------------------------------

@st.cache_data
def load_matches(season: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / season / "season_matches.csv")


@st.cache_data
def load_match_team_stats(season: str, match_id: int) -> pd.DataFrame:
    path = DATA_DIR / season / "matches" / str(match_id) / "team_stats.csv"
    return pd.read_csv(path)


def _parse_shot_player_dict(value) -> dict:
    try:
        return ast.literal_eval(value) if isinstance(value, str) else (value or {})
    except (ValueError, SyntaxError):
        return {}


def _parse_shot_player_name(value) -> str:
    """Το 'player' στο shots.csv είναι ένα Python-dict-repr string (από JSON) - παίρνουμε
    το shortName (ή name) του παίκτη."""
    parsed = _parse_shot_player_dict(value)
    return parsed.get("shortName") or parsed.get("name", "") or str(value)


def _parse_shot_player_id(value):
    """Player id από το ίδιο dict - πιο αξιόπιστο κλειδί matching από το όνομα (μπορεί να
    διαφέρει π.χ. shortName vs full name ανάμεσα σε αρχεία)."""
    return _parse_shot_player_dict(value).get("id")


@st.cache_data
def load_match_shots(season: str, match_id: int) -> pd.DataFrame:
    path = DATA_DIR / season / "matches" / str(match_id) / "shots.csv"
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        # Μερικά ματς δεν έχουν κατέβει σωστά τα shots (κενό αρχείο) - δείχνουμε το match
        # χωρίς xG race chart / shot maps αντί να σκάσει το tab.
        return pd.DataFrame()

    df["playerName"] = df["player"].apply(_parse_shot_player_name)
    df["playerId"] = df["player"].apply(_parse_shot_player_id)

    coords = df["playerCoordinates"].apply(lambda v: ast.literal_eval(v) if isinstance(v, str) else v)
    df["shotX"] = coords.apply(lambda d: d["x"])
    df["shotY"] = coords.apply(lambda d: d["y"])

    # Τα own goals δεν έχουν xG/xGOT (δεν είναι "σουτ" με μοντέλο ποιότητας ευκαιρίας) -
    # τα μηδενίζουμε ώστε να μη σπάει το cumulative sum ή το μέγεθος των markers.
    df["xg"] = df["xg"].fillna(0.0)
    df["xgot"] = df["xgot"].fillna(0.0)
    return df


def render_team_stats_diverging_chart(
    team_stats_df: pd.DataFrame, home_team: str, away_team: str, group: str, height: int = 700
) -> None:
    """Bars γεμίζουν από το κέντρο προς τα έξω: home team αριστερά, away team δεξιά.
    Το μήκος κάθε bar είναι το ποσοστό συμμετοχής στο άθροισμα home+away για τη
    συγκεκριμένη γραμμή/στατιστικό (ώστε στατιστικά με πολύ διαφορετική κλίμακα -
    π.χ. Passes ~400 vs Red Cards ~1 - να είναι συγκρίσιμα οπτικά)· το κείμενο πάνω
    στο bar δείχνει την πραγματική τιμή. `group` επιλέγει την κατηγορία στατιστικών
    (π.χ. "Match overview", "Shots", "Passes", "Duels", "Defending", "Goalkeeping")."""
    overview = (
        team_stats_df[(team_stats_df["period"] == "ALL") & (team_stats_df["group"] == group)]
        .reset_index(drop=True)
    )
    if overview.empty:
        st.warning(f"Δεν βρέθηκαν '{group}' team stats για αυτόν τον αγώνα.")
        return

    total = overview["homeValue"] + overview["awayValue"]
    home_pct = np.where(total > 0, overview["homeValue"] / total * 100, 50.0)
    away_pct = np.where(total > 0, overview["awayValue"] / total * 100, 50.0)

    home_color = TEAM_COLORS.get(home_team, DEFAULT_TEAM_COLOR)
    away_color = TEAM_COLORS.get(away_team, DEFAULT_TEAM_COLOR)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=overview["name"],
        x=-home_pct,
        orientation="h",
        name=home_team,
        marker=dict(color=home_color, cornerradius=8),
        text=overview["home"],
        textposition="outside",
        hovertemplate=f"{home_team} - " + "%{y}: %{text}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=overview["name"],
        x=away_pct,
        orientation="h",
        name=away_team,
        marker=dict(color=away_color, cornerradius=8),
        text=overview["away"],
        textposition="outside",
        hovertemplate=f"{away_team} - " + "%{y}: %{text}<extra></extra>",
    ))
    fig.update_layout(
        barmode="overlay",
        xaxis=dict(visible=False, range=[-115, 115]),
        yaxis=dict(autorange="reversed"),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center"),
        margin=dict(l=10, r=10, t=60),
    )
    st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))


DETAILED_STAT_CATEGORIES = ["Shots", "Attack", "Passes", "Duels", "Defending", "Goalkeeping"]


@st.cache_data
def load_match_momentum(season: str, match_id: int) -> pd.DataFrame:
    path = DATA_DIR / season / "matches" / str(match_id) / "momentum.csv"
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


def render_momentum_chart(momentum_df: pd.DataFrame, home_team: str, away_team: str) -> None:
    st.markdown("**Match Momentum**")
    if momentum_df.empty:
        st.info("Δεν υπάρχουν διαθέσιμα δεδομένα momentum για αυτόν τον αγώνα.")
        return

    home_color = TEAM_COLORS.get(home_team, DEFAULT_TEAM_COLOR)
    away_color = TEAM_COLORS.get(away_team, DEFAULT_TEAM_COLOR)

    positive = momentum_df[momentum_df["value"] >= 0]
    negative = momentum_df[momentum_df["value"] < 0]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=positive["minute"], y=positive["value"], marker_color=home_color, name=home_team))
    fig.add_trace(go.Bar(x=negative["minute"], y=negative["value"], marker_color=away_color, name=away_team))
    fig.update_layout(
        xaxis_title="Minute",
        yaxis=dict(visible=False),
        bargap=0,
        height=280,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center"),
        margin=dict(t=40, b=40),
    )
    st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))


def render_xg_race_chart(shots_df: pd.DataFrame, home_team: str, away_team: str) -> None:
    """Cumulative xG ανά λεπτό, σαν step line, με markers στα γκολ (παίκτης + λεπτό)."""
    st.markdown("**Expected Goals (xG) per Minute**")

    df = shots_df.sort_values("time").copy()
    df["cumulativeXg"] = df.groupby("team")["xg"].cumsum()

    fig = go.Figure()

    for team in [home_team, away_team]:
        team_df = df[df["team"] == team]
        color = TEAM_COLORS.get(team, DEFAULT_TEAM_COLOR)

        x_vals = [0, *team_df["time"].tolist()]
        y_vals = [0, *team_df["cumulativeXg"].tolist()]
        total_xg = team_df["xg"].sum()

        fig.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode="lines",
            line=dict(shape="hv", color=color, width=2),
            name=f"{team} ({total_xg:.2f} xG)",
        ))

        goals = team_df[team_df["shotType"] == "goal"]
        if not goals.empty:
            fig.add_trace(go.Scatter(
                x=goals["time"], y=goals["cumulativeXg"],
                mode="markers+text",
                marker=dict(size=12, color=color, line=dict(width=2, color="white")),
                text=[f"{row.playerName} {int(row.time)}'" for row in goals.itertuples()],
                textposition="top center",
                textfont=dict(size=10),
                showlegend=False,
            ))

    fig.update_layout(
        xaxis_title="Minute",
        yaxis_title="Cumulative xG",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center"),
        margin=dict(t=60),
    )
    st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))


# Πραγματικές διαστάσεις γηπέδου σε μέτρα (FIFA standard) - μετατρέπουμε τις normalized
# (0-100) συντεταγμένες σε μέτρα ώστε το πλάτος/βάθος να έχουν τη σωστή αναλογία.
PITCH_WIDTH_M = 68.0
PITCH_LENGTH_M = 105.0
GOAL_CENTER_M = PITCH_WIDTH_M / 2  # 34

PENALTY_BOX = dict(x0=GOAL_CENTER_M - 20.16, x1=GOAL_CENTER_M + 20.16, y0=0, y1=16.5)
SIX_YARD_BOX = dict(x0=GOAL_CENTER_M - 9.16, x1=GOAL_CENTER_M + 9.16, y0=0, y1=5.5)
GOAL = dict(x0=GOAL_CENTER_M - 3.66, x1=GOAL_CENTER_M + 3.66, y0=-2, y1=0)
PENALTY_SPOT = dict(x0=GOAL_CENTER_M - 0.3, x1=GOAL_CENTER_M + 0.3, y0=10.7, y1=11.3)

# Μόνο τα γκολ έχουν γέμισμα (χρώμα ομάδας) - τα υπόλοιπα μένουν "κενά" (λευκό γέμισμα,
# ίδιο με το γήπεδο) με έγχρωμο περίγραμμα, ώστε να μην μπερδεύονται οπτικά με τα γκολ.
SHOT_OUTCOME_STYLES = {
    "goal": dict(outline_color="black", size_boost=1.0, filled=True),
    "save": dict(outline_color="#1E88E5", size_boost=0.7, filled=False),
    "block": dict(outline_color="#E53935", size_boost=0.7, filled=False),
    "miss": dict(outline_color="#FB8C00", size_boost=0.7, filled=False),
}


def render_team_shot_map(
    team_shots: pd.DataFrame, team_name: str, title: str | None = None, marker_color: str | None = None
) -> None:
    color = marker_color or TEAM_COLORS.get(team_name, DEFAULT_TEAM_COLOR)
    pitch_color = "white"
    line_color = "black"

    if team_shots.empty:
        st.info(f"Δεν υπάρχουν διαθέσιμα σουτ για {team_name}.")
        return

    shot_x_m = team_shots["shotX"] / 100 * PITCH_LENGTH_M
    shot_y_m = team_shots["shotY"] / 100 * PITCH_WIDTH_M

    y_max = float(max(45.0, shot_x_m.max() * 1.15)) if not team_shots.empty else 45.0

    fig = go.Figure()

    fig.add_shape(type="rect", x0=0, y0=0, x1=PITCH_WIDTH_M, y1=y_max, line=dict(color=line_color, width=2), fillcolor=pitch_color, layer="below")
    fig.add_shape(type="rect", line=dict(color=line_color, width=2), **PENALTY_BOX)
    fig.add_shape(type="rect", line=dict(color=line_color, width=2), **SIX_YARD_BOX)
    fig.add_shape(type="rect", line=dict(color=line_color, width=2), fillcolor=line_color, **GOAL)
    fig.add_shape(type="circle", line=dict(color=line_color), fillcolor=line_color, **PENALTY_SPOT)

    for outcome, style in SHOT_OUTCOME_STYLES.items():
        mask = team_shots["shotType"] == outcome
        if not mask.any():
            continue
        subset = team_shots[mask]
        fig.add_trace(go.Scatter(
            x=shot_y_m[mask], y=shot_x_m[mask],
            mode="markers",
            marker=dict(
                size=subset["xg"].clip(lower=0.02) * 50 * style["size_boost"] + 8,
                color=color if style["filled"] else pitch_color,
                symbol="circle",
                line=dict(width=2, color=style["outline_color"]),
            ),
            name=outcome.capitalize(),
            text=[f"{row.playerName} - {int(row.time)}' - xG {row.xg:.2f}" for row in subset.itertuples()],
            hovertemplate="%{text}<extra></extra>",
        ))

    fig.update_xaxes(visible=False, range=[0, PITCH_WIDTH_M])
    fig.update_yaxes(visible=False, range=[y_max, -2], scaleanchor="x", scaleratio=1)
    fig.update_layout(
        title=title or f"{team_name} Shots ({len(team_shots)})",
        height=480,
        plot_bgcolor=pitch_color,
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="top", y=-0.02, font=dict(size=10)),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))


def render_team_shot_maps(shots_df: pd.DataFrame, home_team: str, away_team: str) -> None:
    st.markdown("**Shot Maps**")

    col_home, col_away = st.columns(2)
    with col_home:
        render_team_shot_map(shots_df[shots_df["team"] == home_team], home_team)
    with col_away:
        render_team_shot_map(shots_df[shots_df["team"] == away_team], away_team)


@st.cache_data
def load_match_average_positions(season: str, match_id: int) -> pd.DataFrame:
    path = DATA_DIR / season / "matches" / str(match_id) / "average_positions.csv"
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


@st.cache_data
def load_match_player_stats(season: str, match_id: int) -> pd.DataFrame:
    path = DATA_DIR / season / "matches" / str(match_id) / "player_stats.csv"
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


def get_starting_xi_with_positions(season: str, match_id: int, team_name: str) -> pd.DataFrame:
    """Starting XI (substitute == False) merged με τις μέσες θέσεις τους (average_positions.csv),
    βάσει player id."""
    player_stats = load_match_player_stats(season, match_id)
    avg_positions = load_match_average_positions(season, match_id)
    if player_stats.empty or avg_positions.empty:
        return pd.DataFrame()

    starters = player_stats[(player_stats["substitute"] == False) & (player_stats["teamName"] == team_name)]
    return starters.merge(avg_positions[["id", "averageX", "averageY"]], on="id", how="inner")


def add_full_pitch_shapes(fig: go.Figure, line_color: str = "black", pitch_color: str = "white") -> None:
    """Σχεδιάζει ένα πλήρες γήπεδο (105x68m): περίγραμμα, μεσαία γραμμή, κεντρικός κύκλος,
    και οι δύο περιοχές/εστίες. Επαναχρησιμοποιείται από average-position pitch & heatmap."""
    fig.add_shape(type="rect", x0=0, y0=0, x1=PITCH_LENGTH_M, y1=PITCH_WIDTH_M, line=dict(color=line_color, width=2), fillcolor=pitch_color, layer="below")
    fig.add_shape(type="line", x0=PITCH_LENGTH_M / 2, y0=0, x1=PITCH_LENGTH_M / 2, y1=PITCH_WIDTH_M, line=dict(color=line_color, width=2))
    fig.add_shape(
        type="circle",
        x0=PITCH_LENGTH_M / 2 - 9.15, x1=PITCH_LENGTH_M / 2 + 9.15,
        y0=GOAL_CENTER_M - 9.15, y1=GOAL_CENTER_M + 9.15,
        line=dict(color=line_color, width=2),
    )
    for x0, x1, goal_x0, goal_x1 in [(0, 16.5, -2, 0), (PITCH_LENGTH_M - 16.5, PITCH_LENGTH_M, PITCH_LENGTH_M, PITCH_LENGTH_M + 2)]:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=GOAL_CENTER_M - 20.16, y1=GOAL_CENTER_M + 20.16, line=dict(color=line_color, width=2))
        six_x0, six_x1 = (0, 5.5) if x0 == 0 else (PITCH_LENGTH_M - 5.5, PITCH_LENGTH_M)
        fig.add_shape(type="rect", x0=six_x0, x1=six_x1, y0=GOAL_CENTER_M - 9.16, y1=GOAL_CENTER_M + 9.16, line=dict(color=line_color, width=2))
        fig.add_shape(type="rect", x0=goal_x0, x1=goal_x1, y0=GOAL_CENTER_M - 3.66, y1=GOAL_CENTER_M + 3.66, line=dict(color=line_color, width=2), fillcolor=line_color)


def render_team_average_position_pitch(positions_df: pd.DataFrame, team_name: str) -> None:
    color = TEAM_COLORS.get(team_name, DEFAULT_TEAM_COLOR)
    pitch_color = "white"

    if positions_df.empty:
        st.info(f"Δεν βρέθηκαν δεδομένα starting XI για {team_name}.")
        return

    x_m = positions_df["averageX"] / 100 * PITCH_LENGTH_M
    y_m = positions_df["averageY"] / 100 * PITCH_WIDTH_M

    fig = go.Figure()
    add_full_pitch_shapes(fig, pitch_color=pitch_color)

    fig.add_trace(go.Scatter(
        x=x_m, y=y_m,
        mode="markers+text",
        marker=dict(size=36, color=color, line=dict(width=2, color="black")),
        text=positions_df["jerseyNumber"].astype(int).astype(str),
        textfont=dict(color="white", size=13),
        textposition="middle center",
        hovertext=[f"{row.name} (#{int(row.jerseyNumber)}) - {row.position}" for row in positions_df.itertuples()],
        hoverinfo="text",
    ))

    fig.update_xaxes(visible=False, range=[-4, PITCH_LENGTH_M + 4])
    fig.update_yaxes(visible=False, range=[-3, PITCH_WIDTH_M + 3], scaleanchor="x", scaleratio=1)
    fig.update_layout(
        title=f"{team_name} - Average Positions (Starting XI)",
        height=420,
        plot_bgcolor=pitch_color,
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))


def render_average_position_pitches(season: str, match_id: int, home_team: str, away_team: str) -> None:
    st.markdown("**Average Position - Starting XI**")

    col_home, col_away = st.columns(2)
    with col_home:
        render_team_average_position_pitch(get_starting_xi_with_positions(season, match_id, home_team), home_team)
    with col_away:
        render_team_average_position_pitch(get_starting_xi_with_positions(season, match_id, away_team), away_team)


@st.cache_data
def load_match_heatmaps(season: str, match_id: int) -> dict:
    path = DATA_DIR / season / "matches" / str(match_id) / "heatmaps.json"
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def render_heatmap_pitch(points_df: pd.DataFrame, title: str, colorscale: str = "Blues") -> None:
    """Full-pitch heatmap (Histogram2dContour) πάνω σε λίστα σημείων (x,y στο 0-100).
    Reusable από match-level και season-level (πολλαπλοί αγώνες μαζί) heatmaps."""
    if points_df.empty:
        st.info("Δεν υπάρχουν διαθέσιμα σημεία heatmap.")
        return

    x_m = points_df["x"] / 100 * PITCH_LENGTH_M
    y_m = points_df["y"] / 100 * PITCH_WIDTH_M

    fig = go.Figure()
    add_full_pitch_shapes(fig, line_color="black", pitch_color="white")
    fig.add_trace(go.Histogram2dContour(
        x=x_m, y=y_m,
        colorscale=colorscale,
        showscale=False,
        contours=dict(coloring="fill"),
        opacity=0.75,
        line=dict(width=0),
        ncontours=15,
    ))
    fig.add_trace(go.Scatter(
        x=x_m, y=y_m, mode="markers",
        marker=dict(size=4, color="black", opacity=0.4),
        showlegend=False, hoverinfo="skip",
    ))

    fig.update_xaxes(visible=False, range=[-4, PITCH_LENGTH_M + 4])
    fig.update_yaxes(visible=False, range=[-3, PITCH_WIDTH_M + 3], scaleanchor="x", scaleratio=1)
    fig.update_layout(
        title=title,
        height=420,
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, use_container_width=True, key=_next_key("chart"))


def render_player_heatmap(season: str, match_id: int, home_team: str, away_team: str) -> None:
    st.markdown("**Player Heatmap**")

    heatmaps = load_match_heatmaps(season, match_id)
    if not heatmaps:
        st.info("Δεν υπάρχουν διαθέσιμα δεδομένα heatmap για αυτόν τον αγώνα.")
        return

    player_stats = load_match_player_stats(season, match_id)
    team_by_player = dict(zip(player_stats["name"], player_stats["teamName"])) if not player_stats.empty else {}
    minutes_by_player = dict(zip(player_stats["name"], player_stats["minutesPlayed"])) if not player_stats.empty else {}

    # Μόνο παίκτες που πραγματικά αγωνίστηκαν (minutesPlayed > 0) - αποκλείει
    # unused subs που έχουν άδειο heatmap array.
    played_names = set(player_stats.loc[player_stats["minutesPlayed"] > 0, "name"]) if not player_stats.empty else set(heatmaps.keys())
    players = sorted(name for name in heatmaps.keys() if name in played_names)

    if not players:
        st.info("Δεν βρέθηκαν παίκτες που αγωνίστηκαν με διαθέσιμο heatmap.")
        return

    selected_player = st.selectbox(
        "Select Player",
        players,
        format_func=lambda p: f"{p} ({team_by_player.get(p, '?')}) - {int(minutes_by_player.get(p, 0))}'",
    )

    points = heatmaps[selected_player].get("heatmap", [])
    points_df = pd.DataFrame(points, columns=["x", "y"]) if points else pd.DataFrame(columns=["x", "y"])

    team_name = team_by_player.get(selected_player)
    colorscale = "Reds" if team_name == away_team else "Blues" if team_name == home_team else "Greys"
    minutes_played = int(minutes_by_player.get(selected_player, 0))

    render_heatmap_pitch(points_df, title=f"{selected_player} Heatmap ({minutes_played}' played)", colorscale=colorscale)


# Κάθε table: τίτλος, στήλη ταξινόμησης (desc), στήλες προς εμφάνιση, labels.
PLAYER_PERFORMANCE_TABLES = [
    {
        "title": "Top Rating",
        "sort_col": "rating",
        "cols": ["rating"],
        "labels": {"rating": "Rating"},
    },
    {
        "title": "Goals & Shots",
        "sort_col": "goals",
        "cols": ["goals", "totalShots", "expectedGoals"],
        "labels": {"goals": "Goals", "totalShots": "Shots", "expectedGoals": "xG"},
    },
    {
        "title": "Assists & Key Passes",
        "sort_col": "goalAssist",
        "cols": ["goalAssist", "keyPass", "expectedAssists"],
        "labels": {"goalAssist": "Assists", "keyPass": "Key Passes", "expectedAssists": "xA"},
    },
    {
        "title": "Passing",
        "sort_col": "accuratePass",
        "cols": ["accuratePass", "totalPass", "accurateLongBalls"],
        "labels": {"accuratePass": "Accurate Passes", "totalPass": "Total Passes", "accurateLongBalls": "Accurate Long Balls"},
    },
    {
        "title": "Duels & Defending",
        "sort_col": "defensiveActionsMatch",
        "cols": ["defensiveActionsMatch", "totalTackle", "interceptionWon", "duelWon"],
        "labels": {"defensiveActionsMatch": "Defensive Actions", "totalTackle": "Tackles", "interceptionWon": "Interceptions", "duelWon": "Duels Won"},
    },
    {
        "title": "Dribbles",
        "sort_col": "wonContest",
        "cols": ["wonContest", "totalContest"],
        "labels": {"wonContest": "Successful Dribbles", "totalContest": "Dribble Attempts"},
    },
    {
        "title": "Discipline",
        "sort_col": "fouls",
        "cols": ["fouls", "wasFouled"],
        "labels": {"fouls": "Fouls", "wasFouled": "Was Fouled"},
    },
]

PLAYER_PERFORMANCE_NUMERIC_COLS = [
    "rating", "goals", "totalShots", "expectedGoals", "goalAssist", "keyPass", "expectedAssists",
    "accuratePass", "totalPass", "accurateLongBalls", "totalTackle", "interceptionWon", "duelWon",
    "fouls", "wasFouled", "wonContest", "totalContest",
]


def render_match_player_performance_tables(season: str, match_id: int) -> None:
    st.markdown("**Player Performance**")

    player_stats = load_match_player_stats(season, match_id)
    if player_stats.empty:
        st.info("Δεν υπάρχουν διαθέσιμα player stats για αυτόν τον αγώνα.")
        return

    df = player_stats.copy()
    for col in PLAYER_PERFORMANCE_NUMERIC_COLS:
        # Το Sofascore μερικές φορές παραλείπει εντελώς μια στήλη όταν είναι μηδενική
        # για όλους (π.χ. "goals" σε ματς 0-0) - τη δημιουργούμε με 0 αντί να σκάσει.
        df[col] = df[col].fillna(0) if col in df.columns else 0
    df["defensiveActionsMatch"] = df["totalTackle"] + df["interceptionWon"]

    for i in range(0, len(PLAYER_PERFORMANCE_TABLES), 2):
        pair = PLAYER_PERFORMANCE_TABLES[i:i + 2]
        columns = st.columns(len(pair))
        for col_widget, table_spec in zip(columns, pair):
            with col_widget:
                top5 = df.nlargest(5, table_spec["sort_col"])[["name", "teamName", *table_spec["cols"]]]
                display = top5.rename(columns={"name": "Name", "teamName": "Team", **table_spec["labels"]})
                st.markdown(f"**{table_spec['title']}**")
                st.dataframe(display, hide_index=True, use_container_width=True, height=210, key=_next_key("table"))


def render_match_tab(season: str) -> None:
    matches_df = load_matches(season)
    eligible = matches_df[matches_df["status"] != "Postponed"].sort_values(
        ["round", "start_timestamp"]
    ).copy()

    if eligible.empty:
        st.info("Δεν υπάρχουν διαθέσιμοι αγώνες (εκτός αναβληθέντων) για αυτή τη σεζόν.")
        return

    def match_label(row: pd.Series) -> str:
        if pd.notna(row["home_score"]) and pd.notna(row["away_score"]):
            score = f"{int(row['home_score'])}-{int(row['away_score'])}"
        else:
            score = "vs"
        return f"Round {int(row['round'])}: {row['home_team']} {score} {row['away_team']}"

    eligible["label"] = eligible.apply(match_label, axis=1)
    label_to_id = dict(zip(eligible["label"], eligible["match_id"]))

    selected_label = st.selectbox("Select Match", list(label_to_id.keys()))
    match_id = int(label_to_id[selected_label])

    match_row = eligible[eligible["match_id"] == match_id].iloc[0]
    home_team, away_team = match_row["home_team"], match_row["away_team"]

    team_stats_df = load_match_team_stats(season, match_id)

    st.subheader(f"{home_team} vs {away_team}")
    render_team_stats_diverging_chart(team_stats_df, home_team, away_team, "Match overview")

    st.divider()

    momentum_df = load_match_momentum(season, match_id)
    render_momentum_chart(momentum_df, home_team, away_team)

    st.divider()

    with st.expander("Detailed Stats by Category"):
        for category in DETAILED_STAT_CATEGORIES:
            st.markdown(f"**{category}**")
            render_team_stats_diverging_chart(team_stats_df, home_team, away_team, category, height=380)
            st.divider()

    shots_df = load_match_shots(season, match_id)
    if not shots_df.empty:
        shots_df["team"] = np.where(shots_df["isHome"], home_team, away_team)

        render_xg_race_chart(shots_df, home_team, away_team)

        st.divider()

        render_team_shot_maps(shots_df, home_team, away_team)

        st.divider()
    else:
        st.info("Δεν υπάρχουν διαθέσιμα δεδομένα σουτ για αυτόν τον αγώνα.")

    render_average_position_pitches(season, match_id, home_team, away_team)

    st.divider()

    render_player_heatmap(season, match_id, home_team, away_team)

    st.divider()

    render_match_player_performance_tables(season, match_id)


# ----------------------------------------------------------------------------
# Player Analysis tab (season-wide, ένας παίκτης, συγκεντρωτικά από όλους τους αγώνες)
# ----------------------------------------------------------------------------

@st.cache_data
def get_eligible_match_ids(season: str) -> list[int]:
    matches_df = load_matches(season)
    eligible = matches_df[matches_df["status"] != "Postponed"]
    return eligible["match_id"].astype(int).tolist()


@st.cache_data
def load_player_combined_heatmap(season: str, player_id: int) -> pd.DataFrame:
    """Συγκεντρώνει όλα τα heatmap points ενός παίκτη (βάσει id) από όλους τους αγώνες
    της σεζόν όπου έπαιξε."""
    all_points: list = []
    for match_id in get_eligible_match_ids(season):
        heatmaps = load_match_heatmaps(season, match_id)
        for entry in heatmaps.values():
            if entry.get("id") == player_id:
                all_points.extend(entry.get("heatmap", []))
                break
    return pd.DataFrame(all_points, columns=["x", "y"]) if all_points else pd.DataFrame(columns=["x", "y"])


@st.cache_data
def load_player_combined_shots(season: str, player_id: int) -> pd.DataFrame:
    """Συγκεντρώνει όλα τα σουτ ενός παίκτη (βάσει id) από όλους τους αγώνες της σεζόν."""
    frames = []
    for match_id in get_eligible_match_ids(season):
        shots = load_match_shots(season, match_id)
        if shots.empty or "playerId" not in shots.columns:
            continue
        subset = shots[shots["playerId"] == player_id]
        if not subset.empty:
            frames.append(subset)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


PLAYER_SUMMARY_STATS = [
    ("appearances", "Appearances"),
    ("minutesPlayed", "Minutes Played"),
    ("goals", "Goals"),
    ("assists", "Assists"),
    ("expectedGoals", "Expected Goals"),
    ("expectedAssists", "Expected Assists"),
    ("totalShots", "Total Shots"),
    ("keyPasses", "Key Passes"),
    ("passAccuracyPct", "Pass Accuracy %"),
    ("successfulDribbles", "Successful Dribbles"),
    ("totalContest", "Dribble Attempts"),
    ("successfulDribblesPercentage", "Dribble Success %"),
    ("tackles", "Tackles"),
    ("interceptions", "Interceptions"),
    ("rating", "Rating"),
]


def render_player_summary_table(stats_df: pd.DataFrame, player_name: str, title: str) -> None:
    st.markdown(f"**{title}**")
    row = stats_df[stats_df["player"] == player_name]
    if row.empty:
        st.info(f"Δεν βρέθηκαν στατιστικά σεζόν για {player_name}.")
        return
    row = row.iloc[0]

    values = []
    for col, label in PLAYER_SUMMARY_STATS:
        if col in row.index and pd.notna(row[col]):
            values.append(round(float(row[col]), 2))
        else:
            values.append("-")

    summary_df = pd.DataFrame({"Stat": [label for _, label in PLAYER_SUMMARY_STATS], "Value": values})
    st.dataframe(
        summary_df, hide_index=True, use_container_width=True,
        height=(len(PLAYER_SUMMARY_STATS) + 1) * 35 + 3,
        key=_next_key("table"),
    )


def render_player_analysis_tab(season: str) -> None:
    df_total = load_stats(season, "total")

    players = sorted(df_total["player"].unique())
    team_by_player = dict(zip(df_total["player"], df_total["team"]))

    selected_player = st.selectbox(
        "Select Player",
        players,
        format_func=lambda p: f"{p} ({team_by_player.get(p, '?')})",
    )

    player_row = df_total[df_total["player"] == selected_player].iloc[0]
    player_id = int(player_row["player id"])
    player_team = player_row["team"]

    st.subheader(f"{selected_player} ({player_team})")

    col_heat, col_shots = st.columns(2)

    with col_heat:
        points_df = load_player_combined_heatmap(season, player_id)
        colorscale = "Blues" if player_team in TEAM_COLORS else "Greys"
        render_heatmap_pitch(points_df, title=f"{selected_player} - Season Heatmap", colorscale=colorscale)

    with col_shots:
        shots_df = load_player_combined_shots(season, player_id)
        render_team_shot_map(
            shots_df, player_team,
            title=f"{selected_player} - Season Shots ({len(shots_df)})",
        )

    st.divider()

    col_total, col_per90 = st.columns(2)
    with col_total:
        render_player_summary_table(load_stats(season, "total"), selected_player, "Total Stats")
    with col_per90:
        render_player_summary_table(load_stats(season, "per90"), selected_player, "Per 90 Stats")


# ----------------------------------------------------------------------------
# Matchday Stats tab (σαν το Player Total Stats, αλλά φιλτραρισμένο σε μία αγωνιστική)
# ----------------------------------------------------------------------------

ROUND_MIN_MINUTES = 45  # μισός αγώνας - αποφεύγει θόρυβο από ελάχιστη συμμετοχή σε rate-based tables

# Το per-match player_stats.csv έχει διαφορετικά ονόματα στηλών από το season-level -
# τα ευθυγραμμίζουμε με τη σύμβαση που ήδη χρησιμοποιεί το render_top10_section κλπ.
MATCH_TO_ROUND_COLUMN_MAP = {
    "name": "player",
    "teamName": "team",
    "id": "player id",
    "goalAssist": "assists",
    "keyPass": "keyPasses",
    "totalPass": "totalPasses",
    "accuratePass": "accuratePasses",
    "totalTackle": "tackles",
    "interceptionWon": "interceptions",
    "wonContest": "successfulDribbles",
}

ROUND_NUMERIC_DEFAULTS = [
    "goals", "assists", "totalShots", "expectedGoals", "expectedAssists", "keyPasses",
    "accuratePasses", "totalPasses", "tackles", "interceptions", "successfulDribbles",
    "totalContest", "fouls", "wasFouled", "rating", "saves", "minutesPlayed",
]


@st.cache_data
def get_available_rounds(season: str) -> list[int]:
    matches_df = load_matches(season)
    eligible = matches_df[matches_df["status"] != "Postponed"]
    return sorted(int(r) for r in eligible["round"].dropna().unique())


@st.cache_data
def load_round_stats(season: str, round_number: int) -> pd.DataFrame:
    """Συγκεντρώνει τα player_stats.csv όλων των αγώνων μιας αγωνιστικής σε ένα dataframe
    με το ίδιο "σχήμα" στηλών (player/team/expectedGoals/...) που χρησιμοποιεί ήδη το
    Player Total Stats tab, ώστε να ξαναχρησιμοποιούμε τα ίδια rendering functions."""
    matches_df = load_matches(season)
    round_matches = matches_df[
        (matches_df["round"] == round_number) & (matches_df["status"] != "Postponed")
    ]

    frames = [
        load_match_player_stats(season, int(match_id))
        for match_id in round_matches["match_id"].astype(int)
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True).rename(columns=MATCH_TO_ROUND_COLUMN_MAP)

    for col in ROUND_NUMERIC_DEFAULTS:
        df[col] = df[col].fillna(0) if col in df.columns else 0

    df["xgPerShot"] = df["expectedGoals"] / df["totalShots"].replace(0, np.nan)
    df["passAccuracyPct"] = df["accuratePasses"] / df["totalPasses"].replace(0, np.nan) * 100
    df["successfulDribblesPercentage"] = df["successfulDribbles"] / df["totalContest"].replace(0, np.nan) * 100
    df["defensiveActions"] = df["tackles"] + df["interceptions"]
    df["goalsForScatter"] = df["goals"]

    return df


def render_round_tab(season: str, team_filter: str) -> None:
    rounds = get_available_rounds(season)
    if not rounds:
        st.info("Δεν βρέθηκαν διαθέσιμες αγωνιστικές για αυτή τη σεζόν.")
        return

    selected_round = st.selectbox("Matchday", rounds, index=len(rounds) - 1, format_func=lambda r: f"Round {r}")

    df = load_round_stats(season, selected_round)
    if df.empty:
        st.info(f"Δεν βρέθηκαν δεδομένα παικτών για το Round {selected_round}.")
        return

    if team_filter != ALL_TEAMS_OPTION:
        df = df[df["team"] == team_filter]

    round_labels = {
        "expectedGoals": "Expected Goals",
        "totalShots": "Total Shots",
        "xgPerShot": "xG / Total Shots",
        "goals": "Goals",
        "minutesPlayed": "Minutes Played",
        "expectedAssists": "Expected Assists",
        "assists": "Assists",
        "keyPasses": "Key Passes",
        "passAccuracyPct": "Pass Accuracy %",
        "accuratePasses": "Accurate Passes",
        "totalPasses": "Total Passes",
        "rating": "Rating",
        "successfulDribbles": "Successful Dribbles",
        "totalContest": "Dribble Attempts",
        "successfulDribblesPercentage": "Dribble Success %",
        "defensiveActions": "Defensive Actions",
        "tackles": "Tackles",
        "interceptions": "Interceptions",
        "saves": "Saves",
    }

    def cols_for(base_cols: list[str]) -> list[str]:
        return [*base_cols, "minutesPlayed"]

    render_goals_assists_leaderboard(df, round_labels)

    st.divider()

    render_top10_section(
        df,
        sort_col="expectedGoals",
        table_cols=cols_for(["expectedGoals", "totalShots", "xgPerShot", "goals"]),
        column_labels=round_labels,
        numeric_cols=["expectedGoals", "xgPerShot"],
        chart_title=f"Top 10 Expected Goals - Round {selected_round}",
        table_title=f"Top 10 Expected Goals - Round {selected_round}",
    )

    st.divider()

    render_xg_overperformance_scatter(df, "total", ROUND_MIN_MINUTES)

    st.divider()

    render_top10_section(
        df,
        sort_col="expectedAssists",
        table_cols=cols_for(["expectedAssists", "assists", "keyPasses"]),
        column_labels=round_labels,
        numeric_cols=["expectedAssists"],
        chart_title=f"Top 10 Expected Assists - Round {selected_round}",
        table_title=f"Top 10 Expected Assists - Round {selected_round}",
    )

    st.divider()

    eligible_df = df[df["minutesPlayed"] > ROUND_MIN_MINUTES]

    render_top10_section(
        eligible_df,
        sort_col="passAccuracyPct",
        table_cols=cols_for(["passAccuracyPct", "accuratePasses", "totalPasses"]),
        column_labels=round_labels,
        numeric_cols=["passAccuracyPct"],
        chart_title=f"Top 10 Pass Accuracy % - Round {selected_round} (Players with {ROUND_MIN_MINUTES}+ Minutes)",
        table_title=f"Top 10 Pass Accuracy % - Round {selected_round} (Players with {ROUND_MIN_MINUTES}+ Minutes)",
    )

    st.divider()

    render_top10_section(
        eligible_df,
        sort_col="rating",
        table_cols=cols_for(["rating"]),
        column_labels=round_labels,
        numeric_cols=["rating"],
        chart_title=f"Top 10 Rating - Round {selected_round} (Players with {ROUND_MIN_MINUTES}+ Minutes)",
        table_title=f"Top 10 Rating - Round {selected_round} (Players with {ROUND_MIN_MINUTES}+ Minutes)",
    )

    st.divider()

    render_top10_section(
        df,
        sort_col="successfulDribbles",
        table_cols=cols_for(["successfulDribbles", "totalContest", "successfulDribblesPercentage"]),
        column_labels=round_labels,
        numeric_cols=["successfulDribblesPercentage"],
        chart_title=f"Top 10 Successful Dribbles - Round {selected_round}",
        table_title=f"Top 10 Successful Dribbles - Round {selected_round}",
    )

    st.divider()

    render_top10_section(
        df,
        sort_col="defensiveActions",
        table_cols=cols_for(["defensiveActions", "tackles", "interceptions"]),
        column_labels=round_labels,
        numeric_cols=[],
        chart_title=f"Top 10 Defensive Actions - Round {selected_round}",
        table_title=f"Top 10 Defensive Actions - Round {selected_round}",
    )

    st.divider()

    goalkeepers_df = df[df["saves"] > 0]
    render_top10_section(
        goalkeepers_df,
        sort_col="saves",
        table_cols=cols_for(["saves"]),
        column_labels=round_labels,
        numeric_cols=[],
        chart_title=f"Top 10 Goalkeeper Saves - Round {selected_round}",
        table_title=f"Top 10 Goalkeeper Saves - Round {selected_round}",
    )


def render_tab(season: str, kind: str, team_filter: str, min_minutes: int) -> None:
    df = load_stats(season, kind)
    if team_filter != ALL_TEAMS_OPTION:
        df = df[df["team"] == team_filter]

    common_labels = {
        "expectedGoals": "Expected Goals",
        "npxG": "Expected Goals",
        "minutesPlayed": "Minutes Played",
        "totalShots": "Total Shots",
        "xgPerShot": "xG / Total Shots",
        "npxgPerShot": "xG / Total Shots",
        "goals": "Goals",
        "goalsExcludingPenalties": "Goals (Excl. Penalties)",
        "expectedAssists": "Expected Assists",
        "assists": "Assists",
        "keyPasses": "Key Passes",
        "passAccuracyPct": "Pass Accuracy %",
        "accuratePasses": "Accurate Passes",
        "totalPasses": "Total Passes",
        "accurateFinalThirdPasses": "Accurate Final Third Passes",
        "rating": "Rating",
        "successfulDribbles": "Successful Dribbles",
        "totalContest": "Dribble Attempts",
        "successfulDribblesPercentage": "Dribble Success %",
        "defensiveActions": "Defensive Actions",
        "tackles": "Tackles",
        "interceptions": "Interceptions",
        "totalCards": "Total Cards",
        "yellowCards": "Yellow Cards",
        "redCards": "Red Cards",
        "saves": "Saves",
        "goalsConceded": "Goals Conceded",
        "cleanSheet": "Clean Sheets",
    }

    def cols_for(base_cols: list[str]) -> list[str]:
        # Σε όλα τα tables του "total" tab, το Minutes Played μπαίνει τελευταίο.
        return [*base_cols, "minutesPlayed"] if kind == "total" else base_cols

    # Στο per90 tab τα πρόσθετα (μη-"βασικά") counting stats μένουν decimal rates από
    # το δικό τους csv (σωστό εκεί), άρα χρειάζονται δεκαδική μορφοποίηση στον πίνακα -
    # στο total tab είναι ήδη ακέραια.
    is_per90 = kind != "total"

    if kind == "total":
        render_goals_assists_leaderboard(df, common_labels)
        st.divider()

    render_top10_section(
        df,
        sort_col="expectedGoals",
        table_cols=cols_for(["expectedGoals", "totalShots", "xgPerShot", "goals"]),
        column_labels=common_labels,
        numeric_cols=["expectedGoals", "xgPerShot"],
        chart_title="Top 10 Expected Goals",
        table_title="Top 10 Expected Goals",
    )

    st.divider()

    render_top10_section(
        df,
        sort_col="npxG",
        table_cols=cols_for(["npxG", "totalShots", "npxgPerShot", "goals", "goalsExcludingPenalties"]),
        column_labels=common_labels,
        numeric_cols=["npxG", "npxgPerShot"],
        chart_title="Top 10 Expected Goals (Excluding Penalties)",
        table_title="Top 10 Expected Goals Excluding Penalties (npxG)",
    )

    st.divider()

    render_xg_overperformance_scatter(df, kind, min_minutes)

    st.divider()

    render_top10_section(
        df,
        sort_col="expectedAssists",
        table_cols=cols_for(["expectedAssists", "assists", "keyPasses"]),
        column_labels=common_labels,
        numeric_cols=["expectedAssists"],
        chart_title="Top 10 Expected Assists",
        table_title="Top 10 Expected Assists",
    )

    st.divider()

    # Φίλτρο: μόνο παίκτες πάνω από το δυναμικό όριο λεπτών (μισά λεπτά από τα διαθέσιμα
    # παιχνίδια της σεζόν μέχρι τώρα - βλ. get_min_minutes_filter), ίδια βάση και στα δύο
    # tabs, ώστε να μην κυριαρχούν παίκτες με ελάχιστο δείγμα και τυχαίο 100% accuracy.
    eligible_df = df[df["minutesPlayed"] > min_minutes]

    render_top10_section(
        eligible_df,
        sort_col="passAccuracyPct",
        table_cols=cols_for(["passAccuracyPct", "accuratePasses", "totalPasses"]),
        column_labels=common_labels,
        numeric_cols=["passAccuracyPct"],
        chart_title=f"Top 10 Pass Accuracy % (Players with {min_minutes}+ Minutes Played)",
        table_title=f"Top 10 Pass Accuracy % (Players with {min_minutes}+ Minutes Played)",
    )

    st.divider()

    render_top10_section(
        eligible_df,
        sort_col="accurateFinalThirdPasses",
        table_cols=cols_for(["accurateFinalThirdPasses"]),
        column_labels=common_labels,
        numeric_cols=["accurateFinalThirdPasses"] if is_per90 else [],
        chart_title=f"Top 10 Accurate Passes in the Final Third (Players with {min_minutes}+ Minutes Played)",
        table_title=f"Top 10 Accurate Passes in the Final Third (Players with {min_minutes}+ Minutes Played)",
    )

    st.divider()

    render_top10_section(
        eligible_df,
        sort_col="rating",
        table_cols=cols_for(["rating"]),
        column_labels=common_labels,
        numeric_cols=["rating"],
        chart_title=f"Top 10 Rating (Players with {min_minutes}+ Minutes Played)",
        table_title=f"Top 10 Rating (Players with {min_minutes}+ Minutes Played)",
    )

    st.divider()

    render_top10_section(
        df,
        sort_col="successfulDribbles",
        table_cols=cols_for(["successfulDribbles", "totalContest", "successfulDribblesPercentage"]),
        column_labels=common_labels,
        numeric_cols=["successfulDribblesPercentage", *(["successfulDribbles", "totalContest"] if is_per90 else [])],
        chart_title="Top 10 Successful Dribbles",
        table_title="Top 10 Successful Dribbles",
    )

    st.divider()

    render_top10_section(
        df,
        sort_col="defensiveActions",
        table_cols=cols_for(["defensiveActions", "tackles", "interceptions"]),
        column_labels=common_labels,
        numeric_cols=["defensiveActions", "tackles", "interceptions"] if is_per90 else [],
        chart_title="Top 10 Defensive Actions (Tackles + Interceptions)",
        table_title="Top 10 Defensive Actions (Tackles + Interceptions)",
    )

    if kind == "total":
        st.divider()

        render_top10_section(
            df,
            sort_col="totalCards",
            table_cols=cols_for(["totalCards", "yellowCards", "redCards"]),
            column_labels=common_labels,
            numeric_cols=[],
            chart_title="Top 10 Cards (Discipline)",
            table_title="Top 10 Cards (Discipline)",
        )

    st.divider()

    goalkeepers_df = df[df["saves"] > 0]
    render_top10_section(
        goalkeepers_df,
        sort_col="saves",
        table_cols=cols_for(["saves", "goalsConceded", "cleanSheet"]),
        column_labels=common_labels,
        numeric_cols=["saves", "goalsConceded", "cleanSheet"] if is_per90 else [],
        chart_title="Top 10 Goalkeeper Saves",
        table_title="Top 10 Goalkeeper Saves",
    )


def main() -> None:
    st.title("Greek Super League - Data Analysis")

    seasons = get_seasons()
    if not seasons:
        st.error(f"No season data found in {DATA_DIR}")
        return

    season = st.sidebar.selectbox("Season", seasons)

    teams = sorted(load_stats(season, "total")["team"].unique())
    team_filter = st.sidebar.selectbox("Team", [ALL_TEAMS_OPTION, *teams])

    min_minutes = get_min_minutes_filter(season)
    st.sidebar.caption(f"Min. minutes filter (rate-based tables): {min_minutes}")

    tab_team, tab_total, tab_per90, tab_round, tab_match, tab_player_analysis = st.tabs(
        [
            "Overall Stats per Team", "Player Total Stats", "Player Stats per 90mins",
            "Matchday Stats", "Match Stats", "Player Analysis",
        ]
    )

    with tab_team:
        render_team_tab(season)

    with tab_total:
        render_tab(season, "total", team_filter, min_minutes)

    with tab_per90:
        render_tab(season, "per90", team_filter, min_minutes)

    with tab_round:
        render_round_tab(season, team_filter)

    with tab_match:
        render_match_tab(season)

    with tab_player_analysis:
        render_player_analysis_tab(season)


if __name__ == "__main__":
    main()
