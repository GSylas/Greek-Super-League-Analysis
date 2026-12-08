"""
Κατέβασμα όλων των διαθέσιμων δεδομένων της Stoiximan Super League (Ελλάδα)
από το Sofascore, μέσω του πακέτου ScraperFC.

Το tournament id (185) προέρχεται απευθείας από το URL που έδωσες:
https://www.sofascore.com/el/football/tournament/greece/stoiximan-super-league/185#id:98659

ΣΗΜΑΝΤΙΚΟ:
Η Ελληνική Super League ΔΕΝ υπάρχει (ακόμα) μέσα στο ενσωματωμένο comps.yaml
του ScraperFC (εκεί έχει μόνο ένα προκαθορισμένο σετ πρωταθλημάτων). Το μόνο
πράγμα που χρειάζεται πραγματικά η βιβλιοθήκη από αυτό το αρχείο είναι το
Sofascore tournament id, οπότε το προσθέτουμε εμείς οι ίδιοι δυναμικά
("monkeypatch") στη μνήμη, πριν καλέσουμε οποιαδήποτε συνάρτηση. Δεν
πειράζουμε κανένα αρχείο του πακέτου.

Τι κατεβάζει το script:
  1. Όλες τις σεζόν/χρονιές που υποστηρίζει το Sofascore για το πρωτάθλημα
  2. Όλους τους αγώνες (ανά γύρο) μιας επιλεγμένης σεζόν
  3. Για κάθε αγώνα:
       - στατιστικά ομάδων (team stats)
       - στατιστικά παικτών (player stats)
       - σουτ (shots)
       - momentum αγώνα
       - μέσες θέσεις παικτών (average positions)
       - heatmaps παικτών
       - IDs παικτών που συμμετείχαν
  4. Συγκεντρωτικά δεδομένα σεζόν (ΜΟΝΟ για τη ζητούμενη σεζόν, όχι ιστορικό καριέρας):
       - στατιστικά όλων των παικτών (season totals & per90)
       - στατιστικά όλων των ομάδων (season totals)
       - λίστα με όλα τα player IDs του πρωταθλήματος

  ΣΗΜΕΙΩΣΗ: Δεν κατεβάζουμε το scrape_player_details() του ScraperFC, γιατί
  εκείνη η συνάρτηση φέρνει μαζί και το πλήρες ιστορικό καριέρας κάθε παίκτη
  (όλες τις σεζόν/διοργανώσεις), όχι μόνο τη ζητούμενη σεζόν.

Εγκατάσταση πριν τρέξεις το script:
    pip install ScraperFC pandas tqdm pyyaml

Παράδειγμα εκτέλεσης:
    python scrape_greek_super_league.py --year "26/27"
    python scrape_greek_super_league.py --list-seasons
    python scrape_greek_super_league.py --year "24/25" --start-round 1 --end-round 5

Τα αρχεία αποθηκεύονται σε: ./output/<year>/
Το script είναι "resumable": αν το ξανατρέξεις, δεν ξαναβγάζει αγώνες που
έχουν ήδη αποθηκευτεί (εκτός αν διαγράψεις τα αρχεία τους).
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import ScraperFC as sfc
import ScraperFC.sofascore as sfc_sofascore_module

# ----------------------------------------------------------------------------
# 1) Καταχώρηση του πρωταθλήματος στο ScraperFC (μόνο στη μνήμη, runtime)
# ----------------------------------------------------------------------------
TOURNAMENT_ID = 185  # Greece - Stoiximan Super League (από το URL σου)
LEAGUE_NAME = "Greece Super League"  # όνομα που θα χρησιμοποιούμε εμείς

sfc_sofascore_module.comps[LEAGUE_NAME] = {"SOFASCORE": TOURNAMENT_ID}

# ----------------------------------------------------------------------------
# Βοηθητικά
# ----------------------------------------------------------------------------

MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 5


def safe_call(fn, *args, **kwargs):
    """Καλεί μια συνάρτηση του ScraperFC με retries, γιατί το Sofascore μπορεί
    περιστασιακά να μπλοκάρει/αργεί το request μέσω του headless browser."""
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last_err = e
            time.sleep(RETRY_SLEEP_SECONDS * attempt)
    raise last_err


def df_to_csv(df, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if df is None:
        df = pd.DataFrame()
    df.to_csv(path, index=False, encoding="utf-8-sig")


def dict_to_json(d, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2, default=str)


# ----------------------------------------------------------------------------
# Κύρια λογική
# ----------------------------------------------------------------------------
year = "26/27"
def main():
    parser = argparse.ArgumentParser(
        description="Κατέβασμα δεδομένων Stoiximan Super League από Sofascore (ScraperFC)"
    )
    parser.add_argument(
        "--year", type=str, default=None,
        help="Σεζόν προς κατέβασμα, π.χ. '24/25'. Αν δεν δοθεί, χρησιμοποιείται η πιο πρόσφατη."
    )
    parser.add_argument(
        "--list-seasons", action="store_true",
        help="Τύπωσε όλες τις διαθέσιμες σεζόν και βγες."
    )
    parser.add_argument(
        "--out", type=str, default="output",
        help="Φάκελος εξόδου (default: ./output)"
    )
    parser.add_argument(
        "--start-round", type=int, default=None,
        help="Προαιρετικό: κατέβασε μόνο από αυτόν τον γύρο και μετά (π.χ. 1)."
    )
    parser.add_argument(
        "--end-round", type=int, default=None,
        help="Προαιρετικό: κατέβασε μόνο μέχρι αυτόν τον γύρο (π.χ. 5)."
    )
    parser.add_argument(
        "--sleep", type=float, default=1.0,
        help="Δευτερόλεπτα αναμονής ανάμεσα σε requests αγώνων (default: 1.0)."
    )
    parser.add_argument(
        "--skip-match-details", action="store_true",
        help="Αν δοθεί, παραλείπει τα ανά-αγώνα δεδομένα και κατεβάζει μόνο τα συγκεντρωτικά σεζόν."
    )
    args = parser.parse_args()

    sofascore = sfc.Sofascore()

    print(f"Ανάκτηση διαθέσιμων σεζόν για {LEAGUE_NAME} (tournament id {TOURNAMENT_ID})...")
    valid_seasons = safe_call(sofascore.get_valid_seasons, LEAGUE_NAME)
    # valid_seasons: dict {year_str: season_id}, π.χ. {'24/25': 12345, '23/24': 11111, ...}

    if args.list_seasons or not valid_seasons:
        print("\nΔιαθέσιμες σεζόν:")
        for y in valid_seasons:
            print(f"  - {y}")
        if args.list_seasons:
            sys.exit(0)

    year = args.year
    if year is None:
        # Το πρώτο key στο dict που επιστρέφει το Sofascore είναι συνήθως το πιο πρόσφατο
        year = next(iter(valid_seasons.keys()))
        print(f"Δεν δόθηκε --year, χρησιμοποιείται η πιο πρόσφατη σεζόν: '{year}'")

    if year not in valid_seasons:
        print(f"Η σεζόν '{year}' δεν είναι έγκυρη. Διαθέσιμες σεζόν: {list(valid_seasons.keys())}")
        sys.exit(1)

    out_dir = Path(args.out) / year.replace("/", "-")
    matches_dir = out_dir / "matches"
    out_dir.mkdir(parents=True, exist_ok=True)
    matches_dir.mkdir(parents=True, exist_ok=True)

    errors_log = out_dir / "errors.log"

    def log_error(context: str, err: Exception):
        with open(errors_log, "a", encoding="utf-8") as f:
            f.write(f"[{context}] {err}\n")
            f.write(traceback.format_exc())
            f.write("\n" + "-" * 80 + "\n")

    # ------------------------------------------------------------------
    # 2) Λίστα αγώνων της σεζόν
    # ------------------------------------------------------------------
    print(f"Ανάκτηση όλων των αγώνων για τη σεζόν '{year}'...")
    match_dicts = safe_call(sofascore.get_match_dicts, year, LEAGUE_NAME)
    print(f"Βρέθηκαν {len(match_dicts)} αγώνες.")

    # Μετατροπή σε πίνακα με βασικά metadata κάθε αγώνα
    matches_meta = []
    for m in match_dicts:
        try:
            matches_meta.append({
                "match_id": m.get("id"),
                "round": (m.get("roundInfo") or {}).get("round"),
                "home_team": (m.get("homeTeam") or {}).get("name"),
                "away_team": (m.get("awayTeam") or {}).get("name"),
                "home_score": (m.get("homeScore") or {}).get("current"),
                "away_score": (m.get("awayScore") or {}).get("current"),
                "start_timestamp": m.get("startTimestamp"),
                "status": ((m.get("status") or {}).get("description")),
            })
        except Exception as e:
            log_error(f"parsing match metadata {m.get('id')}", e)

    matches_df = pd.DataFrame(matches_meta).sort_values(
        by=["round", "start_timestamp"], na_position="last"
    )
    df_to_csv(matches_df, out_dir / "season_matches.csv")
    print(f"Αποθηκεύτηκε: {out_dir / 'season_matches.csv'}")

    # Φιλτράρισμα ανά γύρο αν ζητήθηκε
    if args.start_round is not None:
        matches_df = matches_df[matches_df["round"] >= args.start_round]
    if args.end_round is not None:
        matches_df = matches_df[matches_df["round"] <= args.end_round]

    # ------------------------------------------------------------------
    # 3) Συγκεντρωτικά δεδομένα σεζόν (παίκτες / ομάδες)
    # ------------------------------------------------------------------
    print("Ανάκτηση συγκεντρωτικών στατιστικών παικτών σεζόν (total)...")
    try:
        player_league_stats_total = safe_call(
            sofascore.scrape_player_league_stats, year, LEAGUE_NAME, accumulation="total"
        )
        df_to_csv(player_league_stats_total, out_dir / "season_player_stats_total.csv")
    except Exception as e:
        log_error("scrape_player_league_stats (total)", e)

    print("Ανάκτηση συγκεντρωτικών στατιστικών παικτών σεζόν (per90)...")
    try:
        player_league_stats_per90 = safe_call(
            sofascore.scrape_player_league_stats, year, LEAGUE_NAME, accumulation="per90"
        )
        df_to_csv(player_league_stats_per90, out_dir / "season_player_stats_per90.csv")
    except Exception as e:
        log_error("scrape_player_league_stats (per90)", e)

    print("Ανάκτηση γενικών στατιστικών ομάδων σεζόν...")
    try:
        team_league_stats = safe_call(sofascore.scrape_team_league_stats, year, LEAGUE_NAME)
        df_to_csv(team_league_stats, out_dir / "season_team_stats.csv")
    except Exception as e:
        log_error("scrape_team_league_stats", e)

    # ΣΗΜΕΙΩΣΗ: Σκόπιμα ΔΕΝ καλούμε το sofascore.scrape_player_details() εδώ.
    # Αυτή η συνάρτηση κατεβάζει, εκτός από τα βιογραφικά, και το πλήρες
    # "career stats" ιστορικό κάθε παίκτη (όλες τις σεζόν/διοργανώσεις της
    # καριέρας του), κάτι που δεν ζητήθηκε — θέλουμε δεδομένα μόνο για τη
    # συγκεκριμένη σεζόν/πρωτάθλημα.

    print("Ανάκτηση λίστας player IDs πρωταθλήματος...")
    try:
        player_ids = safe_call(sofascore.get_league_player_ids, year, LEAGUE_NAME)
        dict_to_json(player_ids, out_dir / "season_player_ids.json")
    except Exception as e:
        log_error("get_league_player_ids", e)

    if args.skip_match_details:
        print("Παραλείπονται τα ανά-αγώνα δεδομένα (--skip-match-details). Τέλος.")
        return

    # ------------------------------------------------------------------
    # 4) Ανά αγώνα δεδομένα
    # ------------------------------------------------------------------
    print(f"Ξεκινάει το κατέβασμα ανά-αγώνα δεδομένων για {len(matches_df)} αγώνες...")

    for _, row in tqdm(matches_df.iterrows(), total=len(matches_df), desc="Αγώνες"):
        match_id = row["match_id"]
        if match_id is None:
            continue
        match_id = int(match_id)
        match_folder = matches_dir / str(match_id)

        # Αν έχει ήδη κατέβει, προσπερνάμε (resumable)
        marker = match_folder / "_done.marker"
        if marker.exists():
            continue

        match_folder.mkdir(parents=True, exist_ok=True)

        # Στατιστικά ομάδων
        try:
            team_stats = safe_call(sofascore.scrape_team_match_stats, match_id)
            df_to_csv(team_stats, match_folder / "team_stats.csv")
        except Exception as e:
            log_error(f"scrape_team_match_stats {match_id}", e)

        # Στατιστικά παικτών
        try:
            player_stats = safe_call(sofascore.scrape_player_match_stats, match_id)
            df_to_csv(player_stats, match_folder / "player_stats.csv")
        except Exception as e:
            log_error(f"scrape_player_match_stats {match_id}", e)

        # Σουτ
        try:
            shots = safe_call(sofascore.scrape_match_shots, match_id)
            df_to_csv(shots, match_folder / "shots.csv")
        except Exception as e:
            log_error(f"scrape_match_shots {match_id}", e)

        # Momentum
        try:
            momentum = safe_call(sofascore.scrape_match_momentum, match_id)
            df_to_csv(momentum, match_folder / "momentum.csv")
        except Exception as e:
            log_error(f"scrape_match_momentum {match_id}", e)

        # Μέσες θέσεις παικτών
        try:
            avg_pos = safe_call(sofascore.scrape_player_average_positions, match_id)
            df_to_csv(avg_pos, match_folder / "average_positions.csv")
        except Exception as e:
            log_error(f"scrape_player_average_positions {match_id}", e)

        # Heatmaps (dict -> json, όχι DataFrame)
        try:
            heatmaps = safe_call(sofascore.scrape_heatmaps, match_id)
            dict_to_json(heatmaps, match_folder / "heatmaps.json")
        except Exception as e:
            log_error(f"scrape_heatmaps {match_id}", e)

        # IDs παικτών που έπαιξαν
        try:
            player_ids_match = safe_call(sofascore.get_match_player_ids, match_id)
            dict_to_json(player_ids_match, match_folder / "player_ids.json")
        except Exception as e:
            log_error(f"get_match_player_ids {match_id}", e)

        # Σημειώνουμε τον αγώνα ως ολοκληρωμένο
        marker.write_text("ok")

        time.sleep(args.sleep)

    print(f"\nΤέλος! Όλα τα δεδομένα αποθηκεύτηκαν στο: {out_dir.resolve()}")
    print(f"Σφάλματα (αν υπάρχουν) καταγράφηκαν στο: {errors_log.resolve()}")


if __name__ == "__main__":
    main()