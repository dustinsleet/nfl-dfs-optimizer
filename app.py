import csv
import io
import math
import requests
import numpy as np
import pandas as pd
import streamlit as st
from ortools.sat.python import cp_model

st.set_page_config(page_title="NFL DFS Optimizer", page_icon="🏈", layout="wide")

st.title("🏈 NFL DraftKings GPP Optimizer")
st.caption("Mobile-friendly MVP • DraftKings Classic • Upload a player-pool CSV to get started")

REQUIRED = ["name", "position", "team", "salary"]
OPTIONAL_NUMERIC = [
    "season_fp_avg", "last4_fp_avg", "last8_fp_avg",
    "snap_share", "target_share", "carries_pg", "targets_pg",
    "red_zone_touches_pg", "game_total", "spread",
    "ceiling_fp", "projected_ownership"
]

INJURY_URL = "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries.csv"


def fetch_injury_data():
    response = requests.get(INJURY_URL, timeout=30)
    response.raise_for_status()
    return pd.read_csv(io.BytesIO(response.content))


try:
    injury_data = fetch_injury_data()

    st.success(f"Injury feed connected: {len(injury_data)} players")

    skill_positions = ["QB", "RB", "WR", "TE"]
    
    injury_data = injury_data[
        injury_data["position"].isin(skill_positions)
    ].copy()

    out_or_ir = injury_data[
        (
           injury_data["injury_status"]
           .astype(str)
           .str.strip()
           .str.lower()
           .eq("out")
        )
        |
        (
           injury_data["status"]
           .astype(str)
           .str.strip()
           .str.upper()
           .eq("IR")
        )
    ]

    st.write("Players marked Out or on IR:", len(out_or_ir))

    st.dataframe(
        out_or_ir[
            ["full_name", "team", "position", "injury_status", "status"]
        ]
    )

except Exception as e:
    st.error(f"Injury feed unavailable: {e}")
    
def normalize_columns(df):
    df = df.copy()
    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]

    aliases = {
        "player": "name",
        "player_name": "name",
        "pos": "position",
        "salary_usd": "salary",
        "opp": "opponent",
        "opposing_team": "opponent",
        "dk_id": "id",
        "player_id": "id",
        "ownership": "projected_ownership",
        "last_4_fp_avg": "last4_fp_avg",
        "last_8_fp_avg": "last8_fp_avg",
        "season_avg": "season_fp_avg",

        # DraftKings CSV mappings
        "name_+_id": "name_id",
        "roster_position": "roster_position",
        "teamabbrev": "team",
        "avgpointspergame": "season_fp_avg"
    }

    df = df.rename(
        columns={k: v for k, v in aliases.items() if k in df.columns}
    )

    return df


def as_num(series, default=0.0):
    return pd.to_numeric(series, errors="coerce").fillna(default)

def build_projections(df, weights, role_weight, ceiling_multiplier):
    d = df.copy()
    for c in OPTIONAL_NUMERIC:
        if c not in d:
            d[c] = np.nan
        d[c] = as_num(d[c], np.nan)

    season = d["season_fp_avg"]
    recent = d["last4_fp_avg"].fillna(d["last8_fp_avg"]).fillna(season)
    baseline = weights[0] * season.fillna(recent) + weights[1] * recent.fillna(season)
    # Use position-relative opportunity indicators only when supplied.
    # Percent inputs may be entered as either 0-1 or 0-100.
    snap = d["snap_share"].copy()
    target = d["target_share"].copy()
    snap = np.where(snap > 1, snap / 100.0, snap)
    target = np.where(target > 1, target / 100.0, target)
    d["_snap"] = pd.Series(snap, index=d.index)
    d["_target"] = pd.Series(target, index=d.index)

    # A modest, transparent role adjustment. Missing features contribute zero.
    role = (
        0.10 * ((d["_snap"].fillna(0.50) - 0.50) / 0.50).clip(-1, 1) +
        0.08 * ((d["_target"].fillna(0.15) - 0.15) / 0.15).clip(-1, 1) +
        0.035 * ((d["carries_pg"].fillna(5) - 5) / 10).clip(-1, 1) +
        0.025 * ((d["targets_pg"].fillna(3) - 3) / 5).clip(-1, 1) +
        0.025 * ((d["red_zone_touches_pg"].fillna(0.8) - 0.8) / 2).clip(-1, 1)
    )
    calculated_proj = baseline.fillna(0) * (1 + role_weight * role)

    if "manual_projection" in d.columns:
        manual_proj = pd.to_numeric(d["manual_projection"], errors="coerce")
        proj = manual_proj.fillna(calculated_proj)
    else:
        proj = calculated_proj
    d["projection"] = proj.clip(lower=0).round(2)

    if d["ceiling_fp"].notna().any():
        d["ceiling"] = d["ceiling_fp"].fillna(d["projection"] * ceiling_multiplier)
    else:
        d["ceiling"] = d["projection"] * ceiling_multiplier
    d["ownership"] = d["projected_ownership"].fillna(0).clip(lower=0, upper=100)
    d["value"] = (d["projection"] / (d["salary"].replace(0, np.nan) / 1000)).round(2)
    return d


def validate_exposures(df, count, max_exposure):
    errors = []
    warnings = []

    position_minimums = {
        "QB": 0, "RB": 0, "WR": 0, "TE": 0, "DST": 0
    }

    position_maximums = {
        "QB": 0, "RB": 0, "WR": 0, "TE": 0, "DST": 0
    }

    for _, row in df.iterrows():
        name = row["name"]
        position = row["position"]

        minimum = float(row["min_exposure"])
        maximum = float(row["max_exposure"])

        if not (
            math.isfinite(minimum)
            and math.isfinite(maximum)
            and 0 <= minimum <= maximum <= 100
        ):
            errors.append(f"{name}: Invalid exposure settings.")
            continue

        if row["exclude"]:
            if minimum > 0:
                errors.append(
                    f"{name}: Excluded player has a positive minimum exposure."
                )
            continue

        effective_maximum = min(maximum, max_exposure)

        min_count = math.ceil(count * minimum / 100)
        max_count = math.floor(count * effective_maximum / 100)

        if min_count > max_count:
            errors.append(
                f"{name}: Minimum requires {min_count} appearances, "
                f"but maximum allows only {max_count}."
            )

        position_minimums[position] += min_count
        position_maximums[position] += max_count

    roster_limits = {
        "QB": (1, 1),
        "RB": (2, 3),
        "WR": (3, 4),
        "TE": (1, 2),
        "DST": (1, 1)
    }

    for position, (min_slots, max_slots) in roster_limits.items():
        if position_minimums[position] > count * max_slots:
            errors.append(
                f"{position}: Minimum exposures exceed available roster spots."
            )

        if position_maximums[position] < count * min_slots:
            errors.append(
                f"{position}: Maximum exposures are too restrictive "
                "to fill all lineups."
            )

    if sum(position_minimums.values()) > count * 9:
        errors.append(
            "Total minimum exposures exceed available roster spots."
        )

    flex_positions = ["RB", "WR", "TE"]

    if sum(position_minimums[p] for p in flex_positions) > count * 7:
        errors.append(
            "Combined RB, WR and TE minimum exposures exceed available spots."
        )

    if sum(position_maximums[p] for p in flex_positions) < count * 7:
        errors.append(
            "Combined RB, WR and TE maximum exposures are too restrictive."
        )

    return errors, warnings


def get_opponent(team, game_info):
    team = str(team).strip().upper()
    parts = str(game_info).strip().upper().split()

    if not parts:
        return None

    matchup = parts[0].split("@")

    if len(matchup) != 2:
        return None

    away, home = matchup

    if team == away:
        return home

    if team == home:
        return away

    return None


def make_lineups(df, count, salary_cap, min_salary, max_from_team, max_exposure,
                 stack_mode, objective_mode, own_weight, ceiling_weight,
                 max_qb_dst_conflict, bringback_stack_size,
                 bringback_compliance, outcome_variability):

    import time


    started = time.monotonic()

    players = df.reset_index(drop=True).copy()
    n = len(players)

    positions = players["position"].tolist()
    teams = players["team"].astype(str).tolist()
    salaries = players["salary"].astype(int).tolist()

    minimum_exposures = {
        i: math.ceil(
            count * float(players.iloc[i]["min_exposure"]) / 100
        )
        for i in range(n)
    }

    maximum_exposures = {
        i: math.floor(
            count * min(
                float(players.iloc[i]["max_exposure"]),
                max_exposure
            ) / 100
        )
        for i in range(n)
    }

    empty_exposures = {i: 0 for i in range(n)}

    for i in range(n):
        if minimum_exposures[i] > maximum_exposures[i]:
            st.error(
                f"Invalid exposure limits for {players.iloc[i]['name']}."
            )
            return [], empty_exposures

    active = [
        i for i in range(n)
        if maximum_exposures[i] > 0
    ]

    position_ids = {
        p: [i for i in active if positions[i] == p]
        for p in ["QB", "RB", "WR", "TE", "DST"]
    }

    team_ids = {
        team: [i for i in active if teams[i] == team]
        for team in sorted(set(teams))
    }

    model = cp_model.CpModel()

    y = {
        (l, i): model.NewBoolVar(f"p_{l}_{i}")
        for l in range(count)
        for i in active
    }

    print(
        f"Building portfolio: {count} lineups, "
        f"{len(active)} eligible players.",
        flush=True
    )

    for l in range(count):

        model.Add(
            sum(y[l, i] for i in active) == 9
        )

        model.Add(
            sum(y[l, i] for i in position_ids["QB"]) == 1
        )

        model.Add(
            sum(y[l, i] for i in position_ids["DST"]) == 1
        )

        for position, minimum, maximum in [
            ("RB", 2, 3),
            ("WR", 3, 4),
            ("TE", 1, 2)
        ]:
            position_count = sum(
                y[l, i] for i in position_ids[position]
            )

            model.Add(position_count >= minimum)
            model.Add(position_count <= maximum)

        salary = sum(
            salaries[i] * y[l, i]
            for i in active
        )

        model.Add(salary <= salary_cap)
        model.Add(salary >= min_salary)

        for ids in team_ids.values():
            model.Add(
                sum(y[l, i] for i in ids) <= max_from_team
            )

        if stack_mode != "No stack requirement":
            for i in position_ids["QB"]:

                teammates = [
                    j for j in team_ids[teams[i]]
                    if positions[j] in ["WR", "TE"]
                ]

                if teammates:
                    model.Add(
                        sum(y[l, j] for j in teammates)
                        >= y[l, i]
                    )
                else:
                    model.Add(y[l, i] == 0)

    # Hard portfolio exposure constraints.
    for i in active:

        appearances = sum(
            y[l, i] for l in range(count)
        )

        model.Add(
            appearances >= minimum_exposures[i]
        )

        model.Add(
            appearances <= maximum_exposures[i]
        )

    # Hard opposing QB/DST portfolio limit.
    if max_qb_dst_conflict < 100:

        if "game_info" not in players.columns:
            st.error(
                "Game Info is missing. Cannot enforce "
                "the opposing QB/DST limit."
            )
            return [], empty_exposures

        opponents = {
            i: get_opponent(
                teams[i],
                players.iloc[i]["game_info"]
            )
            for i in position_ids["QB"] + position_ids["DST"]
        }

        if any(v is None for v in opponents.values()):
            st.error(
                "Unable to identify one or more matchups "
                "from DraftKings Game Info."
            )
            return [], empty_exposures

        conflict_vars = []

        for l in range(count):

            for qb in position_ids["QB"]:

                for dst in position_ids["DST"]:

                    if opponents[qb] != teams[dst]:
                        continue

                    conflict = model.NewBoolVar(
                        f"qb_dst_conflict_{l}_{qb}_{dst}"
                    )

                    model.Add(conflict <= y[l, qb])
                    model.Add(conflict <= y[l, dst])

                    model.Add(
                        conflict >=
                        y[l, qb] + y[l, dst] - 1
                    )

                    conflict_vars.append(conflict)

        max_conflicts = math.floor(
            count * max_qb_dst_conflict / 100
        )

        model.Add(
            sum(conflict_vars) <= max_conflicts
        )

    # Hard offensive stack bring-back constraint.
    if bringback_compliance > 0:

        if "game_info" not in players.columns:
            st.error(
                "Game Info is missing. Cannot enforce "
                "the bring-back constraint."
            )
            return [], empty_exposures

        offensive_ids = {
            team: [
                i for i in ids
                if positions[i] in ["QB", "RB", "WR", "TE"]
            ]
            for team, ids in team_ids.items()
        }

        team_opponents = {}

        for team, ids in offensive_ids.items():

            if not ids:
                continue

            detected = {
                get_opponent(
                    team,
                    players.iloc[i]["game_info"]
                )
                for i in ids
            }

            if None in detected or len(detected) != 1:
                st.error(
                    f"Unable to verify opponent for {team}."
                )
                return [], empty_exposures

            team_opponents[team] = next(iter(detected))

        qualifying_stacks = []
        compliant_stacks = []

        for l in range(count):

            for team, ids in offensive_ids.items():

                if len(ids) < bringback_stack_size:
                    continue

                opponent = team_opponents[team]

                opponent_ids = offensive_ids.get(
                    opponent, []
                )

                team_count = sum(
                    y[l, i] for i in ids
                )

                opponent_count = sum(
                    y[l, i] for i in opponent_ids
                )

                has_stack = model.NewBoolVar(
                    f"offensive_stack_{l}_{team}"
                )

                model.Add(
                    team_count >= bringback_stack_size
                ).OnlyEnforceIf(has_stack)

                model.Add(
                    team_count < bringback_stack_size
                ).OnlyEnforceIf(has_stack.Not())

                has_bringback = model.NewBoolVar(
                    f"has_bringback_{l}_{team}"
                )

                model.Add(
                    opponent_count >= 1
                ).OnlyEnforceIf(has_bringback)

                model.Add(
                    opponent_count == 0
                ).OnlyEnforceIf(has_bringback.Not())

                compliant = model.NewBoolVar(
                    f"compliant_stack_{l}_{team}"
                )

                model.Add(compliant <= has_stack)

                model.Add(compliant <= has_bringback)

                model.Add(
                    compliant >=
                    has_stack + has_bringback - 1
                )

                qualifying_stacks.append(has_stack)
                compliant_stacks.append(compliant)

        model.Add(
            100 * sum(compliant_stacks)
            >= bringback_compliance
            * sum(qualifying_stacks)
        )

    # GPP objective and controlled diversification.
    rng = np.random.default_rng(20261224)


    scores = {}

    for i in active:

        p = players.iloc[i]

        projection = float(p["projection"])
        ceiling = float(p["ceiling"])
        ownership = float(p["ownership"])

        score = projection

        if objective_mode == "GPP ceiling":
            score += ceiling_weight * max(
                0, ceiling - projection
            )

            score -= (
                own_weight
                * (ownership / 100.0)
                * projection
                * 0.15
            )

        scores[i] = score

    # Position-specific outcome variability.
    position_variability = {
        "QB": 0.5,
        "RB": 2 / 3,
        "WR": 1.0,
        "TE": 1.0,
        "DST": 7 / 6
    }

    base_variability = outcome_variability / 100.0

    objective_terms = []

    for l in range(count):
        for i in active:

            variation = (
                base_variability
                * position_variability.get(
                    positions[i], 1.0
                )
            )

            adjustment = rng.uniform(
                1 - variation,
                1 + variation
            )

            score = int(
                round(scores[i] * adjustment * 100)
            )

            objective_terms.append(
                score * y[l, i]
            )

    model.Maximize(sum(objective_terms))

    print(
        f"Initial model built in "
        f"{time.monotonic() - started:.1f} seconds.",
        flush=True
    )

    # Add exact overlap constraints only for lineup
    # pairs that violate the diversification rule.
    constrained_pairs = set()

    deadline = time.monotonic() + 120

    while True:

        remaining = deadline - time.monotonic()

        if remaining <= 0:
            st.error(
                "Optimization timed out before finding "
                "a complete diversified portfolio."
            )
            return [], empty_exposures

        solver = cp_model.CpSolver()

        solver.parameters.max_time_in_seconds = min(
            30.0, remaining
        )

        solver.parameters.num_search_workers = 2
        solver.parameters.relative_gap_limit = 0.03

        print(
            f"Solving portfolio. "
            f"Constrained lineup pairs: "
            f"{len(constrained_pairs)}.",
            flush=True
        )

        status = solver.Solve(model)

        print(
            f"Solver status: {solver.StatusName(status)}",
            flush=True
        )

        if status == cp_model.INFEASIBLE:
            st.error(
                "No portfolio can satisfy all current constraints."
            )
            return [], empty_exposures

        if status not in (
            cp_model.OPTIMAL,
            cp_model.FEASIBLE
        ):
            st.error(
                "The solver could not find a valid portfolio "
                "within its limits. Settings may still be feasible."
            )
            return [], empty_exposures

        selected_sets = [
            {
                i for i in active
                if solver.Value(y[l, i])
            }
            for l in range(count)
        ]

        conflicts = []

        for l1 in range(count):
            for l2 in range(l1 + 1, count):

                if len(
                    selected_sets[l1] & selected_sets[l2]
                ) > 7:
                    conflicts.append((l1, l2))

        if not conflicts:
            break

        for l1, l2 in conflicts:

            if (l1, l2) in constrained_pairs:
                continue

            overlap = []

            for i in active:

                both = model.NewBoolVar(
                    f"overlap_{l1}_{l2}_{i}"
                )

                model.Add(both <= y[l1, i])
                model.Add(both <= y[l2, i])

                model.Add(
                    both >= y[l1, i] + y[l2, i] - 1
                )

                overlap.append(both)

            model.Add(sum(overlap) <= 7)

            constrained_pairs.add((l1, l2))

        print(
            f"Found {len(conflicts)} lineup overlap conflicts.",
            flush=True
        )

    # Assign roster slots after optimization.
    results = []
    exposures = {i: 0 for i in range(n)}

    for selected in selected_sets:

        groups = {
            p: sorted(
                i for i in selected
                if positions[i] == p
            )
            for p in ["QB", "RB", "WR", "TE", "DST"]
        }

        assignments = {
            "QB": groups["QB"][0],
            "RB1": groups["RB"][0],
            "RB2": groups["RB"][1],
            "WR1": groups["WR"][0],
            "WR2": groups["WR"][1],
            "WR3": groups["WR"][2],
            "TE": groups["TE"][0],
            "DST": groups["DST"][0]
        }

        flex = selected - set(assignments.values())

        if len(flex) != 1:
            st.error("Roster assignment verification failed.")
            return [], empty_exposures

        assignments["FLEX"] = next(iter(flex))

        lineup = []

        for slot in [
            "QB", "RB1", "RB2",
            "WR1", "WR2", "WR3",
            "TE", "FLEX", "DST"
        ]:

            i = assignments[slot]

            row = players.iloc[i].to_dict()
            row["_player_index"] = i
            row["roster_slot"] = slot

            lineup.append(row)
            exposures[i] += 1

        results.append(lineup)

    # Final mandatory exposure verification.
    for i in range(n):

        if not (
            minimum_exposures[i]
            <= exposures[i]
            <= maximum_exposures[i]
        ):
            st.error(
                f"Exposure verification failed for "
                f"{players.iloc[i]['name']}."
            )
            return [], empty_exposures

    if len(results) != count:
        st.error("Incomplete portfolio.")
        return [], empty_exposures

    print(
        f"Successfully generated {len(results)} lineups "
        f"in {time.monotonic() - started:.1f} seconds.",
        flush=True
    )

    return results, exposures


with st.sidebar:
    st.header("Optimizer settings")
    lineup_count = st.slider("Number of lineups", 20, 30, 20, step=10)
    salary_cap = st.number_input("Salary cap ($)", min_value=40000, max_value=60000, value=50000, step=500)
    min_salary = st.number_input("Minimum salary used ($)", min_value=0, max_value=50000, value=48000, step=500)
    max_from_team = st.slider("Maximum players from one team", 1, 9, 4)
    stack_mode = st.selectbox("QB stacking", ["Require QB + teammate WR/TE", "No stack requirement"])
    objective_mode = st.selectbox("Lineup objective", ["GPP ceiling", "Projection"])
    max_exposure = st.slider("Maximum player exposure (%)", 10, 100, 50, step=5)

    max_qb_dst_conflict = st.slider(
        "Maximum opposing QB/DST exposure (%)",
        0, 100, 10, step=5
    )

    st.caption(
        f"Up to {math.floor(lineup_count * max_qb_dst_conflict / 100)} "
        f"of {lineup_count} lineups may contain opposing QB/DST."
    )

    bringback_stack_size = st.selectbox(
        "Offensive stack size requiring bring-back",
        options=[2, 3, 4],
        index=1
    )

    bringback_compliance = st.slider(
        "Minimum bring-back compliance (%)",
        0, 100, 90, step=5
    )

    st.caption(
        f"At least {bringback_compliance}% of stacks "
        f"with {bringback_stack_size}+ offensive players "
        "must include an opposing offensive player."
    )

    outcome_variability = st.slider(
        "Player outcome variability (%)",
        min_value=0,
        max_value=50,
        value=30,
        step=5,
        help=(
            "Higher variability gives similarly projected "
            "players more opportunities to enter lineups. "
            "QB and RB receive less variability than "
            "WR, TE and DST."
        )
    )

    st.caption(
        f"QB: ±{outcome_variability * 0.5:.1f}% | "
        f"RB: ±{outcome_variability * 2 / 3:.1f}% | "
        f"WR: ±{outcome_variability:.1f}% | "
        f"TE: ±{outcome_variability:.1f}% | "
        f"DST: ±{outcome_variability * 7 / 6:.1f}%"
    )

    min_player_projection = st.number_input(


        "Minimum player projection",
        min_value=0.0,
        max_value=20.0,
        value=2.0,
        step=0.5
    )
    st.divider()
    st.subheader("Projection assumptions")
    season_weight = st.slider("Season average weight", 0.0, 1.0, 0.60, 0.05)
    recent_weight = 1.0 - season_weight
    st.caption(f"Recent form weight: {recent_weight:.0%}")
    role_weight = st.slider("Role adjustment strength", 0.0, 1.0, 0.50, 0.05)
    ceiling_multiplier = st.slider("Fallback ceiling multiplier", 1.1, 2.5, 1.65, 0.05)
    ceiling_weight = st.slider("Ceiling upside weight", 0.0, 1.0, 0.45, 0.05)
    own_weight = st.slider("Ownership penalty strength", 0.0, 2.0, 0.50, 0.05)

st.info("This first version is a DraftKings Classic prototype. It does not yet scrape DraftKings or fetch live NFL data. Upload a current DraftKings player-pool CSV plus historical/usage fields to calculate projections.")

uploaded = st.file_uploader("Upload DraftKings player-pool CSV", type=["csv"])
if uploaded:
    try:    
        content = uploaded.getvalue()
        text_content = content.decode("utf-8-sig")

        reader = csv.reader(io.StringIO(text_content))
        rows = list(reader)

        header_row = None

        for i, row in enumerate(rows):
            if (
                len(row) >= 19
                and row[10].strip().lower() == "position"
                and row[11].strip().lower() == "name + id"
                and row[12].strip().lower() == "name"
                and row[13].strip().lower() == "id"
            ):
                header_row = i
                break

        if header_row is None:
            st.error("Could not locate DraftKings player pool.")
            st.stop()

        headers = [c.strip() for c in rows[header_row][10:19]]

        player_rows = [
            row[10:19]
            for row in rows[header_row + 1:]
            if len(row) >= 19 and row[10].strip().upper() in ["QB", "RB", "WR", "TE", "DST"]
        ]

        raw = pd.DataFrame(player_rows, columns=headers)
        data = normalize_columns(raw)

        st.write("Original CSV columns:", list(raw.columns))
        st.write("Normalized columns:", list(data.columns))

        missing = [c for c in REQUIRED if c not in data.columns]
        if missing:
            st.error("Missing required columns: " + ", ".join(missing))
            st.write("Required: name, position, team, salary. Optional: " + ", ".join(OPTIONAL_NUMERIC))
            st.stop()
        data["position"] = data["position"].astype(str).str.upper().replace({"DEF":"DST","D/ST":"DST"})
        data["salary"] = as_num(data["salary"], 0).astype(int)
        data = data[data["position"].isin(["QB","RB","WR","TE","DST"]) & (data["salary"] > 0)].copy()
        if "injury_status" in data.columns:
            data["injury_status"] = data["injury_status"].astype(str).str.lower()
            data = data[~data["injury_status"].isin(["out","inactive","ir","suspended"])].copy()
        data = build_projections(data, (season_weight, recent_weight), role_weight, ceiling_multiplier)

        player_signature = tuple(
            data[["name", "position", "team", "salary"]]
            .fillna("")
            .astype(str)
            .itertuples(index=False, name=None)
        )

        if st.session_state.get("player_editor_signature") != player_signature:
            st.session_state["player_editor_signature"] = player_signature
            st.session_state["player_editor_data"] = data.copy()

        data = st.session_state["player_editor_data"].copy()

        st.success(f"Loaded {len(data)} eligible players.")
        st.subheader("Edit player projections")

        data["manual_projection"] = data["manual_projection"] if "manual_projection" in data.columns else np.nan
        data["min_exposure"] = data["min_exposure"] if "min_exposure" in data.columns else 0
        data["max_exposure"] = data["max_exposure"] if "max_exposure" in data.columns else 100
        data["exclude"] = data["exclude"] if "exclude" in data.columns else False

        st.subheader("Filter players")

        position_filter = st.selectbox(
            "Position",
            ["All", "QB", "RB", "WR", "TE", "DST"],
            key="position_filter"
        )

        team_options = ["All"] + sorted(
            data["team"].dropna().astype(str).unique().tolist()
        )

        team_filter = st.selectbox(
            "Team",
            team_options,
            key="team_filter"
        )

        salary_options = [
            "All",
            "Under $3,000",
            "$3,000–$3,999",
            "$4,000–$4,999",
            "$5,000–$5,999",
            "$6,000–$6,999",
            "$7,000–$7,999",
            "$8,000–$8,999",
            "$9,000–$9,999",
            "$10,000+"
        ]

        salary_filter = st.selectbox(
            "Salary",
            salary_options,
            key="salary_filter"
        )

        player_mask = pd.Series(True, index=data.index)

        if position_filter != "All":
            player_mask &= data["position"].astype(str).str.upper() == position_filter

        if team_filter != "All":
            player_mask &= data["team"].astype(str) == team_filter

        salary_values = pd.to_numeric(data["salary"], errors="coerce")

        if salary_filter == "Under $3,000":
            player_mask &= salary_values < 3000
        elif salary_filter == "$10,000+":
            player_mask &= salary_values >= 10000
        elif salary_filter != "All":
            lower = int(salary_filter.split("–")[0].replace("$", "").replace(",", ""))
            player_mask &= (salary_values >= lower) & (salary_values < lower + 1000)

        filtered_data = data.loc[player_mask].copy()

        st.caption(
            f"Showing {len(filtered_data)} of {len(data)} players."
        )

        st.info(
            "Make multiple edits or exclusions, then tap "
            "Apply player changes before switching filters "
            "or generating lineups."
        )

        edit_cols = [
            "name", "position", "team", "salary",
            "projection", "manual_projection",
            "min_exposure", "max_exposure"
        ]

        editable_data = filtered_data[edit_cols].copy()

        player_labels = {
            i: (
                f"{row['name']} | {row['position']} | "
                f"{row['team']} | ${int(row['salary']):,}"
            )
            for i, row in data.iterrows()
        }

        player_options = sorted(
            player_labels,
            key=lambda i: player_labels[i].lower()
        )

        current_exclusions = data.index[
            data["exclude"] == True
        ].tolist()

        editor_revision = st.session_state.get(
            "editor_revision", 0
        )

        editor_key = (
            f"{hash(player_signature)}_"
            f"{position_filter}_{team_filter}_"
            f"{salary_filter}_{editor_revision}"
        )

        with st.form(
            key=f"player_edit_form_{editor_key}"
        ):

            st.subheader("Bulk player exclusions")

            selected_exclusions = st.multiselect(
                "Search and select players to exclude",
                options=player_options,
                default=current_exclusions,
                format_func=lambda i: player_labels[i],
                key=f"bulk_exclusions_{editor_key}"
            )

            st.caption(
                "Remove a player from this list "
                "to make them eligible again."
            )

            st.subheader("Projections and exposures")

            edited_data = st.data_editor(
                editable_data,
                use_container_width=True,
                hide_index=True,
                key=f"player_table_{editor_key}",
                disabled=[
                    "name", "position", "team",
                    "salary", "projection"
                ],
                column_config={
                    "manual_projection":
                        st.column_config.NumberColumn(
                            "Manual Projection",
                            help=(
                                "Leave blank to use "
                                "calculated projection."
                            ),
                            min_value=0.0,
                            max_value=60.0,
                            step=0.5
                        ),
                    "min_exposure":
                        st.column_config.NumberColumn(
                            "Min Exposure %",
                            min_value=0,
                            max_value=100,
                            step=5
                        ),
                    "max_exposure":
                        st.column_config.NumberColumn(
                            "Max Exposure %",
                            min_value=0,
                            max_value=100,
                            step=5
                        )
                }
            )

            apply_changes = st.form_submit_button(
                "Apply player changes",
                type="primary",
                use_container_width=True
            )

        if apply_changes:

            for column in [
                "manual_projection",
                "min_exposure",
                "max_exposure"
            ]:
                data.loc[
                    edited_data.index, column
                ] = edited_data[column]

            data["exclude"] = data.index.isin(
                selected_exclusions
            )

            data = build_projections(
                data,
                (season_weight, recent_weight),
                role_weight,
                ceiling_multiplier
            )

            st.session_state[
                "player_editor_data"
            ] = data.copy()

            st.session_state[
                "editor_revision"
            ] = editor_revision + 1

            st.session_state[
                "player_changes_saved"
            ] = True

            st.rerun()

        if st.session_state.pop(
            "player_changes_saved", False
        ):
            st.success("Player changes saved.")

        excluded_players = data[data["exclude"] == True]

        with st.expander(f"View excluded players ({len(excluded_players)})"):
            if len(excluded_players) > 0:
                st.dataframe(
                    excluded_players[["name", "position", "team", "salary"]],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.caption("No players currently excluded.")
        data = build_projections(data, (season_weight, recent_weight), role_weight, ceiling_multiplier)

        auto_excluded = data["projection"] < min_player_projection

        st.caption(
            f"{int((auto_excluded & ~data['exclude']).sum())} additional players "
            f"automatically excluded below {min_player_projection:.1f} projected points."
        )

        if st.button("Generate lineups", type="primary", use_container_width=True):
            data = data.copy()
            data["exclude"] = data["exclude"] | auto_excluded

            validation_errors, validation_warnings = validate_exposures(
                data, lineup_count, max_exposure
            )

            if validation_errors:
                for error in validation_errors:
                    st.error(error)
            else:
                for warning in validation_warnings:
                    st.warning(warning)

                player_pool = data[~data["exclude"]].copy().reset_index(drop=True)

                if player_pool["position"].nunique() < 5:
                    st.error("The eligible player pool is incomplete.")
                    st.stop()

                with st.spinner("Optimizing portfolio. All exposure limits are mandatory..."):
                    lineups, exposures = make_lineups(
                        player_pool,
                        lineup_count,
                        salary_cap,
                        min_salary,
                        max_from_team,
                        max_exposure,
                        stack_mode,
                        objective_mode,
                        own_weight,
                        ceiling_weight,
                        max_qb_dst_conflict,
                        bringback_stack_size,
                        bringback_compliance,
                        outcome_variability
                    )


                if len(lineups) != lineup_count:
                    st.error(
                        "No complete valid portfolio was generated. "
                        "No lineups will be exported."
                    )
                else:

                    conflict_flags = []

                    for lineup in lineups:

                        qb = next(
                            p for p in lineup
                            if p["position"] == "QB"
                        )

                        dst = next(
                            p for p in lineup
                            if p["position"] == "DST"
                        )

                        opponent = get_opponent(
                            qb["team"],
                            qb.get("game_info", "")
                        )

                        if opponent is None:
                            conflict_flags.append(None)
                        else:
                            conflict_flags.append(
                                opponent == dst["team"]
                            )

                    conflict_count = sum(
                        flag is True
                        for flag in conflict_flags
                    )

                    max_conflicts = math.floor(
                        lineup_count
                        * max_qb_dst_conflict / 100
                    )

                    if max_qb_dst_conflict < 100:

                        if (
                            None in conflict_flags
                            or conflict_count > max_conflicts
                        ):
                            st.error(
                                "QB/DST conflict verification failed. "
                                "No lineups will be exported."
                            )
                            st.stop()

                    st.success(
                        f"Generated {len(lineups)} unique lineups. "
                        "All exposure requirements satisfied."
                    )

                    if None in conflict_flags:
                        st.warning(
                            "Some QB/DST matchups could not be verified."
                        )
                    else:
                        st.info(
                            f"Opposing QB/DST combinations: "
                            f"{conflict_count}/{lineup_count} "
                            f"({conflict_count / lineup_count * 100:.0f}%). "
                            f"Maximum allowed: {max_conflicts}."
                        )

                    # Verify offensive stack bring-backs.
                    bringback_flags = []
                    total_stacks = 0
                    successful_stacks = 0
                    unknown_stacks = 0

                    for lineup in lineups:

                        offense = [
                            p for p in lineup
                            if p["position"] != "DST"
                        ]

                        offensive_teams = {}

                        for p in offense:
                            team = p["team"]

                            offensive_teams[team] = (
                                offensive_teams.get(team, 0) + 1
                            )

                        lineup_stacks = 0
                        lineup_successes = 0
                        lineup_unknown = 0

                        for team, size in offensive_teams.items():

                            if size < bringback_stack_size:
                                continue

                            lineup_stacks += 1

                            team_player = next(
                                p for p in offense
                                if p["team"] == team
                            )

                            opponent = get_opponent(
                                team,
                                team_player.get("game_info", "")
                            )

                            if opponent is None:
                                lineup_unknown += 1
                            elif offensive_teams.get(opponent, 0) > 0:
                                lineup_successes += 1

                        total_stacks += lineup_stacks
                        successful_stacks += lineup_successes
                        unknown_stacks += lineup_unknown

                        if lineup_unknown > 0:
                            bringback_flags.append("Unknown")
                        elif lineup_stacks == 0:
                            bringback_flags.append("N/A")
                        else:
                            bringback_flags.append(
                                f"{lineup_successes}/{lineup_stacks}"
                            )

                    actual_compliance = (
                        100 * successful_stacks / total_stacks
                        if total_stacks > 0
                        else 100.0
                    )

                    if bringback_compliance > 0:

                        if (
                            unknown_stacks > 0
                            or 100 * successful_stacks
                            < bringback_compliance * total_stacks
                        ):
                            st.error(
                                "Bring-back verification failed. "
                                "No lineups will be exported."
                            )
                            st.stop()

                    if unknown_stacks > 0:
                        st.warning(
                            "Some bring-back matchups "
                            "could not be verified."
                        )

                    elif total_stacks == 0:
                        st.info(
                            "No offensive stacks reached "
                            "the selected stack size."
                        )

                    else:
                        st.info(
                            f"Offensive stack bring-backs: "
                            f"{successful_stacks}/{total_stacks} "
                            f"({actual_compliance:.1f}%). "
                            f"Minimum required: "
                            f"{bringback_compliance}%."
                        )

                    export_rows = []
                    summary = []


                    for num, lineup in enumerate(lineups, 1):
                        total_salary = sum(
                            int(p["salary"]) for p in lineup
                        )
                        total_proj = sum(
                            float(p["projection"]) for p in lineup
                        )
                        total_ceil = sum(
                            float(p["ceiling"]) for p in lineup
                        )

                        conflict = conflict_flags[num - 1]

                        summary.append({
                            "Lineup": num,
                            "Salary": total_salary,
                            "Projection": round(total_proj, 2),
                            "Ceiling": round(total_ceil, 2),
                            "Bring-backs": bringback_flags[num - 1],
                            "Opposing QB/DST": (
                                "Unknown" if conflict is None
                                else "Yes" if conflict
                                else "No"
                            )
                        })

                        for p in lineup:
                            export_rows.append({
                                "Lineup": num,
                                "Roster Position": p["roster_slot"],
                                "Name": p["name"],
                                "ID": p.get("id", ""),
                                "Position": p["position"],
                                "Team": p["team"],
                                "Salary": p["salary"],
                                "Projection": p["projection"]
                            })

                    st.subheader("Lineup summary")
                    st.dataframe(
                        pd.DataFrame(summary),
                        use_container_width=True,
                        hide_index=True
                    )

                    exposure_rows = []

                    for i, v in exposures.items():
                        player = player_pool.iloc[i]

                        minimum = float(player["min_exposure"])
                        maximum = min(
                            float(player["max_exposure"]),
                            max_exposure
                        )

                        actual = v / lineup_count * 100

                        if v > 0 or minimum > 0 or float(player["max_exposure"]) < 100:
                            exposure_rows.append({
                                "Player": player["name"],
                                "Position": player["position"],
                                "Team": player["team"],
                                "Lineups": v,
                                "Min %": minimum,
                                "Max %": maximum,
                                "Exposure %": round(actual, 2),
                                "Status": "PASS" if (
                                    math.ceil(lineup_count * minimum / 100)
                                    <= v <=
                                    math.floor(lineup_count * maximum / 100)
                                ) else "FAIL"
                            })

                    exp_df = pd.DataFrame(exposure_rows).sort_values(
                        "Exposure %",
                        ascending=False
                    )

                    st.subheader("Player exposures")
                    st.dataframe(
                        exp_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Download lineup CSV",
                        pd.DataFrame(export_rows).to_csv(index=False),
                        file_name="nfl_dk_gpp_lineups.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                    st.download_button(
                        "Download exposure report",
                        exp_df.to_csv(index=False),
                        file_name="nfl_player_exposures.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
    except Exception as e:
        st.error(f"Could not process this file: {e}")
else:
    st.subheader("CSV format")
    st.write("Minimum columns: `name, position, team, salary`. For useful original projections, include season_fp_avg and last4_fp_avg. Usage features such as snap_share, target_share, carries_pg, targets_pg, and red_zone_touches_pg improve the role adjustment.")
    sample = pd.DataFrame([
        ["Example QB","QB","BUF",7200,21.5,23.0,0.98,0.0,0,0,1.2,48,0,34],
        ["Example RB","RB","BUF",6500,15.0,17.0,0.82,0.04,15,2,2.1,48,0,22],
        ["Example WR","WR","BUF",6100,13.0,15.0,0.91,0.25,0,8,1.0,48,0,25],
        ["Example TE","TE","BUF",4200,8.0,9.0,0.78,0.18,0,5,0.8,48,0,12],
        ["Example DST","DST","BUF",3000,6.0,7.0,0,0,0,0,0,48,0,8],
    ], columns=["name","position","team","salary","season_fp_avg","last4_fp_avg","snap_share","target_share","carries_pg","targets_pg","red_zone_touches_pg","game_total","spread","projected_ownership"])
    st.dataframe(sample, use_container_width=True, hide_index=True)
    st.download_button("Download sample CSV", sample.to_csv(index=False), "sample_nfl_players.csv", "text/csv")

st.divider()
st.caption("Model status: prototype only. Projections are transparent heuristic estimates, not validated forecasts. Validate against historical slates before risking entry fees.")
