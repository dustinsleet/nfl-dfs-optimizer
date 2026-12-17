# NFL DraftKings GPP Optimizer — MVP

## What this is
A mobile-friendly Streamlit prototype for DraftKings NFL Classic contests. It accepts a player-pool CSV, calculates transparent baseline projections from historical fantasy points and usage indicators, and builds lineups using Google OR-Tools.

## Important limitations
- This is a prototype, not a proven profitable model.
- It does not scrape DraftKings or retrieve live NFL data.
- Projections are heuristic until we add validated play-by-play / player-game data and backtesting.
- The CSV export is a review/export format, not guaranteed to be DraftKings upload-ready. DraftKings upload files may require exact contest-specific player IDs and roster-position formatting.
- Current roster rules are DraftKings NFL Classic: QB, 2 RB, 3 WR, TE, FLEX, DST; $50,000 default cap.
- Showdown is not implemented.

## Run locally or deploy
1. Create a Replit account on your phone.
2. Create a Python app.
3. Upload `app.py` and `requirements.txt`.
4. Set the run command to `streamlit run app.py --server.port 8080 --server.address 0.0.0.0`.
5. Replit will install requirements and provide a hosted URL.
6. Open that URL in Safari and use Share → Add to Home Screen.

Alternative: deploy from a GitHub repository to Streamlit Community Cloud.

## CSV input
Required:
- `name`
- `position` (QB/RB/WR/TE/DST)
- `team`
- `salary`

Recommended historical/usage inputs:
- `season_fp_avg`
- `last4_fp_avg` (or `last8_fp_avg`)
- `snap_share` (0–1 or 0–100)
- `target_share` (0–1 or 0–100)
- `carries_pg`
- `targets_pg`
- `red_zone_touches_pg`
- `ceiling_fp`
- `projected_ownership`
- `injury_status` (players marked out/inactive/IR/suspended are excluded)

Optional:
- `id` (DraftKings player ID)
- `opponent`
- `game_total`
- `spread`

## Next development milestones
1. Confirm Classic vs Showdown and the precise contest type/slate workflow.
2. Add reliable NFL data ingestion (licensed API or maintained public data source).
3. Build historical player-game feature pipeline and position-specific projections.
4. Backtest out-of-sample on prior slates, measuring MAE/RMSE and calibration.
5. Add ceiling/ownership distributions, stack/bring-back controls, exposure caps, and lineup portfolio diversification.
6. Generate DraftKings-compatible upload files using contest-specific player IDs and test them before live use.
7. Add scheduled refreshes and late-news updates.
