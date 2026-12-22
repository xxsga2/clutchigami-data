# Player-file builders (copies)

`build_players.py`, `build_minutes.py`, `build_scores.py` and `build_careers.py` are byte-identical copies of the site repo's
`scripts/` files (xxsga2/clutchigami-main-1-rel, commit and SHA-256 in `SOURCE.json`). The daily workflow runs
the first three on the Kaggle download it already makes, for the live season only (`--only 26`), and
`publish_if_changed.py` copies the four outputs into `players/` when their content changed.

Never edit the copies here. Change the site repo's originals (the play hash `fnv` must stay equal to the site's
`textHash`), then copy them over and update `SOURCE.json`; the site repo's `scripts/check_data_builders.py`
fails while the two differ. Faces (`faces/`), completed seasons and
`careers.json.gz` (`build_careers.py`) are rebuilt by hand, not here.
