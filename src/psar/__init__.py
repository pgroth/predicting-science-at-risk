"""Shared code for the predicting-science-at-risk analyses.

Modules
-------
paths       repository paths (ROOT, GW_DATA, DRP_DATA, GENERAL_DATA, CONFIG, RESULTS, FIGURES, results_dir)
text        normalize_title, topicalize_title, US_STATES, MONTHS, name masking helpers
keywords    keyword-risk features (add_flagged_column_vectorized) + documented known bugs
gw          Grant Witness loading (load_gw, load_gw_all), feature groups, preprocessing
drp         Data Rescue Project loading (load_drp), feature groups, preprocessing
models      tfidf / lr factories, make_model, stored Optuna params, CPU Optuna objectives
evaluation  metrics, identity baselines, bootstrap CIs, linear SHAP shares, per-group metrics, grouped CV
io          save_table / load_table (results/<study>/<name>.csv)
plotting    set_style / savefig (results/figures/<name>.png)
"""
__version__ = "1.0.0"

import warnings as _warnings

# joblib/loky emits "A worker stopped while some jobs were given to the executor" when the machine is
# under memory pressure. The results are unaffected, and the message embeds the absolute venv path, so we
# silence it for every notebook that imports psar.
_warnings.filterwarnings("ignore", message="A worker stopped while some jobs were given to the executor")
