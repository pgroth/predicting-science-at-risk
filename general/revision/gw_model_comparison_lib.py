"""Best Table 3 model (LightGBM, TF-IDF + metadata incl. agency, Optuna params) as a reusable function."""
import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from common import FINANCIAL, KEYWORD, ColumnT, cat_encoder, num_preprocessor


def lgb_text_meta_scores(tr, te, best):
    num = FINANCIAL + KEYWORD
    meta = ColumnT(num_preprocessor(num) + [cat_encoder(["org_state", "agency"])])
    tf = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    Xtr = np.hstack([tf.fit_transform(tr.all_text).toarray(), meta.fit_transform(tr)]).astype(np.float32)
    Xte = np.hstack([tf.transform(te.all_text).toarray(), meta.transform(te)]).astype(np.float32)
    p = best["LightGBM"]["text tf idf + all meta"]
    clf = lgb.LGBMClassifier(**{k: p[k] for k in ["num_leaves", "max_depth", "learning_rate", "n_estimators",
                                                    "min_child_samples", "subsample", "colsample_bytree",
                                                    "reg_alpha", "reg_lambda"]},
                             class_weight="balanced", random_state=42, n_jobs=8, verbose=-1)
    return clf.fit(Xtr, tr.target_adverse.values).predict_proba(Xte)[:, 1]
