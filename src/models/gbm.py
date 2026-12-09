"""Phase 2: LightGBM ERM baseline wrapper."""

import lightgbm as lgb


def build_lgbm_classifier(seed: int = 42) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
