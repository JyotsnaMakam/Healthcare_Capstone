from pathlib import Path
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def bce_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(probs, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def confusion_metrics(y_true: np.ndarray, probs: np.ndarray, tau: float) -> dict[str, float]:
    pred = (probs >= tau).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": tpr,
        "fpr": fpr,
        "f1": f1,
    }


def train_logreg(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    epochs: int = 500,
    checkpoints: tuple[int, ...] = (0, 50, 100, 200, 500),
) -> tuple[np.ndarray, float, dict[int, float]]:
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=float)
    b = 0.0
    losses: dict[int, float] = {}

    for step in range(epochs + 1):
        probs = sigmoid(X @ w + b)
        if step in checkpoints:
            losses[step] = bce_loss(y, probs)
        if step == epochs:
            break
        err = probs - y
        grad_w = (X.T @ err) / n_samples
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b

    return w, b, losses


def knn_f1_score(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, k: int
) -> float:
    # Pairwise Euclidean distances using NumPy broadcasting
    diffs = X_val[:, None, :] - X_train[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    nn_idx = np.argsort(dists, axis=1)[:, :k]
    nn_labels = y_train[nn_idx]
    preds = (np.mean(nn_labels, axis=1) >= 0.5).astype(int)

    tp = int(np.sum((preds == 1) & (y_val == 1)))
    fp = int(np.sum((preds == 1) & (y_val == 0)))
    fn = int(np.sum((preds == 0) & (y_val == 1)))
    denom = 2 * tp + fp + fn
    return float((2.0 * tp) / denom) if denom > 0 else 0.0


def main() -> None:
    data_path = Path("data/records.csv")
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    # Load columns 1..9: X1..X7 (0..6), no_show (7), care_plan_cost_inr_thousands (8)
    num = np.loadtxt(
        data_path,
        delimiter=",",
        skiprows=1,
        usecols=(1, 2, 3, 4, 5, 6, 7, 8, 9),
    )
    feature_names = ["X1", "X2", "X3", "X4", "X5", "X6", "X7"]
    X_all = num[:, :7]
    y_all = num[:, 7].astype(int)

    # Deterministic per-class floor(7/10) split in file order
    train_idx_parts = []
    test_idx_parts = []
    for cls in np.unique(y_all):
        cls_indices = np.flatnonzero(y_all == cls)
        cut = int(np.floor(0.7 * len(cls_indices)))
        train_idx_parts.append(cls_indices[:cut])
        test_idx_parts.append(cls_indices[cut:])

    train_idx = np.sort(np.concatenate(train_idx_parts))
    test_idx = np.sort(np.concatenate(test_idx_parts))

    X_train_raw, y_train = X_all[train_idx], y_all[train_idx]
    X_test_raw, y_test = X_all[test_idx], y_all[test_idx]

    # Standardise using training statistics only (sample SD, ddof=1)
    mean_tr = np.mean(X_train_raw, axis=0)
    sd_tr = np.std(X_train_raw, axis=0, ddof=1)
    sd_safe = np.where(sd_tr == 0, 1.0, sd_tr)

    X_train = (X_train_raw - mean_tr) / sd_safe
    X_test = (X_test_raw - mean_tr) / sd_safe

    # Logistic regression from scratch
    w, b, losses = train_logreg(X_train, y_train, lr=0.1, epochs=500)
    test_probs = sigmoid(X_test @ w + b)
    test_bce = bce_loss(y_test, test_probs)

    # Learning rate effect after 200 updates
    lr_200_losses = {}
    for lr_val in (0.01, 0.1, 0.5):
        _, _, lr_hist = train_logreg(
            X_train, y_train, lr=lr_val, epochs=200, checkpoints=(200,)
        )
        lr_200_losses[lr_val] = lr_hist[200]

    # Odds ratios per predictor
    odds_ratios = np.exp(w)

    # Evaluation at thresholds 0.5 and 0.3
    m_05 = confusion_metrics(y_test, test_probs, 0.5)
    m_03 = confusion_metrics(y_test, test_probs, 0.3)

    # 9-row threshold sweep CSV: tau,tp,fp,tn,fn,tpr,fpr
    taus = np.linspace(0.1, 0.9, 9)
    sweep_lines = ["tau,tp,fp,tn,fn,tpr,fpr"]
    for tau in taus:
        cm = confusion_metrics(y_test, test_probs, float(tau))
        sweep_lines.append(
            f"{tau:.2f},{cm['tp']},{cm['fp']},{cm['tn']},{cm['fn']},{cm['tpr']:.4f},{cm['fpr']:.4f}"
        )
    (out_dir / "part2_threshold_sweep.csv").write_text(
        "\n".join(sweep_lines) + "\n", encoding="utf-8"
    )

    # Pinned 5-fold cross-validation for KNN using F1 score
    n_train = X_train.shape[0]
    fold_ids = np.arange(n_train) % 5
    k_candidates = [3, 5, 7, 9, 11]
    cv_f1_by_k: dict[int, float] = {}

    for k in k_candidates:
        fold_scores = []
        for f in range(5):
            val_mask = fold_ids == f
            tr_mask = ~val_mask
            score = knn_f1_score(
                X_train[tr_mask], y_train[tr_mask], X_train[val_mask], y_train[val_mask], k
            )
            fold_scores.append(score)
        cv_f1_by_k[k] = float(np.mean(fold_scores))

    best_k = max(k_candidates, key=lambda k_val: (cv_f1_by_k[k_val], -k_val))
    best_knn_test_f1 = knn_f1_score(X_train, y_train, X_test, y_test, best_k)

    # Cost-based threshold chosen on training rows by minimising total INR cost
    # False positive (unnecessary outreach) = INR 50; False negative (missed no-show) = INR 400
    cost_fp = 50.0
    cost_fn = 400.0
    train_probs = sigmoid(X_train @ w + b)
    candidate_taus = np.linspace(0.05, 0.95, 91)

    best_tau = 0.5
    best_train_cost = float("inf")
    for tau in candidate_taus:
        cm_tr = confusion_metrics(y_train, train_probs, float(tau))
        total_cost_tr = cost_fp * cm_tr["fp"] + cost_fn * cm_tr["fn"]
        if total_cost_tr < best_train_cost:
            best_train_cost = total_cost_tr
            best_tau = float(tau)

    cm_test_opt = confusion_metrics(y_test, test_probs, best_tau)
    test_cost_opt = cost_fp * cm_test_opt["fp"] + cost_fn * cm_test_opt["fn"]
    cm_test_05 = confusion_metrics(y_test, test_probs, 0.5)
    test_cost_05 = cost_fp * cm_test_05["fp"] + cost_fn * cm_test_05["fn"]

    out_lines = [
        f"train_size={len(train_idx)}",
        f"test_size={len(test_idx)}",
        f"logreg_loss_epoch_0={losses[0]:.4f}",
        f"logreg_loss_epoch_50={losses[50]:.4f}",
        f"logreg_loss_epoch_100={losses[100]:.4f}",
        f"logreg_loss_epoch_200={losses[200]:.4f}",
        f"logreg_loss_epoch_500={losses[500]:.4f}",
        f"logreg_bias={b:.4f}",
        "logreg_weights=" + ",".join(f"{v:.4f}" for v in w),
        f"logreg_test_bce={test_bce:.4f}",
        f"lr_0.01_loss_200={lr_200_losses[0.01]:.4f}",
        f"lr_0.1_loss_200={lr_200_losses[0.1]:.4f}",
        f"lr_0.5_loss_200={lr_200_losses[0.5]:.4f}",
    ]
    for name, or_val in zip(feature_names, odds_ratios):
        out_lines.append(f"odds_ratio_{name}={or_val:.4f}")

    out_lines.extend([
        f"tau_0.5_tp={m_05['tp']}",
        f"tau_0.5_fp={m_05['fp']}",
        f"tau_0.5_tn={m_05['tn']}",
        f"tau_0.5_fn={m_05['fn']}",
        f"tau_0.5_tpr={m_05['tpr']:.4f}",
        f"tau_0.5_fpr={m_05['fpr']:.4f}",
        f"tau_0.3_tp={m_03['tp']}",
        f"tau_0.3_fp={m_03['fp']}",
        f"tau_0.3_tn={m_03['tn']}",
        f"tau_0.3_fn={m_03['fn']}",
        f"tau_0.3_tpr={m_03['tpr']:.4f}",
        f"tau_0.3_fpr={m_03['fpr']:.4f}",
        "knn_cv_f1_by_k=" + ",".join(f"{k}:{cv_f1_by_k[k]:.4f}" for k in k_candidates),
        f"knn_best_k={best_k}",
        f"knn_best_cv_f1={cv_f1_by_k[best_k]:.4f}",
        f"knn_test_f1={best_knn_test_f1:.4f}",
        f"cost_opt_tau={best_tau:.4f}",
        f"cost_opt_train_inr={best_train_cost:.2f}",
        f"cost_opt_test_inr={test_cost_opt:.2f}",
        f"cost_tau_0.5_test_inr={test_cost_05:.2f}",
    ])

    (out_dir / "part2_results.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print("Part 2 complete. Wrote outputs/part2_results.txt and outputs/part2_threshold_sweep.csv")


if __name__ == "__main__":
    main()