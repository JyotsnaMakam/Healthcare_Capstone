from pathlib import Path
import numpy as np


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)))


def binary_gini(p: float) -> float:
    return float(1.0 - (p ** 2 + (1.0 - p) ** 2))


def split_gains(x_bin: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    n = y.shape[0]
    p_root = float(np.mean(y))
    h_root = binary_entropy(p_root)
    g_root = binary_gini(p_root)

    left_mask = x_bin == 1
    right_mask = x_bin == 0
    n_l = int(np.sum(left_mask))
    n_r = int(np.sum(right_mask))
    if n_l == 0 or n_r == 0:
        return 0.0, 0.0

    p_l = float(np.mean(y[left_mask]))
    p_r = float(np.mean(y[right_mask]))

    h_after = (n_l / n) * binary_entropy(p_l) + (n_r / n) * binary_entropy(p_r)
    g_after = (n_l / n) * binary_gini(p_l) + (n_r / n) * binary_gini(p_r)

    return float(h_root - h_after), float(g_root - g_after)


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
    X_all = num[:, :7]
    y_all = num[:, 7].astype(int)

    # Root entropy & Gini impurity
    p_root = float(np.mean(y_all))
    root_entropy = binary_entropy(p_root)
    root_gini = binary_gini(p_root)

    # Candidate binary splits (using X6, X7 directly and median splits for X1..X5)
    split_specs: list[tuple[str, np.ndarray]] = []
    feat_names = ["X1", "X2", "X3", "X4", "X5", "X6", "X7"]
    for idx, name in enumerate(feat_names):
        col = X_all[:, idx]
        uniq = np.unique(col)
        if len(uniq) == 2 and set(uniq.tolist()).issubset({0.0, 1.0}):
            split_specs.append((f"{name}==1", (col == 1.0).astype(int)))
        else:
            med = float(np.median(col))
            split_specs.append((f"{name}>={med:.2f}", (col >= med).astype(int)))

    best_ig_split = ""
    best_ig = -1.0
    best_gini_split = ""
    best_gini_gain = -1.0

    for label, x_bin in split_specs:
        ig, gg = split_gains(x_bin, y_all)
        if ig > best_ig:
            best_ig = ig
            best_ig_split = label
        if gg > best_gini_gain:
            best_gini_gain = gg
            best_gini_split = label

    # Five simple binary classifiers (stump-like rules on first 5 rows as illustrative slice)
    sample_x = X_all[:5]
    sample_y = y_all[:5]
    m1 = (sample_x[:, 1] >= np.median(X_all[:, 1])).astype(int)  # missed visits
    m2 = (sample_x[:, 2] >= np.median(X_all[:, 2])).astype(int)  # copay burden
    m3 = (sample_x[:, 4] < np.median(X_all[:, 4])).astype(int)   # lower adherence
    m4 = (sample_x[:, 5] == 1.0).astype(int)                     # chronic condition
    m5 = (sample_x[:, 6] == 0.0).astype(int)                     # uninsured
    votes_mat = np.column_stack([m1, m2, m3, m4, m5])
    majority_vote = (np.sum(votes_mat, axis=1) >= 3).astype(int)

    vote_lines = ["sample_idx,model_1,model_2,model_3,model_4,model_5,majority_vote,actual_y"]
    for i in range(sample_x.shape[0]):
        vote_lines.append(
            f"{i},{m1[i]},{m2[i]},{m3[i]},{m4[i]},{m5[i]},{majority_vote[i]},{sample_y[i]}"
        )
    (out_dir / "part4_voting.csv").write_text("\n".join(vote_lines) + "\n", encoding="utf-8")

    # AdaBoost: 2 rounds on an 8-point reference table (uniform initial weights = 1/8)
    # y_ada in {-1, +1}, h_x in {-1, +1}
    y_ada = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=float)
    w_ada = np.full(8, 1.0 / 8.0, dtype=float)

    # Round 1 predictions (1 error at index 3 -> err = 1/8)
    h1 = np.array([1, 1, 1, -1, -1, -1, -1, -1], dtype=float)
    err1 = float(np.sum(w_ada[h1 != y_ada]))
    alpha1 = float(0.5 * np.log((1.0 - err1) / max(err1, 1e-12)))
    w_ada = w_ada * np.exp(-alpha1 * y_ada * h1)
    w_ada = w_ada / np.sum(w_ada)

    # Round 2 predictions (1 error at index 6 -> err = w_ada[6])
    h2 = np.array([1, 1, 1, 1, -1, -1, 1, -1], dtype=float)
    err2 = float(np.sum(w_ada[h2 != y_ada]))
    alpha2 = float(0.5 * np.log((1.0 - err2) / max(err2, 1e-12)))
    w_ada = w_ada * np.exp(-alpha2 * y_ada * h2)
    w_ada = w_ada / np.sum(w_ada)

    # Out-of-bag share for bootstrap sample of size 560: (1 - 1/560)^560
    oob_share = float((1.0 - 1.0 / 560.0) ** 560)

    # 7-layer neural network parameter sizing (CNN scan + sequence/dense layers)
    # (layer_name, output_shape_desc, params_count)
    layers_7 = [
        ("conv1_28x28_16f_3x3", "(16,26,26)", 16 * (1 * 3 * 3) + 16),
        ("pool1_2x2", "(16,13,13)", 0),
        ("conv2_32f_3x3", "(32,11,11)", 32 * (16 * 3 * 3) + 32),
        ("pool2_2x2", "(32,5,5)", 0),
        ("lstm_seq_64", "(64,)", 4 * 64 * (32 + 64 + 1)),
        ("dense1_32", "(32,)", 32 * 64 + 32),
        ("out_binary_1", "(1,)", 1 * 32 + 1),
    ]
    total_params = sum(p for _, _, p in layers_7)

    net_lines = ["layer_index,layer_name,output_shape,param_count"]
    for idx_l, (lname, oshape, pcount) in enumerate(layers_7, start=1):
        net_lines.append(f"{idx_l},{lname},{oshape},{pcount}")
    (out_dir / "part4_network_sizing.csv").write_text(
        "\n".join(net_lines) + "\n", encoding="utf-8"
    )

    out_lines = [
        f"root_entropy={root_entropy:.4f}",
        f"root_gini={root_gini:.4f}",
        f"best_ig_split={best_ig_split}",
        f"best_info_gain={best_ig:.4f}",
        f"best_gini_split={best_gini_split}",
        f"best_gini_gain={best_gini_gain:.4f}",
        f"voting_majority_accuracy_sample5={float(np.mean(majority_vote == sample_y)):.4f}",
        f"adaboost_r1_error={err1:.4f}",
        f"adaboost_r1_alpha={alpha1:.4f}",
        f"adaboost_r2_error={err2:.4f}",
        f"adaboost_r2_alpha={alpha2:.4f}",
        "adaboost_final_weights=" + ",".join(f"{v:.4f}" for v in w_ada),
        f"oob_share_560={oob_share:.4f}",
        f"nn_layer_count={len(layers_7)}",
        f"nn_total_params={total_params}",
    ]
    (out_dir / "part4_results.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(
        "Part 4 complete. Wrote outputs/part4_results.txt, "
        "outputs/part4_voting.csv, and outputs/part4_network_sizing.csv"
    )


if __name__ == "__main__":
    main()