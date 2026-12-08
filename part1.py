from pathlib import Path
import numpy as np


def main() -> None:
    data_path = Path("data/records.csv")
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    # Skip column 0 ('H0001', etc.) and load columns 1..9:
    # 0: X1 (months_registered)
    # 1: X2 (missed_visit_count_12m)
    # 2: X3 (copay_burden_ratio)
    # 3: X4 (avg_bill_inr_thousands)
    # 4: X5 (adherence_score)
    # 5: X6 (chronic_condition_flag)
    # 6: X7 (insured_flag)
    # 7: no_show
    # 8: care_plan_cost_inr_thousands
    num = np.loadtxt(
        data_path,
        delimiter=",",
        skiprows=1,
        usecols=(1, 2, 3, 4, 5, 6, 7, 8, 9),
    )
    x1 = num[:, 0]
    x2 = num[:, 1]
    x3 = num[:, 2]
    x4 = num[:, 3]
    x5 = num[:, 4]
    x6 = num[:, 5]
    x7 = num[:, 6]
    y = num[:, 8]

    n = y.shape[0]
    mean_y = float(np.mean(y))
    sd_y = float(np.std(y, ddof=1))
    se_y = sd_y / np.sqrt(n)
    ci95_low = float(mean_y - 1.959963984540054 * se_y)
    ci95_high = float(mean_y + 1.959963984540054 * se_y)

    # Z-test against reference benchmark (8.0 in thousands = INR 8,000)
    mu0 = 8.0
    z_stat = float((mean_y - mu0) / se_y)

    # Required sample size for margin of error E = 0.25 at z = 1.96
    moe = 0.25
    req_n = int(np.ceil(((1.959963984540054 * sd_y) / moe) ** 2))

    # Simple linear regression y ~ a + b * x4 (closed-form OLS)
    x4_mean = float(np.mean(x4))
    y_mean = mean_y
    b_ols = float(np.sum((x4 - x4_mean) * (y - y_mean)) / np.sum((x4 - x4_mean) ** 2))
    a_ols = float(y_mean - b_ols * x4_mean)

    # Gradient descent on standardized x4 for stable convergence, mapped back
    x4_sd = float(np.std(x4, ddof=1))
    x4_std = (x4 - x4_mean) / x4_sd
    w_s = 0.0
    b_s = y_mean
    lr = 0.05
    for _ in range(1000):
        pred_s = b_s + w_s * x4_std
        err_s = pred_s - y
        grad_b = float(np.mean(err_s))
        grad_w = float(np.mean(err_s * x4_std))
        b_s -= lr * grad_b
        w_s -= lr * grad_w

    b_gd = float(w_s / x4_sd)
    a_gd = float(b_s - b_gd * x4_mean)
    slope_gap = float(abs(b_ols - b_gd))

    # Funnel check & log-log regression on positive values
    pred_ols = a_ols + b_ols * x4
    resid_ols = y - pred_ols
    mask_pos = (x4 > 0) & (y > 0)
    log_x4 = np.log(x4[mask_pos])
    log_y = np.log(y[mask_pos])
    lx_mean = float(np.mean(log_x4))
    ly_mean = float(np.mean(log_y))
    b_loglog = float(np.sum((log_x4 - lx_mean) * (log_y - ly_mean)) / np.sum((log_x4 - lx_mean) ** 2))
    a_loglog = float(ly_mean - b_loglog * lx_mean)

    # Multiple regression using X1..X7 with intercept
    X_multi = np.column_stack([np.ones(n), x1, x2, x3, x4, x5, x6, x7])
    beta_multi, _, _, _ = np.linalg.lstsq(X_multi, y, rcond=None)

    lines = [
        f"n={n}",
        f"mean_y={mean_y:.4f}",
        f"sd_y={sd_y:.4f}",
        f"se_y={se_y:.4f}",
        f"ci95_low={ci95_low:.4f}",
        f"ci95_high={ci95_high:.4f}",
        f"z_stat={z_stat:.4f}",
        f"required_sample_size_moe_0_25={req_n}",
        f"ols_intercept={a_ols:.4f}",
        f"ols_slope={b_ols:.4f}",
        f"gd_intercept={a_gd:.4f}",
        f"gd_slope={b_gd:.4f}",
        f"slope_gap={slope_gap:.6f}",
        f"resid_std={float(np.std(resid_ols, ddof=1)):.4f}",
        f"loglog_intercept={a_loglog:.4f}",
        f"loglog_slope={b_loglog:.4f}",
        "multi_beta=" + ",".join(f"{v:.4f}" for v in beta_multi),
    ]
    (out_dir / "part1_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Part 1 complete. Wrote outputs/part1_results.txt")


if __name__ == "__main__":
    main()