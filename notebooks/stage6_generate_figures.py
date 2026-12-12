"""Generate 8 high-resolution Vietnamese academic figures for the final project report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "report_figures"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#899db2"
plt.rcParams["axes.linewidth"] = 0.8

NAVY = "#182e45"
BLUE = "#285f91"
TEAL = "#1f7a8c"
AMBER = "#d97706"
CORAL = "#c2410c"
SLATE = "#64748b"
LIGHT_BG = "#f1f5f9"


def fig1_1_pipeline_overview() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.8), facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    ax.text(
        2, 44.5,
        "Hình 1.1 · Quy trình thực nghiệm 5 bước (TweetEval – Sentiment)",
        fontsize=13, fontweight="bold", color=NAVY,
    )

    def draw_box(x, y, w, h, title, body, fc="#eef4fa", ec=BLUE, title_color=NAVY):
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h / 2 - 1.5, body, ha="center", va="center", fontsize=8.0, color="#243b53", linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.6", color=SLATE, lw=1.4),
        )

    # Top row: Bước 1 -> Bước 2 -> Bước 3
    draw_box(2, 26, 26, 13, "1. Khám phá dữ liệu", "TweetEval Sentiment\n59.899 tweet (3 nhãn)\n0 mẫu trùng xuyên split", "#eef4fa", BLUE)
    arrow(28.8, 32.5, 34.2, 32.5)
    draw_box(35, 26, 28, 13, "2. Làm sạch & Chuẩn hóa", "Chuẩn hóa @user, http\nLoại 33 mẫu trùng/mâu thuẫn\nTrain: 45.582 | Val: 2.000 | Test: 12.284", "#eef4fa", BLUE)
    arrow(63.8, 32.5, 69.2, 32.5)
    draw_box(70, 26, 28, 13, "3. Đánh giá mô hình cơ sở", "ML (TF-IDF): MNB, LR, SVM\nTransformer đóng băng + Linear Probe\n(BERT, RoBERTa Base, RoBERTa-2022)", "#e6f4f1", TEAL)

    # Down arrow from Bước 3 to Bước 4
    arrow(84, 25.2, 84, 18.8)

    # Bottom row: Bước 5 <- Bước 4
    draw_box(50, 4, 48, 14, "4. Tinh chỉnh, Tối ưu 3 tầng & Chọn mô hình", "ML 3-Fold CV (class_weight='balanced')  |  Transformer 3-Fold CV\nTối ưu nâng cao: Focal/Weighted Loss + Soft-Voting + Threshold Tuning\nĐánh giá Test chính thức (12.284) & Chọn mô hình theo Macro F1 + Latency", "#fef3c7", AMBER)
    arrow(49.2, 11, 43.8, 11)
    draw_box(2, 4, 41, 14, "5. Ứng dụng web MVP & Kiểm thử thực tế", "Web App Streamlit (Twitter-RoBERTa Base)\nChạy thử ngoài benchmark: SetFit TSE (200) & DataHive (24)\nPhân tích lỗi thực tế & Độ trễ CPU", "#f1f5f9", NAVY)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_1_pipeline_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_3_cv_search_trials() -> None:
    df = pd.read_csv(ROOT / "results/04_model_selection_cv/search_trials.csv")
    models = ["bert", "twitter_roberta", "twitter_roberta_2022"]
    labels = ["BERT Base Uncased", "Twitter-RoBERTa Base", "Twitter-RoBERTa 2022-154M"]
    colors = [SLATE, BLUE, TEAL]
    cfgs = ["cfg_1", "cfg_2", "cfg_3", "cfg_4"]
    cfg_labels = [
        "cfg_1\n(lr=2e-5, 1 ep)",
        "cfg_2\n(lr=2e-5, 2 ep)",
        "cfg_3 ★\n(lr=3e-5, 2 ep)",
        "cfg_4\n(lr=1e-5, 2 ep)",
    ]

    x = np.arange(len(cfgs))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 4.8), facecolor="white")
    for idx, (mkey, mlabel, color) in enumerate(zip(models, labels, colors)):
        sub = df[df["model_key"] == mkey].set_index("config_id").loc[cfgs]
        bars = ax.bar(
            x + (idx - 1) * width,
            sub["cv_macro_f1"],
            width,
            yerr=sub["cv_macro_f1_std"],
            capsize=3.5,
            label=mlabel,
            color=color,
            alpha=0.92,
            error_kw=dict(ecolor=NAVY, lw=1.0),
        )
        for bar, val in zip(bars, sub["cv_macro_f1"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.006,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=7.5, color=NAVY, rotation=0,
            )

    ax.set_title("Kết quả 3-Fold Stratified CV theo 4 cấu hình siêu tham số (Modal L4)", loc="left", fontsize=12, fontweight="bold", color=NAVY, pad=22)
    ax.set_xticks(x, cfg_labels, fontsize=9)
    ax.set_ylabel("CV Macro F1 (trung bình ± std)", fontsize=9.5, color=NAVY)
    ax.set_ylim(0.685, 0.758)
    ax.grid(axis="y", linewidth=0.6, color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=8.8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_3_cv_search_trials.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_4_stage3_to_stage4_progression() -> None:
    s3 = pd.read_csv(ROOT / "results/03_baselines_frozen/validation_metrics.csv").set_index("model_key")
    s4_cv = pd.read_csv(ROOT / "results/04_model_selection_cv/validation_comparison.csv").set_index("model_key")
    s4_opt = pd.read_csv(ROOT / "results/04_model_selection_opt/overall_summary.csv").set_index("id")

    models = ["bert", "twitter_roberta", "twitter_roberta_2022"]
    model_names = ["BERT Base Uncased", "Twitter-RoBERTa Base", "Twitter-RoBERTa 2022-154M"]

    frozen_vals = [s3.loc[m, "macro_f1"] for m in models]
    cv_val_vals = [s4_cv.loc[m, "stage4_refit_val_macro_f1"] for m in models]
    opt_single_vals = [
        s4_opt.loc["bert__focal_loss", "test_macro_f1_thresh"],
        s4_opt.loc["twitter_roberta__weighted_ce", "test_macro_f1_thresh"],
        s4_opt.loc["twitter_roberta_2022__focal_loss", "test_macro_f1_thresh"],
    ]
    ens_best = float(s4_opt.loc["ensemble_3arch_focal", "test_macro_f1_thresh"])

    x = np.arange(len(models))
    w = 0.24

    fig, ax = plt.subplots(figsize=(10.0, 5.0), facecolor="white")
    series = [
        ("Cơ sở đóng băng + Linear Probe (Val)", frozen_vals, "#94a3b8"),
        ("Tinh chỉnh 3-Fold CV (Val)", cv_val_vals, TEAL),
        ("Tối ưu đơn cuối cùng + Threshold (Test)", opt_single_vals, AMBER),
    ]
    for i, (label, vals, color) in enumerate(series):
        bars = ax.bar(x + (i - 1) * w, vals, w, label=label, color=color, alpha=0.93)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.0025, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, color=NAVY)

    ax.axhline(ens_best, color=CORAL, linestyle="--", linewidth=1.4, label=f"Đỉnh tổ hợp: 3-Arch Focal Ensemble + Threshold (Test: {ens_best:.4f})")
    ax.set_title("Tiến trình hiệu năng Transformer: Cơ sở đóng băng → Tinh chỉnh CV → Tối ưu cuối cùng", loc="left", fontsize=11.5, fontweight="bold", color=NAVY, pad=24)
    ax.set_xticks(x, model_names, fontsize=9.5)
    ax.set_ylabel("Macro F1", fontsize=9.5, color=NAVY)
    ax.set_ylim(0.62, 0.768)
    ax.grid(axis="y", linewidth=0.6, color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=8.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_4_stage3_to_stage4_progression.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_5_threshold_tuning_impact() -> None:
    df = pd.read_csv(ROOT / "results/04_model_selection_opt/method3_threshold_tuning.csv")
    # Select representative rows ordered by test_macro_f1_after
    keep_ids = [
        "ensemble_3arch_focal",
        "twitter_roberta_2022__focal_loss",
        "twitter_roberta__weighted_ce",
        "ensemble_3arch_weighted_ce",
        "twitter_roberta_2022__weighted_ce",
        "twitter_roberta__focal_loss",
        "bert__focal_loss",
        "bert__weighted_ce",
        "ensemble_3arch_cv3_9models",
        "twitter_roberta_2022__cv3_ensemble",
    ]
    sub = df[df["id"].isin(keep_ids)].copy()
    sub = sub.sort_values("test_macro_f1_after", ascending=True)

    y = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(9.8, 5.4), facecolor="white")

    for idx, (_, row) in enumerate(sub.iterrows()):
        before = row["test_macro_f1_before"]
        after = row["test_macro_f1_after"]
        gain = row["test_gain_pts"]
        line_color = BLUE if gain >= 0 else CORAL
        ax.plot([before, after], [idx, idx], color=line_color, lw=2.2, zorder=2)
        ax.scatter(before, idx, color="#94a3b8", s=55, zorder=3, label="Trước Threshold Tuning" if idx == 0 else "")
        ax.scatter(after, idx, color=line_color, s=65, zorder=4, label="Sau Threshold Tuning" if idx == 0 else "")
        sign = "+" if gain >= 0 else ""
        x_text = max(before, after) + 0.0025
        ax.text(x_text, idx, f"{after:.4f} ({sign}{gain:.2f} pts)", va="center", ha="left", fontsize=8.2, color=NAVY)

    pretty_names = {
        "ensemble_3arch_focal": "3-Arch Focal Ensemble",
        "twitter_roberta_2022__focal_loss": "RoBERTa-2022 (Focal)",
        "twitter_roberta__weighted_ce": "RoBERTa-Base (Weighted CE)",
        "ensemble_3arch_weighted_ce": "3-Arch Weighted CE Ensemble",
        "twitter_roberta_2022__weighted_ce": "RoBERTa-2022 (Weighted CE)",
        "twitter_roberta__focal_loss": "RoBERTa-Base (Focal)",
        "bert__focal_loss": "BERT-Base (Focal)",
        "bert__weighted_ce": "BERT-Base (Weighted CE)",
        "ensemble_3arch_cv3_9models": "3-Arch CV3 Ensemble (9 models)",
        "twitter_roberta_2022__cv3_ensemble": "RoBERTa-2022 (CV3)",
    }
    ax.set_yticks(y, [pretty_names.get(i, i) for i in sub["id"]], fontsize=8.8)
    ax.set_xlabel("Test Macro F1", fontsize=9.5, color=NAVY)
    ax.set_title("Tác động của Threshold Tuning trên Test Macro F1 (trước → sau hiệu chỉnh)", loc="left", fontsize=11.5, fontweight="bold", color=NAVY, pad=20)
    ax.set_xlim(0.668, 0.762)
    ax.grid(axis="x", linewidth=0.6, color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    h1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#94a3b8", markersize=7, label="Trước hiệu chỉnh")
    h2 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=7, label="Sau hiệu chỉnh (Tăng)")
    h3 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=CORAL, markersize=7, label="Sau hiệu chỉnh (Giảm nhẹ trên CV3)")
    ax.legend(handles=[h1, h2, h3], loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_5_threshold_tuning_impact.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion(csv_path: Path, true_col: str, pred_col: str, title: str, out_path: Path, is_int_labels: bool) -> None:
    df = pd.read_csv(csv_path)
    if is_int_labels:
        order = [0, 1, 2]
        names = ["Negative", "Neutral", "Positive"]
    else:
        order = ["negative", "neutral", "positive"]
        names = ["Negative", "Neutral", "Positive"]

    cm = np.zeros((3, 3), dtype=int)
    for i, t_val in enumerate(order):
        for j, p_val in enumerate(order):
            cm[i, j] = int(((df[true_col] == t_val) & (df[pred_col] == p_val)).sum())

    row_sums = cm.sum(axis=1, keepdims=True)
    pct = cm / np.maximum(row_sums, 1) * 100.0

    fig, ax = plt.subplots(figsize=(6.2, 5.2), facecolor="white")
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=95)
    ax.set_xticks([0, 1, 2], names, fontsize=9.5)
    ax.set_yticks([0, 1, 2], names, fontsize=9.5)
    ax.set_xlabel("Nhãn dự đoán", fontsize=10, color=NAVY, labelpad=8)
    ax.set_ylabel("Nhãn thực tế", fontsize=10, color=NAVY, labelpad=8)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=NAVY, pad=14)

    for i in range(3):
        for j in range(3):
            txt_color = "white" if pct[i, j] > 50 else NAVY
            ax.text(j, i, f"{cm[i, j]:,}\n({pct[i, j]:.1f}%)", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold" if i == j else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Tỷ lệ theo hàng (%)", fontsize=8.5, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_9_tradeoff_f1_latency_size() -> None:
    lat = pd.read_csv(ROOT / "results/04_model_selection/extension_2022/cpu_latency.csv").set_index("model_key")
    test_l1 = pd.read_csv(ROOT / "results/04_model_selection/extension_2022/test_metrics.csv").set_index("model_key")
    opt = pd.read_csv(ROOT / "results/04_model_selection_opt/overall_summary.csv").set_index("id")

    points = [
        ("Logistic Regression (Tuned)", lat.loc["logreg", "p95_ms"], test_l1.loc["logreg", "macro_f1"], lat.loc["logreg", "model_size_mib"], SLATE, (0.72, 0.628), "left"),
        ("Linear SVM (Tuned)", lat.loc["linear_svm", "p95_ms"], test_l1.loc["linear_svm", "macro_f1"], lat.loc["linear_svm", "model_size_mib"], SLATE, (2.60, 0.594), "left"),
        ("Multinomial NB (Tuned)", lat.loc["mnb", "p95_ms"], test_l1.loc["mnb", "macro_f1"], lat.loc["mnb", "model_size_mib"], SLATE, (2.60, 0.552), "left"),
        ("BERT Base Uncased (Focal + Thresh)", lat.loc["bert", "p95_ms"], opt.loc["bert__focal_loss", "test_macro_f1_thresh"], lat.loc["bert", "model_size_mib"], TEAL, (14.5, 0.654), "center"),
        ("Twitter-RoBERTa Base (Weighted CE + Thresh · MVP)", lat.loc["twitter_roberta", "p95_ms"], opt.loc["twitter_roberta__weighted_ce", "test_macro_f1_thresh"], lat.loc["twitter_roberta", "model_size_mib"], BLUE, (9.0, 0.706), "center"),
        ("Twitter-RoBERTa 2022-154M (Focal + Thresh)", lat.loc["twitter_roberta_2022", "p95_ms"], opt.loc["twitter_roberta_2022__focal_loss", "test_macro_f1_thresh"], lat.loc["twitter_roberta_2022", "model_size_mib"], AMBER, (14.5, 0.758), "center"),
        (
            "3-Arch Focal Ensemble + Thresh (ước tính 3x)",
            lat.loc["bert", "p95_ms"] + lat.loc["twitter_roberta", "p95_ms"] + lat.loc["twitter_roberta_2022", "p95_ms"],
            opt.loc["ensemble_3arch_focal", "test_macro_f1_thresh"],
            lat.loc["bert", "model_size_mib"] + lat.loc["twitter_roberta", "model_size_mib"] + lat.loc["twitter_roberta_2022", "model_size_mib"],
            CORAL,
            (210.0, 0.668),
            "center",
        ),
    ]

    fig, ax = plt.subplots(figsize=(10.8, 5.8), facecolor="white")
    for name, x_ms, y_f1, size_mib, color, text_pos, ha_align in points:
        bubble_area = max(45.0, float(size_mib) * 0.45)
        ax.scatter(x_ms, y_f1, s=bubble_area, color=color, alpha=0.84, edgecolors=NAVY, linewidth=1.0, zorder=3)
        ax.annotate(
            f"{name}\nF1={y_f1:.4f} | p95={x_ms:.1f} ms | {size_mib:.0f} MiB",
            xy=(x_ms, y_f1),
            xytext=text_pos,
            textcoords="data",
            ha=ha_align,
            va="center",
            fontsize=8.0,
            color=NAVY,
            fontweight="bold" if "MVP" in name or "Ensemble" in name else "normal",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.9, shrinkA=2, shrinkB=5),
            zorder=4,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.35, 520)
    ax.set_ylim(0.535, 0.780)
    ax.set_xlabel("Độ trễ CPU p95 (ms, thang log)", fontsize=9.5, color=NAVY)
    ax.set_ylabel("Test Macro F1", fontsize=9.5, color=NAVY)
    ax.set_title("Đánh đổi Hiệu năng (Macro F1) – Độ trễ CPU (ms) – Dung lượng (MiB)", loc="left", fontsize=11.8, fontweight="bold", color=NAVY, pad=16)
    ax.grid(True, which="major", linewidth=0.6, color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_9_tradeoff_f1_latency_size.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_13_three_domains_comparison() -> None:
    tw_all = pd.read_csv(ROOT / "results/04_model_selection/extension_2022/test_metrics.csv").set_index("model_key")
    tw_cls = pd.read_csv(ROOT / "results/04_model_selection/extension_2022/test_by_class.csv")
    tw_cls = tw_cls[tw_cls["model_key"] == "twitter_roberta"].set_index("label")

    tse = pd.read_csv(ROOT / "results/05_practical_demo/tse_200/summary.csv").set_index("reference_label")
    dh = pd.read_csv(ROOT / "results/05_practical_demo/summary.csv").set_index("reference_label")

    cats = ["Tổng thể\n(Accuracy)", "Negative\n(Recall)", "Neutral\n(Recall)", "Positive\n(Recall)"]
    v_tw = [
        tw_all.loc["twitter_roberta", "accuracy"] * 100,
        tw_cls.loc["negative", "recall"] * 100,
        tw_cls.loc["neutral", "recall"] * 100,
        tw_cls.loc["positive", "recall"] * 100,
    ]
    v_tse = [
        tse.loc["overall", "accuracy"] * 100,
        tse.loc["negative", "accuracy"] * 100,
        tse.loc["neutral", "accuracy"] * 100,
        tse.loc["positive", "accuracy"] * 100,
    ]
    v_dh = [
        dh.loc["overall", "accuracy"] * 100,
        dh.loc["negative", "accuracy"] * 100,
        dh.loc["neutral", "accuracy"] * 100,
        dh.loc["positive", "accuracy"] * 100,
    ]

    x = np.arange(len(cats))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.8), facecolor="white")
    for i, (label, vals, color) in enumerate([
        ("TweetEval Test (12.284 mẫu)", v_tw, BLUE),
        ("SetFit TSE (200 mẫu ngoài benchmark)", v_tse, TEAL),
        ("DataHive 2025 (24 mẫu đối chứng)", v_dh, AMBER),
    ]):
        bars = ax.bar(x + (i - 1) * w, vals, w, label=label, color=color, alpha=0.92)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, color=NAVY)

    ax.set_title("Đối chiếu hiệu năng Twitter-RoBERTa Base trên 3 miền dữ liệu kiểm thử", loc="left", fontsize=11.5, fontweight="bold", color=NAVY, pad=22)
    ax.set_xticks(x, cats, fontsize=9.5)
    ax.set_ylabel("Tỷ lệ đúng (%)", fontsize=9.5, color=NAVY)
    ax.set_ylim(0, 102)
    ax.grid(axis="y", linewidth=0.6, color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=8.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_13_three_domains_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig1_1_pipeline_overview()
    fig4_3_cv_search_trials()
    fig4_4_stage3_to_stage4_progression()
    fig4_5_threshold_tuning_impact()
    _plot_confusion(
        ROOT / "results/04_model_selection_opt/predictions/best_overall_ensemble_3arch_focal.csv",
        "true_label", "pred_thresh",
        "Ma trận nhầm lẫn Test · 3-Arch Focal Ensemble + Thresh (12.284 tweet)",
        OUT_DIR / "fig4_7_best_ensemble_confusion.png",
        is_int_labels=True,
    )
    fig4_9_tradeoff_f1_latency_size()
    _plot_confusion(
        ROOT / "results/05_practical_demo/tse_200/predictions.csv",
        "reference_label", "predicted_label",
        "Ma trận nhầm lẫn · 200 tweet SetFit/tweet_sentiment_extraction",
        OUT_DIR / "fig4_11_tse200_confusion.png",
        is_int_labels=False,
    )
    fig4_13_three_domains_comparison()
    print(f"Generated 8 figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
