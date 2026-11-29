"""Build the report-ready Stage 4 tables, figures and evidence index."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from stage1_eda import LABELS, update_report_index
from stage3_baselines import SUMMARY_METRICS
from stage4_model_selection import LOCK_NAME, RESULTS_DIR


NOTEBOOK = "notebooks/04_model_comparison.ipynb"
BLUE, GREEN, RED = "#0F4D92", "#28765C", "#A93C3C"


def plot_validation(output: Path, comparison: pd.DataFrame) -> None:
    fig = Figure(figsize=(11.2, 4.1), layout="constrained")
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [2.2, 1]})
    rows = list(range(len(comparison)))
    before, after = comparison["baseline_macro_f1"], comparison["tuned_macro_f1"]
    for index, baseline, tuned in zip(rows, before, after, strict=True):
        left.plot([baseline, tuned], [index, index], color="#B9CBD8", linewidth=1.8, zorder=1)
    left.scatter(before, rows, label="Baseline", color=BLUE, s=42, zorder=2)
    left.scatter(after, rows, label="Cấu hình tinh chỉnh", color=GREEN, marker="D", s=42, zorder=2)
    left.set_yticks(rows, comparison["model"])
    left.invert_yaxis()
    left.set_xlabel("Macro F1 trên validation")
    left.grid(axis="x")

    delta = comparison["tuned_delta_macro_f1"] * 100
    bars = right.barh(rows, delta, height=0.47, color=[GREEN if value >= 0 else RED for value in delta])
    right.axvline(0, color="#617384", linewidth=1)
    margin = max(float(delta.abs().max()) * 0.36, 0.4)
    right.set_xlim(min(0, delta.min()) - margin, max(0, delta.max()) + margin)
    right.bar_label(bars, labels=[f"{value:+.2f}" for value in delta], padding=4)
    right.xaxis.set_major_locator(MaxNLocator(nbins=5))
    right.tick_params(axis="y", length=0)
    right.set_xlabel("Chênh lệch (điểm phần trăm)")
    right.grid(axis="x")
    fig.suptitle("Macro F1 trước và sau tinh chỉnh", fontsize=14, fontweight="bold")
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(output / "figures/validation_comparison.png", dpi=220)


def plot_latency(output: Path, latency: pd.DataFrame) -> None:
    fig = Figure(figsize=(8.1, 4.0), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    rows = list(range(len(latency)))
    for index, p50, p95 in zip(rows, latency["p50_ms"], latency["p95_ms"], strict=True):
        ax.plot([p50, p95], [index, index], color="#B9CBD8", linewidth=2, zorder=1)
    ax.scatter(latency["p50_ms"], rows, color=BLUE, marker="o", s=43, label="p50", zorder=2)
    ax.scatter(latency["p95_ms"], rows, color=GREEN, marker="D", s=35, label="p95", zorder=2)
    ax.set_yticks(rows, latency["model"])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Mili giây mỗi tweet · trục log")
    ax.set_title("Độ trễ suy luận trên CPU", fontsize=14, fontweight="bold")
    ax.grid(axis="x")
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(output / "figures/cpu_latency.png", dpi=220)


def plot_confusion(output: Path, scores: pd.DataFrame, confusion: pd.DataFrame) -> None:
    labels = list(LABELS.values())
    fig = Figure(figsize=(11.6, 6.9), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    for axis, row in zip(axes.flat, scores.itertuples()):
        matrix = confusion.loc[confusion["model_key"].eq(row.model_key)].pivot(
            index="true_label", columns="predicted_label", values="count",
        ).reindex(index=labels, columns=labels)
        proportions = matrix.div(matrix.sum(axis=1), axis=0).fillna(0)
        image = axis.imshow(proportions, cmap="Blues", vmin=0, vmax=1)
        axis.set_title(row.model, fontsize=10, fontweight="bold")
        axis.set_xticks(range(len(labels)), labels, fontsize=8)
        axis.set_yticks(range(len(labels)), labels, fontsize=8)
        axis.tick_params(length=0)
        axis.spines[["bottom", "left"]].set_visible(False)
        for y, true_label in enumerate(labels):
            for x, predicted_label in enumerate(labels):
                value = proportions.at[true_label, predicted_label]
                count = matrix.at[true_label, predicted_label]
                axis.text(x, y, f"{count:,}\n{value:.0%}", ha="center", va="center", fontsize=8,
                          color="white" if value >= 0.65 else "#13202C")
    for axis in list(axes.flat)[len(scores):]:
        axis.set_visible(False)
    fig.colorbar(image, ax=list(axes.flat), shrink=0.65, pad=0.03, label="Tỷ lệ theo nhãn thực tế")
    fig.supxlabel("Nhãn dự đoán")
    fig.supylabel("Nhãn thực tế")
    fig.suptitle("Ma trận nhầm lẫn trên tập test", fontsize=14, fontweight="bold")
    fig.savefig(output / "figures/test_confusion.png", dpi=220)


def publish_stage4_report(
    root: Path, lock: dict, scores: pd.DataFrame, *, result_dir: Path = RESULTS_DIR,
    notebook: str = NOTEBOOK,
) -> None:
    output = root / result_dir
    (output / "figures").mkdir(exist_ok=True)
    comparison = pd.read_csv(output / "validation_comparison.csv")
    latency = pd.read_csv(output / "cpu_latency.csv")
    confusion = pd.read_csv(output / "test_confusion.csv")
    by_class = pd.read_csv(output / "test_by_class.csv")
    with rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#182230",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.edgecolor": "#9CAABA", "grid.color": "#DCE3EB", "figure.facecolor": "white",
    }):
        plot_validation(output, comparison)
        plot_latency(output, latency)
        plot_confusion(output, scores, confusion)

    winner = scores.loc[scores["model_key"].eq(lock["selected_model_key"])].iloc[0]
    best_validation = max(row["validation_macro_f1"] for row in lock["models"])
    negative = by_class.loc[by_class["model_key"].eq(winner["model_key"]) & by_class["label"].eq("negative")].iloc[0]
    best_test = scores.sort_values("macro_f1", ascending=False).iloc[0]
    protocol = lock["cpu_latency_protocol"]
    configs = pd.read_csv(output / "search_trials.csv")
    extension = bool(lock.get("parent_round"))
    model_count = "sáu" if extension else "năm"
    intro = (
        "Vòng bổ sung kế thừa năm cấu hình đã khóa ở [Stage 4 ban đầu](../findings.md). "
        "Twitter-RoBERTa 2022-154M được thử thêm một epoch trên toàn bộ train, với learning rate 1e-5 "
        "và AdamW khởi tạo lại. Bảng dùng cùng validation để so sánh baseline với lượt tinh chỉnh."
        if extension else
        f"Thử {len(configs)} cấu hình TF-IDF và bộ phân loại qua ba fold phân tầng trong train. "
        "Mỗi Transformer tiếp tục từ baseline thêm một epoch trên toàn bộ train với learning rate 1e-5 "
        "và AdamW khởi tạo lại. Mỗi họ mô hình giữ cấu hình có Macro F1 cao hơn trên cùng "
        f"{lock['validation_rows']:,} mẫu validation."
    )
    lines = [
        "# Stage 4 · Bổ sung Twitter-RoBERTa 2022-154M" if extension else
        "# Stage 4 · Tinh chỉnh, so sánh và chọn mô hình", "",
        "## Tinh chỉnh trên train và so sánh trên validation", "",
        intro, "",
        "| Mô hình | Macro F1 baseline | Macro F1 tinh chỉnh | Thay đổi (điểm %) | Cấu hình giữ lại |",
        "|---|---:|---:|---:|---|",
    ]
    for row in comparison.itertuples():
        variant = "Tinh chỉnh" if row.selected_variant == "tuned" else "Baseline"
        lines.append(
            f"| {row.model} | {row.baseline_macro_f1:.4f} | {row.tuned_macro_f1:.4f} | "
            f"{row.tuned_delta_macro_f1 * 100:+.2f} | {variant} |"
        )
    lines.extend([
        "", "![Macro F1 trước và sau tinh chỉnh](figures/validation_comparison.png)", "",
        "### Tham số đem so sánh", "",
        "| Mô hình | Baseline | Thử tinh chỉnh |", "|---|---|---|",
    ])
    for row in comparison.itertuples():
        labels = [
            ", ".join(f"{key}={value}" for key, value in json.loads(parameters).items())
            for parameters in (row.baseline_parameters, row.tuned_parameters)
        ]
        lines.append(f"| {row.model} | {labels[0]} | {labels[1]} |")
    lines.extend([
        "",
        "## Độ trễ và lựa chọn cho ứng dụng", "",
        f"Đo trên cùng CPU với tối đa {protocol['threads']} luồng, batch {protocol['batch_size']}, "
        f"{len(protocol['validation_row_indices'])} tweet validation, {protocol['repetitions']} lượt "
        f"đo và {protocol['warmup_requests']} lượt warm-up cho từng mô hình. Thời gian mỗi tweet gồm "
        "chuẩn hóa văn bản, TF-IDF hoặc tokenizer và dự đoán. Thời gian nạp mô hình được đo riêng.", "",
        "| Mô hình | Mean (ms) | p50 (ms) | p95 (ms) | Nạp mô hình (ms) | Dung lượng (MiB) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in latency.itertuples():
        lines.append(
            f"| {row.model} | {row.mean_ms:.2f} | {row.p50_ms:.2f} | {row.p95_ms:.2f} | "
            f"{row.load_ms:.2f} | {row.model_size_mib:.2f} |"
        )
    gap = (best_validation - winner["validation_macro_f1"]) * 100
    gap_note = (f"Đây là Macro F1 validation cao nhất trong {model_count} cấu hình. " if gap == 0 else
                f"Điểm validation cách mức cao nhất {gap:.2f} điểm phần trăm. ")
    test_intro = (
        f"Bảng đối chiếu {model_count} cấu hình trên **{winner['test_rows']:,} tweet** test TweetEval. "
        "Năm mô hình dùng dự đoán đã lưu từ vòng ban đầu. Mô hình 2022-154M được chạy test sau khi khóa cấu hình vòng bổ sung. "
        "Đây là so sánh mở rộng trên benchmark đã xem kết quả ở vòng trước."
        if extension else
        f"Năm cấu hình đã khóa được đánh giá trên cùng **{winner['test_rows']:,} tweet** test chính thức. "
        "TF-IDF chạy trên CPU. Transformer chạy trên GPU với chế độ tính toán đã ghi trong khóa cấu hình. "
        "Weighted Recall bằng Accuracy trong phân loại mỗi tweet có một nhãn."
    )
    lines.extend([
        "", "![Độ trễ p50 và p95 trên CPU](figures/cpu_latency.png)", "",
        f"**Chọn {winner['model']}** cho Stage 5. Macro F1 validation là "
        f"**{winner['validation_macro_f1']:.4f}** và p95 trên CPU là **{winner['cpu_p95_ms']:.2f} ms**. "
        f"{gap_note}Tiêu chí ưu tiên p95 thấp "
        f"trong nhóm cách mức cao nhất tối đa {lock['selection_rule']['near_best_macro_f1_threshold'] * 100:.1f} "
        f"điểm phần trăm, sau đó xét dung lượng. Mã lần chạy được chọn là {winner['run_id']}. "
        f"Quyết định và SHA-256 của {model_count} artifact nằm trong [selection_lock.json](selection_lock.json), "
        + ("được ghi trước khi chạy test cho mô hình 2022-154M." if extension else "được ghi trước khi chạy test."), "",
        "## Đối chiếu mở rộng trên tập test" if extension else "## Đánh giá cuối trên tập test", "",
        test_intro, "",
        "| Mô hình | " + " | ".join(SUMMARY_METRICS.values()) + " |",
        "|---|" + "---:|" * len(SUMMARY_METRICS),
    ])
    for row in scores.sort_values("macro_f1", ascending=False).itertuples():
        values = " | ".join(f"{getattr(row, name):.4f}" for name in SUMMARY_METRICS)
        lines.append(f"| {row.model} | {values} |")
    leader = (" và đứng đầu bảng test" if best_test["model_key"] == winner["model_key"] else "")
    lines.extend([
        "",
        f"Mô hình dành cho ứng dụng đạt Macro F1 test **{winner['macro_f1']:.4f}**{leader}. "
        f"Recall lớp negative là **{negative['recall']:.4f}** trên {negative['support']:,} tweet lớp này.",
    ])
    if not leader:
        lines.append(f"Macro F1 test cao nhất thuộc **{best_test['model']}** ({best_test['macro_f1']:.4f}).")
    if extension:
        rows = scores.set_index("model_key")
        old, new = rows.loc["twitter_roberta"], rows.loc["twitter_roberta_2022"]
        lines.extend([
            "", "### So sánh hai phiên bản Twitter-RoBERTa", "",
            "| Mô hình | Macro F1 validation | Macro F1 test | Accuracy test | Macro Recall test | Recall neutral test | CPU p95 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        neutral_recall = by_class.loc[by_class["label"].eq("neutral")].set_index("model_key")["recall"]
        for row in (old, new):
            lines.append(
                f"| {row['model']} | {row['validation_macro_f1']:.4f} | {row['macro_f1']:.4f} | "
                f"{row['accuracy']:.2%} | {row['macro_recall']:.4f} | "
                f"{neutral_recall.loc[row.name]:.4f} | {row['cpu_p95_ms']:.2f} |"
            )
    lines.extend([
        "", "![Ma trận nhầm lẫn test](figures/test_confusion.png)", "",
        "Mỗi ô trên hình ghi số tweet và tỷ lệ theo hàng. Bảng [theo từng nhãn](test_by_class.csv) lưu "
        "Precision, Recall, F1 và số mẫu của tất cả mô hình. "
        + ("Cột predictions_path trong [bảng test](test_metrics.csv) chỉ nguồn dự đoán từng mô hình."
           if extension else "Các tệp trong predictions lưu nhãn thực tế, dự đoán và mã cấu hình "
           "gắn với quyết định đã khóa."), "",
    ])
    (output / "findings.md").write_text("\n".join(lines), encoding="utf-8")

    entries = [
        ("So sánh trước và sau tinh chỉnh", "validation_comparison.csv", ""),
        ("Các chỉ số validation của cả hai cấu hình", "validation_candidates.csv", ""),
        ("Các cấu hình thử bằng cross-validation", "search_trials.csv", ""),
        ("Độ trễ và kích thước các mô hình đã chốt", "cpu_latency.csv", ""),
        ("Các lượt đo độ trễ CPU", "cpu_latency_samples.csv", ""),
        ("Quyết định chọn trên validation và cấu hình test đã khóa", LOCK_NAME, ""),
        ("Các chỉ số tổng hợp trên test", "test_metrics.csv", ""),
        ("Precision, Recall, F1 theo nhãn trên test", "test_by_class.csv", ""),
        ("Bảng ma trận nhầm lẫn trên test", "test_confusion.csv", ""),
        ("Biểu đồ Macro F1 trước và sau tinh chỉnh", "figures/validation_comparison.png", "validation_comparison.csv"),
        ("Biểu đồ độ trễ CPU", "figures/cpu_latency.png", "cpu_latency.csv"),
        ("Hình ma trận nhầm lẫn trên test", "figures/test_confusion.png", "test_confusion.csv"),
        ("Kết quả và lý do chọn mô hình Stage 4", "findings.md", ""),
    ]
    if extension:
        entries.append(("Dự đoán test của Twitter-RoBERTa 2022-154M", "predictions/twitter_roberta_2022.csv", ""))
        entries = [(f"Vòng bổ sung 2022 · {title}", artifact, source) for title, artifact, source in entries]
    update_report_index(
        root, stage=4, question=3, result_dir=result_dir, notebook=notebook,
        revision=lock["dataset_revision"], entries=entries,
    )
