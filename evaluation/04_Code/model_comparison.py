"""
Task 5 - Model Evaluation and Selection
Handwritten Digit Recognizer (Group 3)

Compares Model A (ANN, Task 3) with Model B (CNN, Task 4) using the result
files each team handed over. Nothing is retrained here: every number comes
from the Task 3 / Task 4 outputs, and this script only checks, combines and
plots them.

Usage:
    python task5_model_comparison.py <task3_folder> <task4_folder> <output_folder>

    task3_folder  = "Part 3 - ANN"   (ann_metrics.json, ann_experiments.csv, ...)
    task4_folder  = "set 4"          (outputs/results/*.csv, metrics_cnn.json, ...)
    output_folder = "Task 5"
"""
import json
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANN_DIR, CNN_DIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CNN_RES = os.path.join(CNN_DIR, "outputs", "results")
CNN_FIG = os.path.join(CNN_DIR, "outputs", "figures")

TAB = os.path.join(OUT, "02_Comparison_Tables")
FIG = os.path.join(OUT, "03_Figures")
SRC = os.path.join(OUT, "05_Source_Figures_from_Task3_and_Task4")
for d in (TAB, FIG, SRC):
    os.makedirs(d, exist_ok=True)

DIGITS = list(range(10))
N_VAL = 8400

# ---------------------------------------------------------------------------
# 1. Load inputs
# ---------------------------------------------------------------------------
ann = json.load(open(os.path.join(ANN_DIR, "ann_metrics.json")))
ann_exp = pd.read_csv(os.path.join(ANN_DIR, "ann_experiments.csv"))
cnn = json.load(open(os.path.join(CNN_RES, "metrics_cnn.json")))
cnn_cm = pd.read_csv(os.path.join(CNN_RES, "confusion_matrix.csv"), index_col=0).values
cnn_pred = pd.read_csv(os.path.join(CNN_RES, "val_predictions_cnn.csv"))
cnn_versions = pd.read_csv(os.path.join(CNN_RES, "model_comparison.csv"))
cnn_hist = pd.read_csv(os.path.join(CNN_RES, "history_C_deep_cnn_augmented.csv"))
robust = pd.read_csv(os.path.join(CNN_RES, "robustness_test.csv"), index_col=0)

# The ANN team saved its confusion matrix only as a picture (ann_confusion_matrix.png)
# and did not hand over ann_val_predictions.npy. The matrix below was typed in from
# that picture (rows = true digit, columns = predicted digit) and is checked against
# ann_classification_report.txt further down.
ann_cm = np.array([
    [815,   0,   2,   1,   1,   3,   1,   0,   1,   3],
    [  0, 931,   2,   0,   0,   0,   1,   0,   3,   0],
    [  1,   1, 823,   3,   1,   0,   0,   5,   1,   0],
    [  2,   0,  11, 832,   0,  14,   0,   4,   1,   6],
    [  0,   2,   0,   0, 797,   0,   2,   1,   0,  12],
    [  4,   3,   1,   6,   0, 731,   4,   0,   3,   7],
    [  2,   0,   1,   0,   0,   5, 818,   0,   1,   0],
    [  0,   3,   4,   1,   1,   0,   0, 870,   0,   1],
    [  3,   3,   4,   6,   0,   4,   1,   2, 785,   5],
    [  2,   0,   1,   3,   7,   2,   0,   9,   1, 813],
])

# ANN per-class numbers exactly as reported in ann_classification_report.txt
ann_report = {
    0: (0.9831, 0.9855, 0.9843, 827), 1: (0.9873, 0.9936, 0.9904, 937),
    2: (0.9694, 0.9856, 0.9774, 835), 3: (0.9765, 0.9563, 0.9663, 870),
    4: (0.9876, 0.9791, 0.9833, 814), 5: (0.9631, 0.9631, 0.9631, 759),
    6: (0.9891, 0.9891, 0.9891, 827), 7: (0.9764, 0.9886, 0.9825, 880),
    8: (0.9862, 0.9656, 0.9758, 813), 9: (0.9599, 0.9702, 0.9650, 838),
}


def per_class_from_cm(cm):
    tp = np.diag(cm).astype(float)
    prec = tp / cm.sum(axis=0)
    rec = tp / cm.sum(axis=1)
    f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1, cm.sum(axis=1)


# ---------------------------------------------------------------------------
# 2. Integrity checks (fail loudly if anything does not match the reports)
# ---------------------------------------------------------------------------
checks = []

def check(name, ok, detail):
    checks.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    if not ok:
        print("CHECK FAILED:", name, detail)

a_p, a_r, a_f, a_sup = per_class_from_cm(ann_cm)
c_p, c_r, c_f, c_sup = per_class_from_cm(cnn_cm)

check("ANN matrix total = 8,400", ann_cm.sum() == N_VAL, f"sum={ann_cm.sum()}")
check("CNN matrix total = 8,400", cnn_cm.sum() == N_VAL, f"sum={cnn_cm.sum()}")
check("Same images per digit in both validation sets",
      (a_sup == c_sup).all(), f"ANN={a_sup.tolist()} CNN={c_sup.tolist()}")
check("ANN support matches its report",
      all(a_sup[d] == ann_report[d][3] for d in DIGITS), "row sums vs support column")
max_dev = max(max(abs(a_p[d] - ann_report[d][0]), abs(a_r[d] - ann_report[d][1]),
                  abs(a_f[d] - ann_report[d][2])) for d in DIGITS)
check("ANN precision/recall/F1 from transcribed matrix match report (to 4 d.p.)",
      max_dev < 6e-5, f"largest difference = {max_dev:.6f}")
ann_acc_cm = np.trace(ann_cm) / N_VAL
check("ANN accuracy from matrix matches ann_metrics.json",
      abs(ann_acc_cm - ann["val_accuracy"]) < 1e-6,
      f"{ann_acc_cm:.6f} vs {ann['val_accuracy']:.6f}")
cnn_acc_pred = (cnn_pred.true_label == cnn_pred.predicted).mean()
check("CNN accuracy recomputed from val_predictions_cnn.csv matches metrics_cnn.json",
      abs(cnn_acc_pred - cnn["val_accuracy"]) < 1e-6,
      f"{cnn_acc_pred:.6f} vs {cnn['val_accuracy']:.6f}")
cm_from_pred = pd.crosstab(cnn_pred.true_label, cnn_pred.predicted).reindex(
    index=DIGITS, columns=DIGITS, fill_value=0).values
check("CNN confusion matrix recomputed from predictions matches confusion_matrix.csv",
      (cm_from_pred == cnn_cm).all(), "cell by cell")
check("CNN val label distribution matches ANN support",
      (np.bincount(cnn_pred.true_label, minlength=10) == a_sup).all(),
      "same 8,400 images (Set 2 split, seed 42)")
pd.DataFrame(checks).to_csv(os.path.join(TAB, "00_data_integrity_checks.csv"), index=False)

# ---------------------------------------------------------------------------
# 3. Headline metrics (+ 95% Wilson confidence intervals and a z-test)
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half

ann_correct, cnn_correct = int(np.trace(ann_cm)), int(np.trace(cnn_cm))
ann_ci, cnn_ci = wilson(ann_correct, N_VAL), wilson(cnn_correct, N_VAL)
p1, p2 = ann_correct / N_VAL, cnn_correct / N_VAL
pp = (ann_correct + cnn_correct) / (2 * N_VAL)
z = (p2 - p1) / math.sqrt(pp * (1 - pp) * 2 / N_VAL)
p_value = math.erfc(abs(z) / math.sqrt(2))

ann_macro = (a_p.mean(), a_r.mean(), a_f.mean())
cnn_macro = (c_p.mean(), c_r.mean(), c_f.mean())
w = a_sup / a_sup.sum()
ann_weighted = ((a_p * w).sum(), (a_r * w).sum(), (a_f * w).sum())
cnn_weighted = ((c_p * w).sum(), (c_r * w).sum(), (c_f * w).sum())

headline = pd.DataFrame([
    ["Validation accuracy (%)", p1 * 100, p2 * 100],
    ["95% CI lower (%)", ann_ci[0] * 100, cnn_ci[0] * 100],
    ["95% CI upper (%)", ann_ci[1] * 100, cnn_ci[1] * 100],
    ["Correct predictions (of 8,400)", ann_correct, cnn_correct],
    ["Misclassified images", N_VAL - ann_correct, N_VAL - cnn_correct],
    ["Error rate (%)", (1 - p1) * 100, (1 - p2) * 100],
    ["Macro precision", ann_macro[0], cnn_macro[0]],
    ["Macro recall", ann_macro[1], cnn_macro[1]],
    ["Macro F1-score", ann_macro[2], cnn_macro[2]],
    ["Weighted F1-score", ann_weighted[2], cnn_weighted[2]],
    ["Validation loss (cross-entropy)", ann["val_loss"], cnn["comparison"][2]["val_loss"]],
    ["Lowest per-digit F1", a_f.min(), c_f.min()],
    ["Lowest per-digit recall", a_r.min(), c_r.min()],
], columns=["Metric", "Model A - ANN", "Model B - CNN"])
headline["Difference (B - A)"] = headline["Model B - CNN"] - headline["Model A - ANN"]
headline["Better model"] = [
    "B" if (d > 0) == (m not in ("Misclassified images", "Error rate (%)",
                                 "Validation loss (cross-entropy)")) else "A"
    for d, m in zip(headline["Difference (B - A)"], headline["Metric"])]
ci_rows = headline.Metric.str.startswith("95% CI")
headline.loc[ci_rows, "Better model"] = "-"
headline.loc[ci_rows, "Difference (B - A)"] = np.nan
headline = headline.round(4)
headline.to_csv(os.path.join(TAB, "01_headline_metrics_comparison.csv"), index=False)

sig = pd.DataFrame([
    ["Test", "Two-proportion z-test on validation accuracy (unpaired)"],
    ["z statistic", round(z, 2)],
    ["p-value (two-sided)", f"{p_value:.2e}"],
    ["Conclusion", "Difference is statistically significant (p < 0.001)" if p_value < 0.001 else "Not significant"],
    ["Note", "McNemar's paired test would be stronger but needs the ANN's per-image predictions "
             "(ann_val_predictions.npy), which were not in the Task 3 hand-over."],
], columns=["Item", "Value"])
sig.to_csv(os.path.join(TAB, "01b_significance_test.csv"), index=False)

# ---------------------------------------------------------------------------
# 4. Per-digit comparison
# ---------------------------------------------------------------------------
per_class = pd.DataFrame({
    "digit": DIGITS, "images": a_sup,
    "ANN_precision": a_p, "CNN_precision": c_p,
    "ANN_recall": a_r, "CNN_recall": c_r,
    "ANN_f1": a_f, "CNN_f1": c_f,
    "ANN_errors": a_sup - np.diag(ann_cm), "CNN_errors": c_sup - np.diag(cnn_cm),
})
per_class["F1_gain_(CNN-ANN)"] = per_class.CNN_f1 - per_class.ANN_f1
per_class["errors_removed_by_CNN"] = per_class.ANN_errors - per_class.CNN_errors
per_class["better_model"] = np.where(per_class.CNN_f1 > per_class.ANN_f1, "B (CNN)",
                              np.where(per_class.CNN_f1 < per_class.ANN_f1, "A (ANN)", "tie"))
per_class.round(4).to_csv(os.path.join(TAB, "02_per_digit_metrics_comparison.csv"), index=False)

# ---------------------------------------------------------------------------
# 5. Confusion matrices and most common mistakes
# ---------------------------------------------------------------------------
lab_r = [f"true_{d}" for d in DIGITS]
lab_c = [f"pred_{d}" for d in DIGITS]
pd.DataFrame(ann_cm, index=lab_r, columns=lab_c).to_csv(
    os.path.join(TAB, "03a_confusion_matrix_ModelA_ANN.csv"))
pd.DataFrame(cnn_cm, index=lab_r, columns=lab_c).to_csv(
    os.path.join(TAB, "03b_confusion_matrix_ModelB_CNN.csv"))
pd.DataFrame(ann_cm - cnn_cm, index=lab_r, columns=lab_c).to_csv(
    os.path.join(TAB, "03c_confusion_difference_ANN_minus_CNN.csv"))

pairs = [(i, j, ann_cm[i, j], cnn_cm[i, j]) for i in DIGITS for j in DIGITS if i != j]
top = sorted(pairs, key=lambda t: (-(t[2] + t[3]), -t[2]))[:12]
top_df = pd.DataFrame(top, columns=["true_digit", "predicted_as", "ANN_count", "CNN_count"])
top_df["reduction_%"] = np.where(top_df.ANN_count > 0,
                                 (1 - top_df.CNN_count / top_df.ANN_count) * 100, np.nan).round(1)
top_df.to_csv(os.path.join(TAB, "04_most_common_confusions.csv"), index=False)

# ---------------------------------------------------------------------------
# 6. Overfitting / underfitting
# ---------------------------------------------------------------------------
cnn_final = [r for r in cnn["comparison"] if r["model"] == "C_deep_cnn_augmented"][0]
cnn_train_loss_last = cnn_hist["loss"].iloc[-1]
fit = pd.DataFrame([
    ["Training accuracy (%)", ann["train_accuracy"] * 100, cnn_final["train_accuracy"] * 100],
    ["Validation accuracy (%)", ann["val_accuracy"] * 100, cnn_final["val_accuracy"] * 100],
    ["Gap train - val (percentage points)",
     (ann["train_accuracy"] - ann["val_accuracy"]) * 100,
     (cnn_final["train_accuracy"] - cnn_final["val_accuracy"]) * 100],
    ["Training loss (final, dropout off)", 0.0095, np.nan],
    ["Validation loss", ann["val_loss"], cnn_final["val_loss"]],
    ["Epochs run", ann["epochs_run"], cnn_final["epochs_run"]],
    ["Best epoch (weights kept)", 10, cnn_final["best_epoch"]],
    ["Max epochs allowed", 50, 30],
    ["Early stopping triggered?", "Yes (patience 5)", "No - hit 30-epoch limit"],
    ["Regularisation used", "Dropout 0.3, early stopping, LR reduction",
     "Dropout 0.25/0.5, batch norm, data augmentation, early stopping, LR reduction"],
    ["Verdict", "Mild overfitting (val loss flat from ~epoch 5 while train loss keeps falling)",
     "No overfitting; slight room left to train (best epoch 29 of 30)"],
], columns=["Measure", "Model A - ANN", "Model B - CNN"])
fit.to_csv(os.path.join(TAB, "05_overfitting_underfitting.csv"), index=False)

# ---------------------------------------------------------------------------
# 7. Architecture, complexity and cost
# ---------------------------------------------------------------------------
# Multiply-accumulate operations (MACs) for ONE image, forward pass.
ann_macs = 784 * 512 + 512 * 256 + 256 * 128 + 128 * 10
cnn_layers = {
    "block1_conv1": 28 * 28 * 3 * 3 * 1 * 32,
    "block1_conv2": 28 * 28 * 3 * 3 * 32 * 32,
    "block2_conv1": 14 * 14 * 3 * 3 * 32 * 64,
    "block2_conv2": 14 * 14 * 3 * 3 * 64 * 64,
    "dense": 3136 * 256,
    "output": 256 * 10,
}
cnn_macs = sum(cnn_layers.values())
cnn_conv_params = 288 + 9216 + 18432 + 36864
arch = pd.DataFrame([
    ["Type", "Fully connected (Dense) network", "Convolutional neural network"],
    ["Input format", "Flat vector (784,)", "Image grid (28, 28, 1)"],
    ["Layers (main)", "784 > 512 > 256 > 128 > 10", "2 conv blocks (32, 64 filters) > Dense 256 > 10"],
    ["Hidden layers with weights", 3, "4 conv + 1 dense"],
    ["Total parameters", ann["parameters"], cnn["parameters"]],
    ["Parameters in convolution layers", 0, cnn_conv_params],
    ["Parameters in dense layers", ann["parameters"], 802816 + 2570],
    ["Approx. weights size (float32, MB)", round(ann["parameters"] * 4 / 1e6, 2),
     round(cnn["parameters"] * 4 / 1e6, 2)],
    ["Saved model file", "ann_mnist_model.keras (not handed over)", "cnn_final.keras, 10.6 MB (incl. optimiser state)"],
    ["Compute per image (multiply-adds, forward pass)", ann_macs, cnn_macs],
    ["Compute relative to ANN", 1.0, round(cnn_macs / ann_macs, 1)],
    ["Uses spatial structure of image?", "No", "Yes (local filters, weight sharing, pooling)"],
    ["Built-in data augmentation?", "No", "Yes (rotation +/-10 deg, zoom +/-10%, shift +/-10%)"],
    ["Batch normalisation?", "No", "Yes"],
    ["Optimiser / loss / batch", "Adam 1e-3 / sparse CE / 128", "Adam 1e-3 / sparse CE / 128"],
], columns=["Property", "Model A - ANN", "Model B - CNN"])
arch.to_csv(os.path.join(TAB, "06_architecture_and_complexity.csv"), index=False)

cost = pd.DataFrame([
    ["Training time (final model)", "Not recorded by Task 3", "3.24 min (Colab T4 GPU, 30 epochs)"],
    ["Time per epoch", "Not recorded", f"{cnn_final['train_time_min'] * 60 / cnn_final['epochs_run']:.1f} s"],
    ["Epochs to finish", ann["epochs_run"], cnn_final["epochs_run"]],
    ["Inference time per image", "Not recorded", f"{cnn['inference_ms_per_image']:.3f} ms (T4 GPU, batch 512)"],
    ["Compute per image (relative)", "1x", f"{cnn_macs / ann_macs:.0f}x"],
    ["Expected training cost", "Lower (fewer epochs, ~34x less compute per image)", "Higher, but still only ~3 minutes"],
    ["Practical for the Section 6 app?", "Yes", "Yes (0.16 ms per image is effectively instant)"],
], columns=["Measure", "Model A - ANN", "Model B - CNN"])
cost.to_csv(os.path.join(TAB, "07_training_time_and_cost.csv"), index=False)

# ---------------------------------------------------------------------------
# 8. Robustness
# ---------------------------------------------------------------------------
rob = (robust * 100).round(2)
rob.columns = ["CNN v1 - baseline (no aug.)", "CNN v2 - deeper (no aug.)", "Model B - CNN final (aug.)"]
rob["Model A - ANN"] = ["97.80"] + ["not measured"] * 4
rob["Drop vs original - Model B (pp)"] = (rob["Model B - CNN final (aug.)"]
                                          - rob.loc["original", "Model B - CNN final (aug.)"]).round(2)
rob.index.name = "test_condition"
rob.to_csv(os.path.join(TAB, "08_robustness_shift_rotation.csv"))

# CNN confidence on right vs wrong answers (shows whether low confidence can flag errors)
prob_cols = [f"prob_{d}" for d in DIGITS]
conf = cnn_pred[prob_cols].max(axis=1)
right = cnn_pred.true_label == cnn_pred.predicted
conf_tab = pd.DataFrame([
    ["Mean confidence when correct", conf[right].mean()],
    ["Mean confidence when wrong", conf[~right].mean()],
    ["Images with confidence < 0.90", int((conf < 0.9).sum())],
    ["...of which wrong", int(((conf < 0.9) & ~right).sum())],
    ["Accuracy on images with confidence >= 0.90 (%)", right[conf >= 0.9].mean() * 100],
], columns=["Model B - CNN confidence check", "Value"]).round(4)
conf_tab.to_csv(os.path.join(TAB, "09_cnn_confidence_check.csv"), index=False)

# ---------------------------------------------------------------------------
# 9. All variants trained by both teams (context for the choice)
# ---------------------------------------------------------------------------
variants = []
for _, r in ann_exp.iterrows():
    variants.append(["ANN", r["Model"], r["Parameters"], r["Val acc"] * 100, r["Gap"] * 100,
                     "Model A (final ANN)" if r["Model"].startswith("D") else ""])
names = {"A_baseline_cnn": "v1: baseline CNN (1 conv)", "B_deep_cnn": "v2: deeper CNN (2 blocks)",
         "C_deep_cnn_augmented": "v3: deeper CNN + augmentation"}
for _, r in cnn_versions.iterrows():
    variants.append(["CNN", names[r["model"]], r["parameters"], r["val_accuracy"] * 100,
                     (r["train_accuracy"] - r["val_accuracy"]) * 100,
                     "Model B (final CNN)" if r["model"] == "C_deep_cnn_augmented" else ""])
var_df = pd.DataFrame(variants, columns=["family", "variant", "parameters", "val_accuracy_%",
                                         "train_val_gap_pp", "selected_as"]).round(3)
var_df.to_csv(os.path.join(TAB, "10_all_trained_variants.csv"), index=False)

# ---------------------------------------------------------------------------
# 10. Decision scorecard (weights agreed: accuracy first, then robustness, then cost)
# ---------------------------------------------------------------------------
score = pd.DataFrame([
    ["Accuracy", 25, "B", f"{p1*100:.2f}% vs {p2*100:.2f}% (185 vs 40 errors)"],
    ["Precision / recall / F1 (macro)", 20, "B", f"F1 {ann_macro[2]:.4f} vs {cnn_macro[2]:.4f}; CNN wins all 10 digits on F1"],
    ["Confusion pattern", 10, "B", "Worst ANN pair 3>5 = 14 errors; worst CNN pair 8>9 = 4"],
    ["Robustness (shift / rotation)", 15, "B", "CNN keeps 99.31% at +/-4 px; ANN not tested but has no shift tolerance built in"],
    ["Overfitting / generalisation", 10, "B", "Gap 1.93 pp vs 0.26 pp; val loss 0.086 vs 0.017"],
    ["Training time / compute", 10, "A", "ANN ~34x less compute per image; CNN still trains in ~3 min"],
    ["Model size / simplicity", 10, "A", f"{ann['parameters']:,} vs {cnn['parameters']:,} parameters"],
], columns=["Criterion", "Weight_%", "Winner", "Evidence"])
score["Model A points"] = np.where(score.Winner == "A", score["Weight_%"], 0)
score["Model B points"] = np.where(score.Winner == "B", score["Weight_%"], 0)
total = pd.DataFrame([["TOTAL", 100, "B", "", score["Model A points"].sum(), score["Model B points"].sum()]],
                     columns=score.columns)
score = pd.concat([score, total], ignore_index=True)
score.to_csv(os.path.join(TAB, "11_decision_scorecard.csv"), index=False)

# One workbook with every table, one sheet each
with pd.ExcelWriter(os.path.join(TAB, "Task5_All_Comparison_Tables.xlsx"), engine="openpyxl") as xw:
    for f in sorted(os.listdir(TAB)):
        if f.endswith(".csv"):
            df = pd.read_csv(os.path.join(TAB, f))
            df.to_excel(xw, sheet_name=f[:-4][:31], index=False)
            ws = xw.sheets[f[:-4][:31]]
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 70)

# ---------------------------------------------------------------------------
# 11. Figures
# ---------------------------------------------------------------------------
ANN_C, CNN_C = "#eb6834", "#2a78d6"          # orange = Model A (ANN), blue = Model B (CNN)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
})
def save(name):
    plt.savefig(os.path.join(FIG, name), facecolor="white")
    plt.close()

# Fig 1 - headline metrics
fig, ax = plt.subplots(figsize=(8.5, 4.2))
mets = ["Accuracy", "Macro precision", "Macro recall", "Macro F1"]
av = [p1, *ann_macro]; cv = [p2, *cnn_macro]
x = np.arange(4); bw = 0.36
b1 = ax.bar(x - bw/2 - 0.01, np.array(av) * 100, bw, color=ANN_C, label="Model A - ANN")
b2 = ax.bar(x + bw/2 + 0.01, np.array(cv) * 100, bw, color=CNN_C, label="Model B - CNN")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=9, color=INK)
ax.set_xticks(x, mets); ax.set_ylim(96, 100.3); ax.set_ylabel("Score (%)  - axis starts at 96")
ax.set_title("Fig 1. Headline metrics on the same 8,400 validation images")
ax.legend(frameon=False, loc="upper left", ncol=2)
ax.grid(axis="x", visible=False)
save("Fig01_headline_metrics_ANN_vs_CNN.png")

# Fig 2 - errors count (hero comparison)
fig, ax = plt.subplots(figsize=(6.5, 2.6))
ax.barh(["Model B - CNN", "Model A - ANN"], [N_VAL - cnn_correct, N_VAL - ann_correct],
        color=[CNN_C, ANN_C], height=0.55)
for i, v in enumerate([N_VAL - cnn_correct, N_VAL - ann_correct]):
    ax.text(v + 3, i, f"{v} wrong", va="center", color=INK, fontsize=10)
ax.set_xlim(0, 215); ax.set_xlabel("Misclassified validation images (of 8,400)")
ax.set_title("Fig 2. CNN makes 78% fewer mistakes"); ax.grid(axis="y", visible=False)
save("Fig02_misclassified_count_ANN_vs_CNN.png")

# Fig 3 - per-digit F1, precision, recall
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, (title, a, c) in zip(axes, [("Precision", a_p, c_p), ("Recall", a_r, c_r), ("F1-score", a_f, c_f)]):
    xx = np.arange(10)
    ax.bar(xx - 0.2, a * 100, 0.38, color=ANN_C, label="Model A - ANN")
    ax.bar(xx + 0.2, c * 100, 0.38, color=CNN_C, label="Model B - CNN")
    ax.set_xticks(xx, DIGITS); ax.set_xlabel("Digit"); ax.set_title(title)
    ax.set_ylim(95, 100.2); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Score (%)  - axis starts at 95")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
fig.suptitle("Fig 3. Per-digit precision, recall and F1-score", fontweight="bold", y=1.12)
save("Fig03_per_digit_precision_recall_f1.png")

# Fig 4 - errors per digit
fig, ax = plt.subplots(figsize=(9, 3.8))
xx = np.arange(10)
ae = per_class.ANN_errors.values; ce = per_class.CNN_errors.values
ax.bar(xx - 0.2, ae, 0.38, color=ANN_C, label="Model A - ANN")
ax.bar(xx + 0.2, ce, 0.38, color=CNN_C, label="Model B - CNN")
for i in DIGITS:
    ax.text(i - 0.2, ae[i] + 0.4, str(ae[i]), ha="center", fontsize=8, color=INK2)
    ax.text(i + 0.2, ce[i] + 0.4, str(ce[i]), ha="center", fontsize=8, color=INK2)
ax.set_xticks(xx, DIGITS); ax.set_xlabel("True digit"); ax.set_ylabel("Misclassified images")
ax.set_title("Fig 4. Mistakes per digit (validation set)")
ax.legend(frameon=False); ax.grid(axis="x", visible=False)
save("Fig04_errors_per_digit.png")

# Fig 5 - side-by-side confusion matrices (off-diagonal only, shared scale)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
vmax = max((ann_cm - np.diag(np.diag(ann_cm))).max(), 1)
for ax, cm, title in zip(axes, [ann_cm, cnn_cm], ["Model A - ANN (185 errors)", "Model B - CNN (40 errors)"]):
    off = cm - np.diag(np.diag(cm))
    im = ax.imshow(off, cmap="Blues", vmin=0, vmax=vmax)
    for i in DIGITS:
        for j in DIGITS:
            val = cm[i, j]
            if i == j:
                ax.text(j, i, val, ha="center", va="center", fontsize=7, color=INK2, fontstyle="italic")
            elif val:
                ax.text(j, i, val, ha="center", va="center", fontsize=8.5,
                        color="white" if val > vmax * 0.55 else INK, fontweight="bold")
    ax.set_xticks(DIGITS); ax.set_yticks(DIGITS); ax.grid(False)
    ax.set_xlabel("Predicted digit"); ax.set_ylabel("True digit"); ax.set_title(title)
fig.colorbar(im, ax=axes, fraction=0.025, label="Wrong predictions in cell (same scale for both)")
fig.suptitle("Fig 5. Confusion matrices - colour shows mistakes only; diagonal (correct) in grey italics",
             fontweight="bold", y=0.99)
save("Fig05_confusion_matrices_side_by_side.png")

# Fig 6 - most common confusions
t8 = top_df.head(8).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 4.4))
yy = np.arange(len(t8))
ax.barh(yy + 0.2, t8.ANN_count, 0.38, color=ANN_C, label="Model A - ANN")
ax.barh(yy - 0.2, t8.CNN_count, 0.38, color=CNN_C, label="Model B - CNN")
ax.set_yticks(yy, [f"{a} read as {b}" for a, b in zip(t8.true_digit, t8.predicted_as)])
for y, a, c in zip(yy, t8.ANN_count, t8.CNN_count):
    ax.text(a + 0.2, y + 0.2, str(a), va="center", fontsize=8, color=INK2)
    ax.text(c + 0.2, y - 0.2, str(c), va="center", fontsize=8, color=INK2)
ax.set_xlabel("Number of validation images"); ax.grid(axis="y", visible=False)
ax.set_title("Fig 6. The most common digit mix-ups"); ax.legend(frameon=False, loc="lower right")
save("Fig06_top_confusions.png")

# Fig 7 - overfitting: train vs val accuracy and gap
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
groups = ["Model A - ANN", "Model B - CNN"]
tr = [ann["train_accuracy"] * 100, cnn_final["train_accuracy"] * 100]
va = [ann["val_accuracy"] * 100, cnn_final["val_accuracy"] * 100]
xx = np.arange(2)
ax.bar(xx - 0.18, tr, 0.34, color=[ANN_C, CNN_C], alpha=0.45, label="Training")
ax.bar(xx + 0.18, va, 0.34, color=[ANN_C, CNN_C], label="Validation")
for i in range(2):
    ax.text(i - 0.18, tr[i] + 0.04, f"{tr[i]:.2f}", ha="center", fontsize=8.5)
    ax.text(i + 0.18, va[i] + 0.04, f"{va[i]:.2f}", ha="center", fontsize=8.5)
ax.set_xticks(xx, groups); ax.set_ylim(97, 100.4); ax.set_ylabel("Accuracy (%)  - axis starts at 97")
ax.set_title("Training vs validation accuracy"); ax.grid(axis="x", visible=False)
ax.text(0.5, -0.2, "light bar = training accuracy, solid bar = validation accuracy", transform=ax.transAxes, ha="center", fontsize=8.5, color=INK2)
ax = axes[1]
gaps = [tr[0] - va[0], tr[1] - va[1]]
ax.bar(groups, gaps, color=[ANN_C, CNN_C], width=0.5)
for i, g in enumerate(gaps):
    ax.text(i, g + 0.03, f"{g:.2f} pp", ha="center", fontsize=9)
ax.set_ylabel("Gap (percentage points)"); ax.set_title("Overfitting gap (smaller is better)")
ax.grid(axis="x", visible=False)
fig.suptitle("Fig 7. Overfitting check", fontweight="bold", y=1.03)
save("Fig07_overfitting_gap.png")

# Fig 8 - complexity vs accuracy for every variant both teams trained
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for fam, col, mk in (("ANN", ANN_C, "o"), ("CNN", CNN_C, "s")):
    d = var_df[var_df.family == fam]
    ax.scatter(d.parameters / 1000, d["val_accuracy_%"], s=70, color=col, marker=mk,
               edgecolor="white", linewidth=1.5, label=f"{fam} variants", zorder=3)
    for _, r in d.iterrows():
        short = r.variant.split(":")[0]
        lab = short + (f"  <- {r.selected_as}" if r.selected_as else "")
        dy = -12 if short == "v2" else -3
        ax.annotate(lab, (r.parameters / 1000, r["val_accuracy_%"]), xytext=(7, dy),
                    textcoords="offset points", fontsize=8,
                    color=INK if r.selected_as else INK2,
                    fontweight="bold" if r.selected_as else "normal")
ax.set_xlabel("Parameters (thousands)"); ax.set_ylabel("Validation accuracy (%)")
ax.set_xlim(50, 1050)
ax.set_title("Fig 8. Accuracy vs model size - every variant the two teams trained")
ax.legend(frameon=False, loc="lower right")
save("Fig08_accuracy_vs_parameters_all_variants.png")

# Fig 9 - compute per image
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.barh(["Model B - CNN", "Model A - ANN"], [cnn_macs / 1e6, ann_macs / 1e6], color=[CNN_C, ANN_C], height=0.55)
for i, v in enumerate([cnn_macs / 1e6, ann_macs / 1e6]):
    ax.text(v + 0.2, i, f"{v:.2f} M", va="center", fontsize=10)
ax.set_xlabel("Multiply-add operations per image (millions)"); ax.set_xlim(0, 22)
ax.set_title(f"Fig 9. Compute per prediction - CNN needs ~{cnn_macs / ann_macs:.0f}x more")
ax.grid(axis="y", visible=False)
save("Fig09_compute_per_image.png")

# Fig 10 - robustness of Model B
fig, ax = plt.subplots(figsize=(8.5, 3.8))
conds = list(robust.index)
yb = robust["C. Deeper + augmentation"].values * 100
yv = robust["B. Deeper CNN"].values * 100
y1 = robust["A. Baseline"].values * 100
xx = np.arange(len(conds))
ax.plot(xx, yb, "-o", color=CNN_C, lw=2, ms=8, label="Model B - CNN final (with augmentation)")
ax.plot(xx, yv, "--s", color="#6250d6", lw=2, ms=8, label="CNN v2 - same network, no augmentation")
ax.plot(xx, y1, ":^", color="#8a8984", lw=2, ms=8, label="CNN v1 - simple CNN, no augmentation")
ax.axhline(ann["val_accuracy"] * 100, color=ANN_C, lw=1.5, ls="-.",
           label="Model A - ANN on original digits only (97.80%); not tested on shifts/rotations")
for i, v in enumerate(yb):
    ax.text(i, v + 1.2, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(xx, conds); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(60, 102.5)
ax.set_title("Fig 10. Robustness to shifted / rotated digits (ANN was not tested)")
ax.legend(frameon=False, loc="lower left", fontsize=8.5)
save("Fig10_robustness_shift_rotation.png")

# Fig 11 - scorecard
fig, ax = plt.subplots(figsize=(8.5, 3.8))
sc = score[score.Criterion != "TOTAL"].iloc[::-1]
yy = np.arange(len(sc))
ax.barh(yy, sc["Weight_%"], color=[CNN_C if w == "B" else ANN_C for w in sc.Winner], height=0.6)
ax.set_yticks(yy, sc.Criterion)
for y, wgt, win in zip(yy, sc["Weight_%"], sc.Winner):
    ax.text(wgt + 0.4, y, f"{wgt}%  > {'B (CNN)' if win == 'B' else 'A (ANN)'}", va="center", fontsize=9)
ax.set_xlim(0, 36); ax.set_xlabel("Weight of criterion (%)"); ax.grid(axis="y", visible=False)
ax.set_title(f"Fig 11. Weighted scorecard - Model B {score.iloc[-1]['Model B points']} / "
             f"Model A {score.iloc[-1]['Model A points']}")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=CNN_C, label="won by Model B - CNN"), Patch(color=ANN_C, label="won by Model A - ANN")],
          frameon=False, loc="lower right")
save("Fig11_decision_scorecard.png")

# Fig 12 - CNN learning curve (zoomed), for the overfitting discussion
fig, ax = plt.subplots(figsize=(8, 3.6))
h = cnn_hist
ax.plot(h.epoch, h.accuracy * 100, color=CNN_C, lw=2, alpha=0.5, label="Model B training")
ax.plot(h.epoch, h.val_accuracy * 100, color=CNN_C, lw=2, label="Model B validation")
ax.axhline(ann["val_accuracy"] * 100, color=ANN_C, lw=1.5, ls="-.", label="Model A final validation (97.80%)")
ax.set_ylim(96, 100); ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)  - axis starts at 96")
ax.set_title("Fig 12. CNN learning curve vs the ANN's final score (epoch 1 off-scale)")
ax.legend(frameon=False, loc="lower right")
save("Fig12_cnn_learning_curve_vs_ann.png")

# ---------------------------------------------------------------------------
# 12. Copy the source figures used as evidence
# ---------------------------------------------------------------------------
copies = {
    os.path.join(ANN_DIR, "ann_confusion_matrix.png"): "Task3_ANN_confusion_matrix.png",
    os.path.join(ANN_DIR, "ann_learning_curves.png"): "Task3_ANN_learning_curves.png",
    os.path.join(ANN_DIR, "ann_misclassified.png"): "Task3_ANN_misclassified_examples.png",
    os.path.join(ANN_DIR, "ann_experiments_val_accuracy.png"): "Task3_ANN_variants_val_accuracy.png",
    os.path.join(CNN_FIG, "fig05_final_training_history.png"): "Task4_CNN_final_training_history.png",
    os.path.join(CNN_FIG, "fig06_confusion_matrix.png"): "Task4_CNN_confusion_matrix.png",
    os.path.join(CNN_FIG, "fig08_misclassified.png"): "Task4_CNN_misclassified_examples.png",
    os.path.join(CNN_FIG, "fig11_robustness.png"): "Task4_CNN_robustness_test.png",
    os.path.join(CNN_FIG, "fig03_training_curves_all.png"): "Task4_CNN_training_curves_all_versions.png",
}
for s, d in copies.items():
    shutil.copy(s, os.path.join(SRC, d))

print("Integrity checks:")
print(pd.DataFrame(checks).to_string(index=False))
print("\nz =", round(z, 2), "p =", p_value)
print(headline.to_string(index=False))
print(per_class.round(4).to_string(index=False))
print(top_df.to_string(index=False))
print(conf_tab.to_string(index=False))
print(score.to_string(index=False))
print("ANN MACs", ann_macs, "CNN MACs", cnn_macs)
