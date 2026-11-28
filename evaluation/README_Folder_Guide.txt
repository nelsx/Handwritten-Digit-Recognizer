TASK 5 - MODEL EVALUATION AND SELECTION
Handwritten Digit Recognizer | Group 3 | November 2026

Compares Model A (ANN, Task 3) with Model B (CNN, Task 4) and selects the better one.

RESULT: Model B - the CNN is selected (99.52% vs 97.80% validation accuracy, 40 vs 185 errors).


FOLDER CONTENTS
---------------------------------------------------------------------------
00_README_Folder_Guide.txt                  this file

01_Written_Analysis/                        (plain text)
  01_Comparative_Analysis.txt               the full comparison, criterion by criterion
  02_Model_Selection_Justification.txt      scorecard and reasons for choosing the CNN
  03_Final_Recommendation.txt               the decision + notes for Sections 6 and 7
  04_Tools_Used_and_Challenges.txt          tools, and problems we met and how we solved them

02_Comparison_Tables/                       (CSV, plus one Excel workbook with all of them)
  00_data_integrity_checks.csv              proof both models were scored on the same data
  01_headline_metrics_comparison.csv        accuracy, precision, recall, F1, loss, errors
  01b_significance_test.csv                 z-test showing the gap is not chance
  02_per_digit_metrics_comparison.csv       precision / recall / F1 / errors for each digit
  03a_confusion_matrix_ModelA_ANN.csv       ANN confusion matrix (transcribed from Task 3 PNG)
  03b_confusion_matrix_ModelB_CNN.csv       CNN confusion matrix
  03c_confusion_difference_ANN_minus_CNN.csv  cell-by-cell difference
  04_most_common_confusions.csv             top digit mix-ups for both models
  05_overfitting_underfitting.csv           train vs validation, gap, epochs, verdict
  06_architecture_and_complexity.csv        layers, parameters, compute per image
  07_training_time_and_cost.csv             training time, inference time, cost
  08_robustness_shift_rotation.csv          accuracy on shifted / rotated digits
  09_cnn_confidence_check.csv               CNN confidence on right vs wrong answers
  10_all_trained_variants.csv               every ANN and CNN variant both teams trained
  11_decision_scorecard.csv                 weighted scorecard used for the final choice
  Task5_All_Comparison_Tables.xlsx          all tables above, one sheet each

03_Figures/                                 (PNG, made by the Task 5 script)
  Fig01_headline_metrics_ANN_vs_CNN.png
  Fig02_misclassified_count_ANN_vs_CNN.png
  Fig03_per_digit_precision_recall_f1.png
  Fig04_errors_per_digit.png
  Fig05_confusion_matrices_side_by_side.png
  Fig06_top_confusions.png
  Fig07_overfitting_gap.png
  Fig08_accuracy_vs_parameters_all_variants.png
  Fig09_compute_per_image.png
  Fig10_robustness_shift_rotation.png
  Fig11_decision_scorecard.png
  Fig12_cnn_learning_curve_vs_ann.png

04_Code/
  task5_model_comparison.py                 regenerates every table and figure from the
                                            Task 3 and Task 4 output files

05_Source_Figures_from_Task3_and_Task4/     original figures referenced as evidence
  Task3_*.png  (ANN: confusion matrix, learning curves, misclassified digits, variants)
  Task4_*.png  (CNN: confusion matrix, training history, misclassified digits,
                robustness test, training curves of all versions)


NAMING
---------------------------------------------------------------------------
Model A = ANN (Task 3, final variant D).
Model B = CNN (Task 4, final version "C_deep_cnn_augmented").
Task 4's three CNN versions are called CNN v1 / v2 / v3 here to avoid clashing with A/B.


NOT AVAILABLE FROM TASK 3 (marked "not recorded" / "not tested" in all files)
---------------------------------------------------------------------------
- ANN training time
- ANN robustness test on shifted / rotated digits
- ANN per-image predictions and saved model file (so no paired McNemar test)
