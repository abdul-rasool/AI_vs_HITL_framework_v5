import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from .dataset import AutismDataset
from .model import LSTMAutismClassifier
from .evaluate import _evaluate
from .statistics_utils import (
    proportion_confidence_interval,
    bootstrap_metric_ci,
    mean_confidence_interval,
)


def k_fold_cross_validation(
    features,
    labels,
    learning_rate=0.001,
    k=5,
    num_epochs=50,
    batch_size=16,
    threshold=0.5,
    return_mean_metrics=False,
    save_dir=None,
    debug=False,
):
    """
    Perform k-fold cross-validation for training and evaluating an LSTM model.

    Args:
    features (numpy array): Input features (e.g., facial expression data).
    labels (numpy array): Corresponding labels.
    learning_rate (float): Learning rate for optimizer, default is 0.001.
    k (int): Number of folds, default is 5.
    hidden_size (int): Number of hidden units, default is 64.
    num_epochs (int): Number of epochs for training, default is 50.
    batch_size (int): Batch size for training, default is 16.
    return_mean_metrics (bool): Whether to return mean metrics, default is False.
    debug (bool): If True, print additional debug information, default is False.

    Returns:
    dict: Cross-validation results with per-fold metrics, predictions, confusion matrices,
          aggregate metrics, and confidence intervals.
    dict (optional): Mean metrics (mean and 95% CI) if return_mean_metrics is True.
    """
        
    torch.manual_seed(42)
    np.random.seed(42)

    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    accuracies, precisions, recalls, f1_scores, aurocs = [], [], [], [], []
    fold_preds_list, fold_labels_list, fold_scores_list, fold_confusion_matrices = (
        [],
        [],
        [],
        [],
    )

    for fold, (train_index, val_index) in enumerate(kf.split(features, labels)):
        print(f"Fold {fold + 1}/{k}")

        X_train, X_val = features[train_index], features[val_index]
        y_train, y_val = labels[train_index], labels[val_index]

        train_0, train_1 = len(y_train[y_train == 0]), len(y_train[y_train == 1])
        test_0, test_1 = len(y_val[y_val == 0]), len(y_val[y_val == 1])
        print(
            ">Train: 0=%d, 1=%d, Test: 0=%d, 1=%d" % (train_0, train_1, test_0, test_1)
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
        X_val_scaled = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)

        train_dataset = AutismDataset(X_train_scaled, y_train)
        valid_dataset = AutismDataset(X_val_scaled, y_val)

        model = LSTMAutismClassifier(features.shape[2])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

        loss_fn = nn.BCELoss() # Binary Cross-Entropy loss for binary classification
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        for epoch in range(num_epochs):
            model.train()
            for batch_features, batch_labels in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_features)
                loss = loss_fn(outputs, batch_labels)
                loss.backward()
                optimizer.step()

        accuracy, precision, recall, f1, auroc, fold_preds, fold_labels, fold_scores = (
            _evaluate(model, test_loader, threshold)
        )
        accuracies.append(accuracy)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        aurocs.append(auroc)
        fold_preds_array = np.array(fold_preds)
        fold_labels_array = np.array(fold_labels)
        fold_scores_array = np.array(fold_scores)

        cm = confusion_matrix(fold_labels_array, fold_preds_array, labels=[0, 1])
        fold_confusion_matrices.append(cm)
        fold_preds_list.append(fold_preds_array)
        fold_labels_list.append(fold_labels_array)
        fold_scores_list.append(fold_scores_array)

    results = {
        "accuracy": accuracies,
        "precision": precisions,
        "recall": recalls,
        "f1_score": f1_scores,
        "auroc": aurocs,
        "fold_preds": fold_preds_list,
        "fold_labels": fold_labels_list,
        "fold_scores": fold_scores_list,
    }

    # Aggregate confusion matrices
    aggregate_cm = np.sum(fold_confusion_matrices, axis=0) if fold_confusion_matrices else np.zeros((2, 2), dtype=int)
    row_sums = aggregate_cm.sum(axis=1, keepdims=True)
    normalized_cm = np.divide(
        aggregate_cm, row_sums, out=np.zeros_like(aggregate_cm, dtype=float), where=row_sums != 0
    )

    all_labels = np.concatenate(fold_labels_list) if fold_labels_list else np.array([])
    all_preds = np.concatenate(fold_preds_list) if fold_preds_list else np.array([])
    all_scores = np.concatenate(fold_scores_list) if fold_scores_list else np.array([])

    overall_accuracy = accuracy_score(all_labels, all_preds) if len(all_labels) else np.nan
    overall_sensitivity = recall_score(all_labels, all_preds, zero_division=0) if len(all_labels) else np.nan
    tn, fp, fn, tp = aggregate_cm.ravel() if aggregate_cm.size == 4 else (0, 0, 0, 0)
    specificity_denom = tn + fp
    overall_specificity = tn / specificity_denom if specificity_denom > 0 else np.nan
    overall_f1 = f1_score(all_labels, all_preds, zero_division=0) if len(all_labels) else np.nan
    overall_auroc = roc_auc_score(all_labels, all_scores) if len(np.unique(all_labels)) > 1 else np.nan

    confidence_intervals = {
        "accuracy": proportion_confidence_interval(int((all_labels == all_preds).sum()), len(all_labels))
        if len(all_labels)
        else {"metric": np.nan, "ci_lower": np.nan, "ci_upper": np.nan},
        "sensitivity": proportion_confidence_interval(int(tp), int(tp + fn)) if (tp + fn) > 0 else {"metric": np.nan, "ci_lower": np.nan, "ci_upper": np.nan},
        "specificity": proportion_confidence_interval(int(tn), int(tn + fp)) if (tn + fp) > 0 else {"metric": np.nan, "ci_lower": np.nan, "ci_upper": np.nan},
        "f1_score": bootstrap_metric_ci(
            all_labels,
            metric_fn=lambda yt, yp, ys=None: f1_score(yt, yp, zero_division=0),
            y_pred=all_preds,
        )
        if len(all_labels)
        else {"metric": np.nan, "ci_lower": np.nan, "ci_upper": np.nan},
        "auroc": bootstrap_metric_ci(
            all_labels,
            metric_fn=lambda yt, yp, ys: roc_auc_score(yt, ys),
            y_score=all_scores,
        )
        if len(np.unique(all_labels)) > 1
        else {"metric": np.nan, "ci_lower": np.nan, "ci_upper": np.nan},
    }

    mean_metrics = {
        "accuracy": mean_confidence_interval(accuracies),
        "precision": mean_confidence_interval(precisions),
        "recall": mean_confidence_interval(recalls),
        "f1_score": mean_confidence_interval(f1_scores),
        "auroc": mean_confidence_interval(aurocs),
    }

    results.update(
        {
            "confusion_matrices": {
                "per_fold": fold_confusion_matrices,
                "aggregate": aggregate_cm,
                "normalized": normalized_cm,
            },
            "overall_metrics": {
                "accuracy": overall_accuracy,
                "sensitivity": overall_sensitivity,
                "specificity": overall_specificity,
                "f1_score": overall_f1,
                "auroc": overall_auroc,
            },
            "confidence_intervals": confidence_intervals,
        }
    )

    if debug:
        print("\n===============================")
        print(f"Training set: {len(X_train)}")
        print(f"Testing set: {len(X_val)}")
        print("===============================")

        print(f"\n{'=' * 20} Cross-Validation Results (on Testing set) {'=' * 20}")
        for metric, value in mean_metrics.items():
            mean = value["mean"]
            lower = value["ci_lower"]
            upper = value["ci_upper"]
            print(f"{metric}: mean={mean:.4f}, 95% CI [{lower:.4f}, {upper:.4f}]")
        print("\nAggregate confusion matrix (counts):\n", aggregate_cm)
        print("Aggregate confusion matrix (row-normalized):\n", normalized_cm)
        print("Overall metrics:", results["overall_metrics"])

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(save_dir, "cv_fold_outputs.npz"),
            fold_preds=fold_preds_list,
            fold_labels=fold_labels_list,
            fold_scores=fold_scores_list,
        )
        summary = {
            "overall_metrics": results["overall_metrics"],
            "confidence_intervals": confidence_intervals,
            "aggregate_confusion_matrix": aggregate_cm.tolist(),
            "normalized_confusion_matrix": normalized_cm.tolist(),
            "per_fold_metrics": {
                "accuracy": accuracies,
                "precision": precisions,
                "recall": recalls,
                "f1_score": f1_scores,
                "auroc": aurocs,
            },
        }
        with open(os.path.join(save_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved CV fold outputs to {save_dir}/cv_fold_outputs.npz")
        print(f"Saved summary (metrics, CIs, confusion matrices) to {save_dir}/summary.json")

    if return_mean_metrics:
        return results, mean_metrics
    else:
        return results
