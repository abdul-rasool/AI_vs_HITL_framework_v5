from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
)
import torch
import numpy as np


def _evaluate(model, test_loader, threshold):
    preds, labels, scores = [], [], []
    model.eval()
    with torch.no_grad():
        for batch_features, batch_labels in test_loader:
            outputs = model(batch_features)
            preds.extend((outputs > threshold).float().numpy())
            labels.extend(batch_labels.numpy())
            scores.extend(outputs.numpy())
    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, zero_division=1)
    recall = recall_score(labels, preds, zero_division=1)
    f1 = f1_score(labels, preds, zero_division=1)
    auroc = roc_auc_score(labels, scores)
    return accuracy, precision, recall, f1, auroc, preds, labels, scores


def _roc_curve_auc(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    return roc_auc, fpr, tpr


def _pr_curve_auc(y_true, y_score):
    precision, recall, thresold = precision_recall_curve(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)
    return pr_auc, precision, recall


def calculate_optimal_threshold(y_true, y_scores):
    """
    Calculate optimal threshold for G-mean and Youden's Index using ROC curve
    read more @ https://doi.org/10.1016/B978-0-12-809633-8.20351-8

    G-mean formula:
    G-mean = sqrt(TPR * (1 - FPR))

    Youden's Index formula:
    Youden's Index = TPR - FPR

    Args:
    y_true: Actual binary labels.
    y_scores: Predicted probabilities.

    Returns:
    gmeans_threshold: Optimal threshold based on G-mean.
    youden_threshold: Optimal threshold based on Youden's Index.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)

    gmeans = np.sqrt(tpr * (1 - fpr))
    gmeans_threshold = thresholds[np.argmax(gmeans)]

    youden_index = tpr - fpr
    youden_threshold = thresholds[np.argmax(youden_index)]

    return gmeans_threshold, youden_threshold


def gmean_threshold(y_true, y_probs):
    """
    Find the threshold that maximizes the G-mean (sqrt(TPR * TNR)) from the ROC curve.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    gmeans = np.sqrt(tpr * (1 - fpr))
    optimal_threshold = thresholds[np.argmax(gmeans)]
    return optimal_threshold


def youden_index_threshold(y_true, y_probs):
    """
    Find the threshold that maximizes Youden's index (TPR - FPR) from the ROC curve.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    youden_index = tpr - fpr
    optimal_threshold = thresholds[np.argmax(youden_index)]
    return optimal_threshold


def accuracy_threshold(y_true, y_probs):
    """
    Find the threshold that maximizes accuracy (TP + TN) / (TP + TN + FP + FN).
    """
    thresholds = np.arange(0.0, 1.1, 0.01)
    accuracies = [
        accuracy_score(y_true, (y_probs > threshold).astype(int))
        for threshold in thresholds
    ]
    optimal_threshold = thresholds[np.argmax(accuracies)]
    return optimal_threshold


def brier_threshold(y_true, y_probs):
    """
    Find the threshold that minimizes the Brier score (mean squared error of probabilities).
    """
    thresholds = np.arange(0.0, 1.1, 0.01)
    brier_scores = [
        brier_score_loss(y_true, (y_probs > threshold).astype(int))
        for threshold in thresholds
    ]
    optimal_threshold = thresholds[np.argmin(brier_scores)]
    return optimal_threshold


def f1_threshold(y_true, y_probs):
    """
    Find the threshold that maximizes the F1 score (2 * (Precision * Recall) / (Precision + Recall)).
    """
    thresholds = np.arange(0.0, 1.1, 0.01)
    f1_scores = [
        f1_score(y_true, (y_probs > threshold).astype(int)) for threshold in thresholds
    ]
    optimal_threshold = thresholds[np.argmax(f1_scores)]
    return optimal_threshold
