from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from src.vectorize import EmailFeaturePipeline


def _sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _compute_balanced_weights(y: np.ndarray) -> np.ndarray:
    n_total = float(len(y))
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    w_pos = n_total / (2.0 * max(n_pos, 1.0))
    w_neg = n_total / (2.0 * max(n_neg, 1.0))
    return np.where(y == 1, w_pos, w_neg)


class BalancedLogisticRegression:
    """L2-regularized balanced Logistic Regression trained via L-BFGS-B."""

    def __init__(self, C: float = 2.0, max_iter: int = 300) -> None:
        self.C = C
        self.max_iter = max_iter
        self.coef_: np.ndarray = np.empty((1, 0), dtype=np.float64)
        self.intercept_: float = 0.0

    def fit(self, X: csr_matrix, y: np.ndarray) -> "BalancedLogisticRegression":
        _, n_features = X.shape
        sample_weights = _compute_balanced_weights(y)
        weight_sum = float(np.sum(sample_weights))
        reg = 1.0 / (self.C * weight_sum)
        y_float = y.astype(np.float64)

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            logits = X @ w + b
            log_1_exp = np.logaddexp(0.0, logits)
            loss = float(np.sum(sample_weights * (log_1_exp - y_float * logits)) / weight_sum)
            loss += 0.5 * reg * float(np.dot(w, w))

            probs = _sigmoid(logits)
            diff = sample_weights * (probs - y_float) / weight_sum
            grad_w = np.asarray(X.T @ diff).ravel() + reg * w
            grad_b = float(np.sum(diff))
            return loss, np.concatenate([grad_w, [grad_b]])

        x0 = np.zeros(n_features + 1, dtype=np.float64)
        res = minimize(
            objective,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-8},
        )
        self.coef_ = res.x[:-1].reshape(1, -1)
        self.intercept_ = float(res.x[-1])
        return self

    def predict_proba(self, X: csr_matrix) -> np.ndarray:
        logits = X @ self.coef_[0] + self.intercept_
        p1 = _sigmoid(logits)
        return np.column_stack([1.0 - p1, p1])


class MultinomialNaiveBayes:
    """Closed-form Multinomial Naive Bayes over non-negative sparse features."""

    def __init__(self, alpha: float = 0.2) -> None:
        self.alpha = alpha
        self.class_log_prior_: np.ndarray = np.zeros(2, dtype=np.float64)
        self.feature_log_prob_: np.ndarray = np.empty((2, 0), dtype=np.float64)
        self.coef_: np.ndarray = np.empty((1, 0), dtype=np.float64)

    def fit(self, X: csr_matrix, y: np.ndarray) -> "MultinomialNaiveBayes":
        n_samples, _ = X.shape
        pos_mask = y == 1
        neg_mask = y == 0

        n_neg = max(float(np.sum(neg_mask)), 1.0)
        n_pos = max(float(np.sum(pos_mask)), 1.0)
        self.class_log_prior_ = np.asarray([math.log(n_neg / n_samples), math.log(n_pos / n_samples)])

        neg_counts = np.asarray(X[neg_mask].sum(axis=0)).ravel() + self.alpha
        pos_counts = np.asarray(X[pos_mask].sum(axis=0)).ravel() + self.alpha

        neg_log_prob = np.log(neg_counts / np.sum(neg_counts))
        pos_log_prob = np.log(pos_counts / np.sum(pos_counts))

        self.feature_log_prob_ = np.vstack([neg_log_prob, pos_log_prob])
        self.coef_ = (pos_log_prob - neg_log_prob).reshape(1, -1)
        return self

    def predict_proba(self, X: csr_matrix) -> np.ndarray:
        jll = X @ self.feature_log_prob_.T + self.class_log_prior_
        max_jll = np.max(jll, axis=1, keepdims=True)
        exp_jll = np.exp(jll - max_jll)
        return exp_jll / np.sum(exp_jll, axis=1, keepdims=True)


class CalibratedLinearSVM:
    """L2-regularized squared-hinge Linear SVM with Platt sigmoid probability calibration."""

    def __init__(self, C: float = 1.0, max_iter: int = 300) -> None:
        self.C = C
        self.max_iter = max_iter
        self.coef_: np.ndarray = np.empty((1, 0), dtype=np.float64)
        self.intercept_: float = 0.0
        self.platt_a_: float = 1.0
        self.platt_b_: float = 0.0

    def fit(self, X: csr_matrix, y: np.ndarray) -> "CalibratedLinearSVM":
        _, n_features = X.shape
        sample_weights = _compute_balanced_weights(y)
        weight_sum = float(np.sum(sample_weights))
        reg = 1.0 / (self.C * weight_sum)
        y_signed = np.where(y == 1, 1.0, -1.0)

        def svm_objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            scores = X @ w + b
            margins = 1.0 - y_signed * scores
            active = np.maximum(0.0, margins)
            loss = float(np.sum(sample_weights * (active ** 2)) / weight_sum) + 0.5 * reg * float(np.dot(w, w))

            coeff = -2.0 * sample_weights * active * y_signed / weight_sum
            grad_w = np.asarray(X.T @ coeff).ravel() + reg * w
            grad_b = float(np.sum(coeff))
            return loss, np.concatenate([grad_w, [grad_b]])

        x0 = np.zeros(n_features + 1, dtype=np.float64)
        res = minimize(
            svm_objective,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-8},
        )
        self.coef_ = res.x[:-1].reshape(1, -1)
        self.intercept_ = float(res.x[-1])

        raw_scores = X @ self.coef_[0] + self.intercept_
        y_float = y.astype(np.float64)

        def platt_obj(ab: np.ndarray) -> tuple[float, np.ndarray]:
            a, b_p = ab[0], ab[1]
            z = a * raw_scores + b_p
            loss = float(np.mean(np.logaddexp(0.0, z) - y_float * z)) + 1e-4 * (a * a + b_p * b_p)
            p = _sigmoid(z)
            diff = (p - y_float) / len(y_float)
            grad_a = float(np.dot(diff, raw_scores)) + 2e-4 * a
            grad_b = float(np.sum(diff)) + 2e-4 * b_p
            return loss, np.asarray([grad_a, grad_b])

        platt_res = minimize(platt_obj, np.asarray([1.0, 0.0]), jac=True, method="L-BFGS-B")
        self.platt_a_ = float(platt_res.x[0])
        self.platt_b_ = float(platt_res.x[1])
        return self

    def predict_proba(self, X: csr_matrix) -> np.ndarray:
        raw_scores = X @ self.coef_[0] + self.intercept_
        p1 = _sigmoid(self.platt_a_ * raw_scores + self.platt_b_)
        return np.column_stack([1.0 - p1, p1])


class EmailDetectorModel:
    """End-to-end picklable pipeline wrapping EmailFeaturePipeline + Classifier."""

    def __init__(self, features: EmailFeaturePipeline, classifier: Any) -> None:
        self.features = features
        self.classifier = classifier

    def fit(self, records: list[dict[str, Any]], y: np.ndarray) -> "EmailDetectorModel":
        X = self.features.fit_transform(records)
        self.classifier.fit(X, y)
        return self

    def predict_proba(self, records: list[dict[str, Any]]) -> np.ndarray:
        X = self.features.transform(records)
        return self.classifier.predict_proba(X)
