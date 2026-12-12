import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score


def tail_evidence(sorted_reference, scores):
    reference = np.asarray(sorted_reference, dtype=np.float32)
    values = np.asarray(scores, dtype=np.float32)
    ranks = np.searchsorted(reference, values, side="right")
    return -np.log((len(reference) - ranks + 1.0) / (len(reference) + 1.0))


def continuous_rank(evidence, labels, *, seed, max_pairs=200000):
    """Uniform replacement pairs; validation AP selects continuous candidates."""
    evidence = np.asarray(evidence, dtype=np.float64)
    labels = np.asarray(labels)
    if evidence.shape != (len(labels), 3) or not np.isfinite(evidence).all():
        raise ValueError("Fusion requires finite three-column validation evidence.")
    attack, normal = evidence[labels == 1], evidence[labels == 0]
    if not len(attack) or not len(normal) or not 1 <= max_pairs <= 200000:
        raise ValueError("Both validation classes and 1..200000 pairs are required.")
    rng = np.random.default_rng(seed)
    pairs = (
        attack[rng.integers(len(attack), size=max_pairs)]
        - normal[rng.integers(len(normal), size=max_pairs)]
    )

    def simplex(logits):
        values = np.r_[logits, 0.0]
        weights = np.exp(values - values.max())
        return weights / weights.sum()

    def objective(logits):
        weights = simplex(logits)
        margin = pairs @ weights
        gradient = pairs.T @ (-expit(-margin)) / len(pairs)
        return float(np.logaddexp(0.0, -margin).mean()), (
            weights * (gradient - weights @ gradient)
        )[:2]

    result = minimize(
        objective, np.log([2.0, 1.0]), method="L-BFGS-B", jac=True,
        options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-8},
    )
    learned = simplex(result.x)

    def candidate(weights):
        ap = float(average_precision_score(labels, evidence @ weights))
        ratio = float(weights[1:].sum() / max(weights[0], 1e-15))
        return ap, ratio, weights

    candidates = [candidate(learned)]
    auxiliary = learned[1:].sum()
    directions = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    if auxiliary > 1e-10:
        directions.insert(0, learned[1:] / auxiliary)
    for direction in directions:
        scores = evidence[:, 1:] @ direction

        def negative_ap(ratio):
            return -float(average_precision_score(labels, evidence[:, 0] + ratio * scores))

        fit = minimize_scalar(
            negative_ap, bounds=(0.0, 2.0), method="bounded",
            options={"maxiter": 48, "xatol": 1e-3},
        )
        ratio, ap = min(
            [(0.0, -negative_ap(0.0)), (2.0, -negative_ap(2.0)), (float(fit.x), -float(fit.fun))],
            key=lambda item: (-item[1], item[0]),
        )
        weights = np.r_[1.0, ratio * direction] / (1.0 + ratio)
        candidates.append((ap, ratio, weights))
    best_ap, _, weights = min(candidates, key=lambda item: (-item[0], item[1]))
    reconstruction_ap = average_precision_score(labels, evidence[:, 0])
    return np.array([1.0, 0.0, 0.0]) if best_ap + 1e-12 < reconstruction_ap else weights
