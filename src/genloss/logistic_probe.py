"""Deterministic full-dimensional multinomial logistic representation probes."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def class_indices(
    labels: torch.Tensor,
    classes: torch.Tensor,
) -> torch.Tensor:
    indices = torch.searchsorted(classes, labels.long())
    if torch.any(indices >= len(classes)):
        raise ValueError("Probe labels fall outside the source class set.")
    if not torch.equal(classes[indices], labels.long()):
        raise ValueError("Probe labels fall outside the source class set.")
    return indices


def fit_multinomial_logistic_layers(
    train_states: torch.Tensor,
    train_labels: torch.Tensor,
    *,
    device: torch.device,
    l2_strength: float,
    max_iter: int,
    max_eval: int,
    history_size: int,
    tolerance_grad: float,
    tolerance_change: float,
) -> dict[str, Any]:
    """Fit one independent convex softmax probe at every representation layer."""

    train_x = train_states.to(device=device, dtype=torch.float32)
    labels = train_labels.to(device=device, dtype=torch.long)
    classes = torch.unique(labels, sorted=True)
    if len(classes) != 20:
        raise ValueError(f"Expected 20 count classes, got {classes.tolist()}")
    y = class_indices(labels, classes)
    _, n_layers, hidden_size = train_x.shape
    feature_mean = train_x.mean(dim=0, keepdim=True)
    feature_std = train_x.std(
        dim=0,
        unbiased=False,
        keepdim=True,
    ).clamp_min(1e-5)
    train_z = (train_x - feature_mean) / feature_std

    weights = []
    biases = []
    train_accuracy = []
    train_nll = []
    weight_norm = []
    gradient_inf_norm = []
    optimizer_iterations = []
    optimizer_function_evaluations = []
    closure_calls = []
    final_objectives = []

    for layer in range(n_layers):
        layer_x = train_z[:, layer, :]
        weight = torch.zeros(
            hidden_size,
            len(classes),
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )
        bias = torch.zeros(
            len(classes),
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )
        optimizer = torch.optim.LBFGS(
            [weight, bias],
            lr=1.0,
            max_iter=max_iter,
            max_eval=max_eval,
            tolerance_grad=tolerance_grad,
            tolerance_change=tolerance_change,
            history_size=history_size,
            line_search_fn="strong_wolfe",
        )
        calls = 0

        def closure() -> torch.Tensor:
            nonlocal calls
            optimizer.zero_grad(set_to_none=True)
            logits = layer_x @ weight + bias
            loss = F.cross_entropy(logits, y)
            loss = loss + 0.5 * l2_strength * weight.square().sum()
            loss.backward()
            calls += 1
            return loss

        optimizer.step(closure)
        final_objective = closure().detach()
        state = optimizer.state.get(weight, {})
        with torch.no_grad():
            logits = layer_x @ weight + bias
            predictions = logits.argmax(dim=-1)
            accuracy = (predictions == y).float().mean()
            nll = F.cross_entropy(logits, y)
            layer_weight_norm = torch.linalg.vector_norm(weight)
            layer_gradient = torch.maximum(
                weight.grad.detach().abs().max(),
                bias.grad.detach().abs().max(),
            )

        weights.append(weight.detach())
        biases.append(bias.detach())
        train_accuracy.append(accuracy)
        train_nll.append(nll)
        weight_norm.append(layer_weight_norm)
        gradient_inf_norm.append(layer_gradient)
        optimizer_iterations.append(int(state.get("n_iter", max_iter)))
        optimizer_function_evaluations.append(
            int(state.get("func_evals", calls))
        )
        closure_calls.append(calls)
        final_objectives.append(final_objective)
        del optimizer, weight, bias

    return {
        "weight": torch.stack(weights, dim=0),
        "bias": torch.stack(biases, dim=0),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "classes": classes,
        "train_accuracy": torch.stack(train_accuracy),
        "train_nll": torch.stack(train_nll),
        "weight_norm": torch.stack(weight_norm),
        "gradient_inf_norm": torch.stack(gradient_inf_norm),
        "per_layer_optimizer_iterations": optimizer_iterations,
        "per_layer_optimizer_function_evaluations": (
            optimizer_function_evaluations
        ),
        "per_layer_closure_calls_including_final_audit": closure_calls,
        "per_layer_final_objective": torch.stack(final_objectives),
        "optimizer_iterations": max(optimizer_iterations),
        "optimizer_function_evaluations": max(
            optimizer_function_evaluations
        ),
        "closure_calls_including_final_audit": sum(closure_calls),
        "final_joint_objective": float(torch.stack(final_objectives).sum()),
        "l2_strength": l2_strength,
    }


def evaluate_multinomial_logistic_layers(
    fit: dict[str, Any],
    states: torch.Tensor,
    labels: torch.Tensor,
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Evaluate fitted source probes without changing any fitted parameter."""

    test_x = states.to(device=device, dtype=torch.float32)
    test_y = class_indices(
        labels.to(device=device, dtype=torch.long),
        fit["classes"],
    )
    test_z = (test_x - fit["feature_mean"]) / fit["feature_std"]
    with torch.no_grad():
        logits = (
            torch.einsum("nlp,lpc->nlc", test_z, fit["weight"])
            + fit["bias"]
        )
        predictions = logits.argmax(dim=-1)
        expanded_y = test_y[:, None].expand(test_x.shape[0], test_x.shape[1])
        accuracy = (predictions == expanded_y).float().mean(dim=0)
        nll = F.cross_entropy(
            logits.permute(0, 2, 1),
            expanded_y,
            reduction="none",
        ).mean(dim=0)
        confidence = logits.softmax(dim=-1).amax(dim=-1).mean(dim=0)
    return {
        "accuracy": accuracy,
        "nll": nll,
        "mean_max_probability": confidence,
    }
