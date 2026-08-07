"""Loss, perplexity, and accuracy plots shared by the CLI and external trainers."""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path


DEFAULT_HYPERPARAMETER_KEYS: list[str] = [
    "device",
    "dtype",
    "vocab_size",
    "context_length",
    "num_layers",
    "num_loops",
    "model_type",
    "d_model",
    "num_heads",
    "d_ff",
    "batch_size",
    "lr_max",
    "lr_min",
    "warmup_iters",
    "cosine_iters",
    "weight_decay",
    "grad_clip",
    "seed",
    "task",
]


def format_hyperparameter_legend_title(
    hyperparameters: dict,
    key_names: list[str] | None = None,
    *,
    wrap_width: int = 36,
) -> str:
    """Build a narrow, multi-line legend title from hyperparameter key/value pairs."""
    if key_names is None:
        key_names = DEFAULT_HYPERPARAMETER_KEYS
    model_type = hyperparameters.get("model_type", "plain")
    is_looped = model_type == "looped"
    is_mlp = model_type == "mlp"

    lines: list[str] = []
    for name in key_names:
        if name not in hyperparameters:
            continue
        if name == "num_layers" and is_looped:
            continue
        if name == "num_loops" and not is_looped:
            continue
        if name in ("num_heads", "theta") and is_mlp:
            continue
        if name == "num_loops":
            entry = f"loops={hyperparameters[name]}"
        elif name == "model_type" and is_mlp:
            entry = "model=mlp"
        else:
            entry = f"{name}={hyperparameters[name]}"
        lines.extend(textwrap.wrap(entry, width=wrap_width) or [entry])
    return "\n".join(lines)


def loss_to_perplexity(loss: float) -> float:
    """Map cross-entropy loss (nats) to perplexity."""
    if not math.isfinite(loss):
        return float("nan")
    return math.exp(loss)


def _import_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _load_hyperparameters(hyperparameters_path: Path) -> dict:
    if not hyperparameters_path.exists():
        return {}
    with open(hyperparameters_path) as f:
        return json.load(f)


def _hyperparameter_sidebar(fig, ax, text: str) -> None:
    if not text:
        return
    fig.text(
        1.02,
        0.5,
        text,
        transform=ax.transAxes,
        fontsize=8,
        va="center",
        ha="left",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )


def _series(metrics: dict[str, list], key: str) -> list[float]:
    if key in metrics:
        return [float(v) for v in metrics[key]]
    return []


def _train_loss_series(metrics: dict[str, list]) -> list[float]:
    if metrics.get("train_batch_loss"):
        return _series(metrics, "train_batch_loss")
    return _series(metrics, "train_loss")


def _train_ppl_series(metrics: dict[str, list], train_loss: list[float]) -> list[float]:
    if metrics.get("train_batch_perplexity"):
        return _series(metrics, "train_batch_perplexity")
    if metrics.get("train_perplexity"):
        return _series(metrics, "train_perplexity")
    return [loss_to_perplexity(v) for v in train_loss]


def _train_acc_series(metrics: dict[str, list]) -> list[float]:
    if metrics.get("train_batch_accuracy"):
        return _series(metrics, "train_batch_accuracy")
    return _series(metrics, "train_accuracy")


def write_loss_and_perplexity_plot(
    metrics: dict[str, list],
    metrics_path: Path,
    hyperparameters_path: Path,
    *,
    hyperparameter_keys: list[str] | None = None,
) -> Path | None:
    """Write loss.png with loss (top) and perplexity (bottom) subplots."""
    try:
        plt = _import_matplotlib()
        import numpy as np
    except Exception as exc:
        print(f"Skipping loss/perplexity plot: could not import matplotlib ({exc})")
        return None

    if not metrics.get("iteration"):
        print("Skipping loss/perplexity plot: no metrics logged yet.")
        return None

    hyperparameters = _load_hyperparameters(hyperparameters_path)
    hyperparameter_text = format_hyperparameter_legend_title(
        hyperparameters,
        hyperparameter_keys,
    )

    iterations = np.array(metrics["iteration"], dtype=int)
    train_loss = np.array(_train_loss_series(metrics), dtype=float)
    val_loss = np.array(metrics["val_loss"], dtype=float)
    test_short_loss = np.array(_series(metrics, "test_short_loss"), dtype=float)
    test_long_loss = np.array(_series(metrics, "test_long_loss"), dtype=float)

    train_ppl = np.array(_train_ppl_series(metrics, train_loss.tolist()), dtype=float)
    val_ppl = np.array(
        _series(metrics, "val_perplexity")
        or [loss_to_perplexity(v) for v in val_loss],
        dtype=float,
    )
    test_short_ppl = np.array(
        _series(metrics, "test_short_perplexity")
        or [loss_to_perplexity(v) for v in test_short_loss],
        dtype=float,
    )
    test_long_ppl = np.array(
        _series(metrics, "test_long_perplexity")
        or [loss_to_perplexity(v) for v in test_long_loss],
        dtype=float,
    )

    train_label = "train batch loss" if metrics.get("train_batch_loss") else "train loss"

    fig, (ax_loss, ax_ppl) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    ax_loss.plot(
        iterations,
        train_loss,
        marker="o",
        linewidth=2.5,
        color="#ff4d6d",
        label=train_label,
    )
    if np.isfinite(val_loss).any():
        valid_mask = np.isfinite(val_loss)
        ax_loss.plot(
            iterations[valid_mask],
            val_loss[valid_mask],
            marker="s",
            linewidth=2.5,
            color="#00b4d8",
            label="val loss (same len)",
        )
    if len(test_short_loss) and np.isfinite(test_short_loss).any():
        short_mask = np.isfinite(test_short_loss)
        ax_loss.plot(
            iterations[short_mask],
            test_short_loss[short_mask],
            marker="D",
            linewidth=2.0,
            linestyle="-.",
            color="#9b72cf",
            label="test short loss (33-64)",
        )
    if len(test_long_loss) and np.isfinite(test_long_loss).any():
        long_mask = np.isfinite(test_long_loss)
        ax_loss.plot(
            iterations[long_mask],
            test_long_loss[long_mask],
            marker="^",
            linewidth=2.0,
            linestyle="--",
            color="#f4a261",
            label="test long loss (65-128)",
        )

    if len(train_loss):
        hyperparameter_text += "\n"
        hyperparameter_text += f"\n{train_label}: {train_loss[-1]:.4f}"
        if np.isfinite(val_loss).any():
            valid_mask = np.isfinite(val_loss)
            hyperparameter_text += f"\nVal loss: {val_loss[valid_mask][-1]:.4f}"
        if len(test_short_loss) and np.isfinite(test_short_loss).any():
            short_mask = np.isfinite(test_short_loss)
            hyperparameter_text += f"\nTest short: {test_short_loss[short_mask][-1]:.4f}"
        if len(test_long_loss) and np.isfinite(test_long_loss).any():
            long_mask = np.isfinite(test_long_loss)
            hyperparameter_text += f"\nTest long: {test_long_loss[long_mask][-1]:.4f}"
        if np.isfinite(train_ppl[-1]):
            hyperparameter_text += f"\nTrain ppl: {train_ppl[-1]:.2f}"
        if np.isfinite(val_ppl).any():
            valid_mask = np.isfinite(val_ppl)
            hyperparameter_text += f"\nVal ppl: {val_ppl[valid_mask][-1]:.2f}"
        if len(test_short_ppl) and np.isfinite(test_short_ppl).any():
            short_mask = np.isfinite(test_short_ppl)
            hyperparameter_text += f"\nTest short ppl: {test_short_ppl[short_mask][-1]:.2f}"
        if len(test_long_ppl) and np.isfinite(test_long_ppl).any():
            long_mask = np.isfinite(test_long_ppl)
            hyperparameter_text += f"\nTest long ppl: {test_long_ppl[long_mask][-1]:.2f}"

    ax_loss.set_ylabel("Loss")
    ax_loss.set_title(f"Training run: {metrics_path.parent.name}")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="upper right", fontsize=9)

    ax_ppl.plot(
        iterations,
        train_ppl,
        marker="o",
        linewidth=2.5,
        color="#ff4d6d",
        label="train batch ppl" if metrics.get("train_batch_perplexity") else "train perplexity",
    )
    if np.isfinite(val_ppl).any():
        valid_mask = np.isfinite(val_ppl)
        ax_ppl.plot(
            iterations[valid_mask],
            val_ppl[valid_mask],
            marker="s",
            linewidth=2.5,
            color="#00b4d8",
            label="val perplexity",
        )
    if len(test_short_ppl) and np.isfinite(test_short_ppl).any():
        short_mask = np.isfinite(test_short_ppl)
        ax_ppl.plot(
            iterations[short_mask],
            test_short_ppl[short_mask],
            marker="D",
            linewidth=2.0,
            linestyle="-.",
            color="#9b72cf",
            label="test short ppl (33-64)",
        )
    if len(test_long_ppl) and np.isfinite(test_long_ppl).any():
        long_mask = np.isfinite(test_long_ppl)
        ax_ppl.plot(
            iterations[long_mask],
            test_long_ppl[long_mask],
            marker="^",
            linewidth=2.0,
            linestyle="--",
            color="#f4a261",
            label="test long ppl (65-128)",
        )

    ax_ppl.set_xlabel("Iteration")
    ax_ppl.set_ylabel("Perplexity")
    ax_ppl.grid(True, alpha=0.3)
    ax_ppl.legend(loc="upper right", fontsize=9)

    _hyperparameter_sidebar(fig, ax_loss, hyperparameter_text)
    fig.tight_layout(rect=[0.0, 0.0, 0.76, 1.0])
    loss_path = metrics_path.with_name("loss.png")
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return loss_path


def write_accuracy_plot(
    metrics: dict[str, list],
    metrics_path: Path,
    hyperparameters_path: Path,
    *,
    hyperparameter_keys: list[str] | None = None,
) -> Path | None:
    """Write accuracy.png when train/val accuracy series are present."""
    has_train_acc = bool(metrics.get("train_batch_accuracy") or metrics.get("train_accuracy"))
    has_val_acc = bool(metrics.get("val_accuracy"))
    has_test_short_acc = bool(metrics.get("test_short_accuracy"))
    has_test_long_acc = bool(metrics.get("test_long_accuracy"))
    if not (has_train_acc or has_val_acc or has_test_short_acc or has_test_long_acc):
        return None

    if not metrics.get("iteration"):
        return None

    try:
        plt = _import_matplotlib()
        import numpy as np
    except Exception as exc:
        print(f"Skipping accuracy plot: could not import matplotlib ({exc})")
        return None

    hyperparameters = _load_hyperparameters(hyperparameters_path)
    hyperparameter_text = format_hyperparameter_legend_title(
        hyperparameters,
        hyperparameter_keys,
    )

    iterations = np.array(metrics["iteration"], dtype=int)
    train_acc = np.array(_train_acc_series(metrics), dtype=float)
    val_acc = np.array(metrics.get("val_accuracy", []), dtype=float)
    test_short_acc = np.array(_series(metrics, "test_short_accuracy"), dtype=float)
    test_long_acc = np.array(_series(metrics, "test_long_accuracy"), dtype=float)
    train_acc_label = (
        "train batch accuracy" if metrics.get("train_batch_accuracy") else "train accuracy"
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    if len(train_acc):
        ax.plot(
            iterations[: len(train_acc)],
            train_acc,
            marker="o",
            linewidth=2.5,
            color="#2a9d8f",
            label=train_acc_label,
        )
        hyperparameter_text += "\n"
        hyperparameter_text += f"\n{train_acc_label}: {train_acc[-1]:.4f}"

    if len(val_acc) and np.isfinite(val_acc).any():
        valid_mask = np.isfinite(val_acc)
        ax.plot(
            iterations[: len(val_acc)][valid_mask],
            val_acc[valid_mask],
            marker="s",
            linewidth=2.5,
            color="#e9c46a",
            label="val accuracy",
        )
        hyperparameter_text += f"\nVal acc: {val_acc[valid_mask][-1]:.4f}"

    if len(test_short_acc) and np.isfinite(test_short_acc).any():
        short_mask = np.isfinite(test_short_acc)
        ax.plot(
            iterations[: len(test_short_acc)][short_mask],
            test_short_acc[short_mask],
            marker="D",
            linewidth=2.0,
            linestyle="-.",
            color="#9b72cf",
            label="test short acc (33-64)",
        )
        hyperparameter_text += f"\nTest short acc: {test_short_acc[short_mask][-1]:.4f}"

    if len(test_long_acc) and np.isfinite(test_long_acc).any():
        long_mask = np.isfinite(test_long_acc)
        ax.plot(
            iterations[: len(test_long_acc)][long_mask],
            test_long_acc[long_mask],
            marker="^",
            linewidth=2.0,
            linestyle="--",
            color="#f4a261",
            label="test long acc (65-128)",
        )
        hyperparameter_text += f"\nTest long acc: {test_long_acc[long_mask][-1]:.4f}"

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"Accuracy: {metrics_path.parent.name}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    _hyperparameter_sidebar(fig, ax, hyperparameter_text)
    fig.tight_layout(rect=[0.0, 0.0, 0.76, 1.0])
    accuracy_path = metrics_path.with_name("accuracy.png")
    fig.savefig(accuracy_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return accuracy_path


def write_training_plots(
    metrics: dict[str, list],
    metrics_path: Path,
    hyperparameters_path: Path,
    *,
    hyperparameter_keys: list[str] | None = None,
    announce: bool = False,
) -> list[Path]:
    """Update loss.png (with perplexity) and accuracy.png (if logged)."""
    written: list[Path] = []
    loss_path = write_loss_and_perplexity_plot(
        metrics,
        metrics_path,
        hyperparameters_path,
        hyperparameter_keys=hyperparameter_keys,
    )
    if loss_path is not None:
        written.append(loss_path)
    accuracy_path = write_accuracy_plot(
        metrics,
        metrics_path,
        hyperparameters_path,
        hyperparameter_keys=hyperparameter_keys,
    )
    if accuracy_path is not None:
        written.append(accuracy_path)
    if announce and written:
        for path in written:
            print(f"Updated plot: {path.resolve()}")
    return written


# Backward-compatible alias used by older call sites.
write_loss_plot = write_training_plots
