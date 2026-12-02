"""Plot saved results without refitting models."""
import json
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def generate(run):
    figures = run / 'figures'
    figures.mkdir(exist_ok=True)
    history = pd.read_csv(run / 'evaluation/mlp_history.csv')
    fig = Figure(figsize=(8,4), layout='tight')
    ax = fig.subplots()
    ax.plot(history.epoch, history.train_mse, label='Train')
    ax.plot(history.epoch, history.validation_mse, label='Validation')
    chosen = json.loads((run / 'evaluation/selection.json').read_text())['mlp']['best_epoch']
    ax.axvline(chosen, linestyle='--', color='grey', label=f'Selected epoch {chosen}')
    ax.set(xlabel='Epoch', ylabel='MSE (1,000 USD)^2', title='MLP learning curve')
    ax.legend()
    fig.savefig(figures / 'learning_curve.png', dpi=150)
    frame = pd.read_csv(run / 'evaluation/metrics.csv')
    for name in frame.model:
        predictions = pd.read_csv(run / f'evaluation/{name}_predictions.csv')
        fig = Figure(figsize=(10,4), layout='tight')
        left, right = fig.subplots(1,2)
        left.scatter(predictions.actual, predictions.predicted, s=4, alpha=.3)
        low = min(predictions.actual.min(), predictions.predicted.min())
        high = max(predictions.actual.max(), predictions.predicted.max())
        left.plot([low, high], [low, high], '--', color='grey')
        left.set(xlabel='Actual (1,000 USD)', ylabel='Predicted (1,000 USD)', title=name)
        right.scatter(predictions.predicted, predictions.actual-predictions.predicted, s=4, alpha=.3)
        right.axhline(0, color='grey')
        right.set(xlabel='Predicted', ylabel='Actual - predicted', title='Residuals')
        fig.savefig(figures / f'{name}_predictions.png', dpi=150)
    extra = []
    # Each panel has its own units, so squared error is not mixed with price error.
    fig = Figure(figsize=(12, 4), layout="tight")
    for ax, metric in zip(fig.subplots(1, 3), ("rmse", "mae", "r2")):
        values = frame[metric]
        bars = ax.bar(frame.model, values)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
        ax.tick_params(axis="x", labelrotation=35)
        ax.set(title=metric.upper(), ylabel="1,000 USD" if metric != "r2" else "R squared")
        ax.axhline(0, color="grey", linewidth=.7)
        ax.margins(y=.2)
    fig.savefig(figures / "metrics_comparison.png", dpi=150)
    extra.append(("metrics_comparison.png", "Compare test RMSE, MAE and R squared."))

    fig = Figure(figsize=(11, 4), layout="tight")
    left, right = fig.subplots(1, 2)
    residuals = []
    for name in frame.model:
        data = pd.read_csv(run / f"evaluation/{name}_predictions.csv")
        residual = data.actual - data.predicted
        residuals.append(np.abs(residual).to_numpy())
        left.hist(residual, bins=20, alpha=.4, label=name)
    left.axvline(0, linestyle="--", color="grey")
    left.set(title="Test residual distributions", xlabel="Actual - predicted (1,000 USD)", ylabel="Samples")
    left.legend(fontsize=7)
    right.boxplot(residuals, tick_labels=frame.model, showfliers=True)
    right.tick_params(axis="x", labelrotation=35)
    right.set(title="Absolute errors", ylabel="1,000 USD")
    fig.savefig(figures / "error_distributions.png", dpi=150)
    extra.append(("error_distributions.png", "Residual signs show underprediction or overprediction; boxes summarize absolute errors."))

    history_fig = Figure(figsize=(8, 4), layout="tight")
    ax = history_fig.subplots()
    ax.plot(history.epoch, history.train_mae, label="Train")
    ax.plot(history.epoch, history.validation_mae, label="Validation")
    ax.axvline(chosen, color="grey", linestyle="--")
    ax.set(title="MLP MAE through training", xlabel="Epoch", ylabel="MAE (1,000 USD)")
    ax.legend()
    history_fig.savefig(figures / "learning_curve_mae.png", dpi=150)
    extra.append(("learning_curve_mae.png", "Track train and validation absolute error; the vertical line marks the retained checkpoint."))

    validation = pd.read_csv(run / "evaluation/validation_metrics.csv")
    fig = Figure(figsize=(9, 4), layout="tight")
    ax = fig.subplots()
    labels = validation.model + "#" + validation.candidate.astype(str)
    bars = ax.bar(labels, np.sqrt(validation.mse))
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.tick_params(axis="x", labelrotation=35)
    ax.set(title="Candidate validation RMSE", ylabel="1,000 USD")
    ax.margins(y=.2)
    fig.savefig(figures / "validation_candidates.png", dpi=150)
    extra.append(("validation_candidates.png", "Candidates are selected using validation, before test evaluation."))

    fig = Figure(figsize=(8, 4), layout="tight")
    ax = fig.subplots()
    ax.bar(labels, validation.fit_seconds)
    ax.tick_params(axis="x", labelrotation=35)
    ax.set(title="Candidate fit time (includes MLP validation monitoring)", ylabel="Seconds")
    fig.savefig(figures / "training_time.png", dpi=150)
    extra.append(("training_time.png", "MLP fit time includes per-epoch validation and early stopping."))

    from .checkpoint import load_mlp
    from .evaluate import predict, metrics
    import joblib
    arrays = np.load(run / "preprocessing/scaled.npz")
    records = []
    for name in frame.model:
        if name == "mean_baseline":
            model = None
        elif name == "mlp":
            model = load_mlp(run / "models/mlp.pt")
        else:
            model = joblib.load(run / "models" / f"{name}.joblib")
        for split in ("train", "validation", "test"):
            X, y = arrays[f"{split}_X"], arrays[f"{split}_y"]
            if name == "mean_baseline":
                predicted = np.full(len(y), arrays["train_y"].mean())
            else:
                predicted = predict(model, X) if name == "mlp" else model.predict(X)
            records.append({"model": name, "split": split, **metrics(y, predicted)})
    arrays.close()
    split_metrics = pd.DataFrame(records)
    split_metrics.to_csv(run / "evaluation/split_metrics.csv", index=False)
    fig = Figure(figsize=(9, 4), layout="tight")
    ax = fig.subplots()
    split_metrics.pivot(index="model", columns="split", values="rmse").plot.bar(ax=ax, rot=30)
    ax.set(title="Retained models across splits", ylabel="RMSE (1,000 USD)")
    fig.savefig(figures / "split_rmse.png", dpi=150)
    extra.append(("split_rmse.png", "Train/validation/test errors use retained models without refitting."))

    lines = ['# Lab04 — PyTorch MLP regression', '',
        'Boston Housing: median owner-occupied home value by area, unit 1,000 USD. Random train/validation/test split; scaler fitted on train only. Models retained after validation selection, no refit. MLP uses the checkpoint with minimum validation MSE.', '',
        '| Model | MSE | RMSE | MAE | R2 |', '|---|---:|---:|---:|---:|']
    for row in frame.itertuples():
        lines.append(f'| {row.model} | {row.mse:.5f} | {row.rmse:.5f} | {row.mae:.5f} | {row.r2:.5f} |')
    lines += ['', 'RMSE/MAE have unit 1,000 USD; MSE has the squared unit. These are historical area-level observations, not current individual-house valuations. Random splits do not measure geographic or future-time generalization. Target values are capped in the source dataset. One seed and a small search do not establish a universal model ranking.', '', '![Learning curve](figures/learning_curve.png)']
    for name in frame.model:
        lines += ['', f'![{name}](figures/{name}_predictions.png)']
    for filename, caption in extra:
        lines += ["", caption, "", f"![{filename}](figures/{filename})"]
    (run / 'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
