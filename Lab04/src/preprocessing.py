"""Boston Housing loading and train-only preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

LAB = Path(__file__).resolve().parents[1]
FEATURES = ['crim', 'zn', 'indus', 'chas', 'nox', 'rm', 'age', 'dis', 'rad', 'tax', 'ptratio', 'b', 'lstat']
TARGET = 'medv'


def load_data(csv_path=None):
    path = Path(csv_path) if csv_path else LAB / 'Data/raw/BostonHousing.csv'
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    frame = frame[FEATURES + [TARGET]].apply(pd.to_numeric, errors='raise')
    if np.isinf(frame.to_numpy()).any() or frame[TARGET].isna().any() or len(frame) < 20:
        raise ValueError('Need at least 20 rows, finite targets and no infinite feature values.')
    frame.insert(0, 'row_id', np.arange(len(frame)))
    duplicates = int(frame.duplicated(FEATURES + [TARGET]).sum())
    frame = frame.drop_duplicates(FEATURES + [TARGET])
    # Conflicting duplicate inputs could otherwise occur in multiple splits.
    if frame.duplicated(FEATURES).any():
        raise ValueError('Repeated feature rows have different targets; resolve before splitting.')
    return frame, path, duplicates


def prepare(frame, config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    train, test = train_test_split(frame, test_size=config['test_fraction'], random_state=config['seed'])
    train, validation = train_test_split(train, test_size=config['validation_fraction'], random_state=config['seed'] + 1)
    scaler = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
    ).fit(train[FEATURES])
    frames = dict(train=train, validation=validation, test=test)
    arrays = {}
    for name, part in frames.items():
        part.to_csv(directory / f'{name}.csv', index=False)
        arrays[name] = (scaler.transform(part[FEATURES]).astype('float32'), part[TARGET].to_numpy(dtype='float32'))
    np.savez_compressed(directory / 'scaled.npz', **{f'{name}_{kind}': pair[i] for name, pair in arrays.items() for i, kind in enumerate(['X','y'])})
    return frames, arrays, scaler


def export_processed(directory, arrays, frames, run_id):
    """Export readable feature matrices with labels and source-row identifiers."""
    import json

    directory.mkdir(parents=True, exist_ok=True)
    for split, (X, y) in arrays.items():
        frames[split].to_csv(directory / f"{split}.csv", index=False)
        scaled = pd.DataFrame(X, columns=FEATURES)
        scaled.insert(0, "row_id", frames[split]["row_id"].to_numpy())
        scaled[TARGET] = y
        scaled.to_csv(directory / f"{split}_scaled.csv", index=False)
    np.savez_compressed(
        directory / "scaled.npz",
        **{f"{split}_{kind}": pair[index]
           for split, pair in arrays.items() for index, kind in enumerate(("X", "y"))},
    )
    (directory / "metadata.json").write_text(json.dumps({
        "run_id": run_id, "features": FEATURES, "target": TARGET,
        "target_unit": "1000 USD", "preprocessing_fit_split": "train",
        "rows": {split: len(part) for split, part in frames.items()},
        "note": "Only feature columns are imputed and standardized; target and row_id retain their meaning.",
    }, indent=2) + "\n", encoding="utf-8")
