"""Predict from a CSV using artifacts of an explicit completed run."""
import argparse
import json
from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
from .preprocessing import LAB
from .checkpoint import load_mlp
from .evaluate import predict as predict_mlp


def predict_csv(run, input_path, model_name='mlp'):
    manifest = json.loads((run / 'run.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'success':
        raise ValueError('Run must be successful before inference.')
    directory = run / 'models'
    schema = json.loads((directory / 'schema.json').read_text(encoding='utf-8'))
    frame = pd.read_csv(input_path)
    X = frame[schema['features']].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError('Input features must be finite.')
    X = joblib.load(directory / 'scaler.joblib').transform(X).astype('float32')
    if model_name == 'mlp':
        model = load_mlp(directory / 'mlp.pt')
    else:
        model = joblib.load(directory / f'{model_name}.joblib')
    result = frame.copy()
    result['prediction_1000_usd'] = predict_mlp(model, X) if model_name == 'mlp' else model.predict(X)
    result['prediction_usd'] = result['prediction_1000_usd'] * 1000
    result['run_id'] = run.name
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--model',default='mlp',choices=['mlp','linear_regression','decision_tree','random_forest'])
    args=parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}_mlp_(?:comparison|quick)(?:_\d{2,})?',args.run_id):
        parser.error('Invalid run ID.')
    destination=Path(args.output)
    if destination.resolve() == Path(args.input).resolve() or destination.exists():
        parser.error('Output must be a new file, different from the input.')
    result=predict_csv(LAB / 'results' / args.run_id,args.input,args.model)
    destination.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(destination,index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
