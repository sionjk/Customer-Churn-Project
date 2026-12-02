"""Score a CSV or Excel file with the saved final pipeline and frozen threshold.

Example, from the project directory:
python predict_churn.py --input "new_customers.csv"
python predict_churn.py --input "data/raw/E Commerce Dataset.xlsx" --sheet "E Comm"

The input needs the saved model's predictor columns. CustomerID and Churn, if
present, are not model inputs. This script does not fit or change the model.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from final_model import prepare_inputs

PROJECT = Path(__file__).resolve().parent


def score_frame(frame, bundle):
    X = prepare_inputs(frame, bundle['features'])
    probability = bundle['pipeline'].predict_proba(X)[:, 1]
    result = pd.DataFrame({'record_number': np.arange(1, len(frame) + 1)})
    if 'CustomerID' in frame:
        result['CustomerID'] = frame.CustomerID.to_numpy()
    result['churn_score'] = probability
    result['threshold'] = bundle['threshold']
    result['predicted_Churn'] = (probability >= bundle['threshold']).astype(int)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--sheet', default='E Comm', help='Excel sheet name; unused for CSV.')
    parser.add_argument('--model', type=Path, default=PROJECT / 'results/final_model/final_model.joblib')
    parser.add_argument('--output', type=Path, default=PROJECT / 'results/final_model/local/new_predictions.csv')
    args = parser.parse_args()
    # joblib files are executable Python artifacts; load your own generated bundle.
    bundle = joblib.load(args.model)
    if sklearn.__version__ != bundle['sklearn_version']:
        raise RuntimeError(f'Model was saved with scikit-learn {bundle["sklearn_version"]}; use requirements.txt.')
    if args.input.suffix.lower() == '.csv':
        frame = pd.read_csv(args.input)
    elif args.input.suffix.lower() == '.xlsx':
        frame = pd.read_excel(args.input, sheet_name=args.sheet, engine='openpyxl')
    else:
        raise ValueError('Use a .csv or .xlsx input file.')
    predictions = score_frame(frame, bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f'Scored {len(predictions)} records with {bundle["metadata"]["family"]}.')
    print(f'Cutoff: {bundle["threshold"]:.3f}; saved to {args.output}')
    print('Scores are model estimates, not verified individual churn probabilities.')


if __name__ == '__main__':
    main()
