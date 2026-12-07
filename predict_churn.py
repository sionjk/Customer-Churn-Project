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
    """Return one prediction row per customer using an already fitted model.

    frame is a pandas table containing the original predictor columns. bundle
    is the saved dictionary with the pipeline, feature names, and cutoff.
    The returned table includes scores, 0/1 predictions, and optional IDs.
    Missing predictor columns raise an error; missing cells are handled by
    the pipeline's previously learned imputation rules. Nothing is retrained.
    """
    # Select the saved feature order and normalize types exactly as in training.
    X = prepare_inputs(frame, bundle['features'])
    # Column 1 is the score for Churn=1. These are not calibrated future risks.
    probability = bundle['pipeline'].predict_proba(X)[:, 1]
    # Keep output rows aligned with the input, even without a CustomerID column.
    result = pd.DataFrame({'record_number': np.arange(1, len(frame) + 1)})
    if 'CustomerID' in frame:
        result['CustomerID'] = frame.CustomerID.to_numpy()
    result['churn_score'] = probability
    result['threshold'] = bundle['threshold']
    # Reuse the cutoff selected during training; do not tune it on new customers.
    result['predicted_Churn'] = (probability >= bundle['threshold']).astype(int)
    return result


def main():
    """Read command-line options, load the saved model, and write predictions.

    Accept CSV or XLSX input; --sheet selects the Excel worksheet. --output
    defaults to a Git-ignored local folder and replaces that CSV if it exists.
    This workflow does not change the source data or the saved model.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--sheet', default='E Comm', help='Excel sheet name; unused for CSV.')
    parser.add_argument('--model', type=Path, default=PROJECT / 'results/final_model/final_model.joblib')
    parser.add_argument('--output', type=Path, default=PROJECT / 'results/final_model/local/new_predictions.csv')
    args = parser.parse_args()
    # joblib files are executable Python artifacts; load your own generated bundle.
    bundle = joblib.load(args.model)
    # Saved sklearn objects depend on the library version used to create them.
    if sklearn.__version__ != bundle['sklearn_version']:
        raise RuntimeError(f'Model was saved with scikit-learn {bundle["sklearn_version"]}; use requirements.txt.')
    if args.input.suffix.lower() == '.csv':
        frame = pd.read_csv(args.input)
    elif args.input.suffix.lower() == '.xlsx':
        frame = pd.read_excel(args.input, sheet_name=args.sheet, engine='openpyxl')
    else:
        raise ValueError('Use a .csv or .xlsx input file.')
    predictions = score_frame(frame, bundle)
    # Export results without adding pandas' internal row index as another field.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f'Scored {len(predictions)} records with {bundle["metadata"]["family"]}.')
    print(f'Cutoff: {bundle["threshold"]:.3f}; saved to {args.output}')
    print('Scores are model estimates, not verified individual churn probabilities.')


if __name__ == '__main__':
    main()
