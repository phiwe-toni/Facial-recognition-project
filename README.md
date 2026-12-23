# ORL Face Classification

A convolutional neural network experiment for classifying identities in the
ORL (AT&T) face database. The repository includes a notebook and a
command-line training script.

## Dataset

The dataset is not included. Obtain the ORL face database from its
[official page](https://cam-orl.co.uk/facedatabase.html), observe its
distribution terms, and prepare an `ORL_faces.npz` file containing
`trainX`, `trainY`, `testX`, and `testY`. Images are expected to be flattened
112 × 92 grayscale arrays with labels for the same identity classes across
the train and test splits.

Do not use the generated example or unrelated faces as a substitute for the
test dataset. Face data is sensitive; use it only with appropriate permission
and safeguards.

## Run

Python 3.10 to 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python facial_recognition.py --data ORL_faces.npz --epochs 10
```

The script saves `facial_recognition.keras` and `training_history.png` in the
current directory. To run the notebook, open `Facial_recgnition.ipynb` and
run all cells after placing the dataset next to it.

## Limitations

This is a small educational classification experiment, not a production
biometric identification system. Results depend on the exact dataset and
split; evaluate on a held-out, representative dataset before making any
performance claims.
