# major_project

## Contents

- Dataset/benchmark_results.csv: source benchmark; read-only input to training.
- model_runtime/: standalone ANC estimator shared by notebook, training script, and backend.
- modelbert/: generated models, label mappings, embeddings cache, and evaluation metrics. This directory is gitignored.
- train_bge_anc.py: script entry point for repeatable training.
- BGE_Base_ANC_Train.ipynb: lightweight Jupyter entry point that runs the training script.
- BGE_Base_ANC_Final_Local.ipynb: detailed interactive local notebook; use the standalone notebook file supplied with this project and save it here.

## Local training

Run from the repository root:

    pip install -r backend/requirements.txt
    python major_project/train_bge_anc.py

Or open BGE_Base_ANC_Final_Local.ipynb in Jupyter/VS Code and run all cells. The notebook discovers this folder and dataset automatically and does not import the backend.

The ANC estimator is imported from model_runtime.anc_model. Do not reintroduce an ANC class defined inside a notebook cell, because that serializes joblib models under __main__ and makes backend loading unreliable.
