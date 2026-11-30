# major_project

## Contents

- Dataset/benchmark_results.csv: source benchmark; read-only input to training.
- model_runtime/: standalone ANC estimator shared by notebook, training script, and backend.
- metrics_calculator.py: local notebook metric collector.
- requirements.txt: notebook, EDA, and training dependencies.
- modelbert/: generated models, label mappings, embedding cache, and evaluation metrics. Binary files are gitignored.
- train_bge_anc.py: reproducible training entry point.
- BGE_Base_ANC_Train.ipynb: lightweight Jupyter runner for the training script.
- BGE_Base_ANC_Final_Local.ipynb: detailed interactive notebook supplied separately; save it in this folder.

## Local training

From the repository root:

    pip install -r major_project/requirements.txt
    python major_project/train_bge_anc.py

Or open BGE_Base_ANC_Final_Local.ipynb in Jupyter/VS Code and run all cells. The notebook discovers this folder and dataset automatically and does not import the backend.

The ANC estimator is imported from model_runtime.anc_model. Do not define the estimator inside a notebook cell: that stores joblib objects under __main__ and makes them harder for the backend to load.
