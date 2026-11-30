# BGE-Base ANC runtime artifacts

This directory is intentionally kept free of committed model binaries.

Run `BGE_Base_ANC_Train_Test_Only.ipynb` with the working directory set to `major_project/`. The notebook writes these runtime files here:

- `BGE_Base_Embeddings_{Level|Execution_Success}_{MLP|QDA|GBM|Proposed}_model.pkl`
- `labels_Level.npy`
- `labels_Execution_Success.npy`
- `X_BGE_Base_Embeddings_NL_Query_only.pkl` (embedding cache)

The backend requires the matching classifier and label file. Store generated files in a persistent, private artifact volume for deployment; do not commit them to the source repository.
