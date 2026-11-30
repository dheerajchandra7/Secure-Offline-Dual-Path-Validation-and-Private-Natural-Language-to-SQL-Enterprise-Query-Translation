# Generated model artifacts

This directory is created by the BGE-Base + ANC training notebook or train_bge_anc.py.

Expected classifier files:
- BGE_Base_Embeddings_Level_MLP_model.pkl
- BGE_Base_Embeddings_Level_QDA_model.pkl
- BGE_Base_Embeddings_Level_GBM_model.pkl
- BGE_Base_Embeddings_Level_Proposed_model.pkl
- BGE_Base_Embeddings_Execution_Success_MLP_model.pkl
- BGE_Base_Embeddings_Execution_Success_QDA_model.pkl
- BGE_Base_Embeddings_Execution_Success_GBM_model.pkl
- BGE_Base_Embeddings_Execution_Success_Proposed_model.pkl

Expected label mappings:
- labels_Level.npy
- labels_Execution_Success.npy

Additional outputs include evaluation_metrics.json and the raw-query BGE embedding cache X_BGE_Base_Embeddings_NL_Query_raw_v2.pkl.

Binary model files, arrays, caches, and generated evaluation outputs are intentionally gitignored. Transfer the required model .pkl and labels .npy files to private deployment storage using the directory layout in DEPLOYMENT.md.
