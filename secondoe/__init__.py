"""
2ndOE-MIL — second-order embedding-based multiple instance learning.

Reference implementation for "Second-Order Embedding-Based MIL with Spatial
Transcriptomic Supervision for Nephropathology Diagnosis" (SIBGRAPI 2026).

Pipeline
--------
1. Spot-aligned histology patches are encoded by a frozen UNI ViT-L backbone
   into 1024-d visual embeddings.
2. An MLP regressor, supervised by spatially resolved gene expression, maps
   each visual embedding to a 20-d marker vector (8 ATN-like, 12 fibrosis-like).
3. The predicted marker vector is used as the sole MIL instance feature and
   aggregated by ABMIL / CLAM-SB / CLAM-MB for slide-level AKI vs. CKD
   classification.

Spatial transcriptomics is used only as training-time supervision: inference
requires a whole-slide image alone.
"""

__version__ = "1.0.0"
