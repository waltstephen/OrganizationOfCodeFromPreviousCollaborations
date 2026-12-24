"""CCG: Rare-Label Prediction via Neural SEM-Driven Causal Game."""
import os

# requirements.txt pins transformers<5: 5.x replaces model layers with kernels downloaded from the HF hub,
# whose network trust check crashed runs. USE_HUB_KERNELS=NO keeps the plain PyTorch layers even if a
# newer transformers is ever installed.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
