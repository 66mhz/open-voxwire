"""Voice training: teach the speech model your own voice.

Record prompted sentences (`dataset.py`), fine-tune Parakeet on them on a CUDA
machine (`finetune.py`), convert the result back to the format the Mac app
loads (`nemo_to_mlx.py`). Guide: docs/voice-training.md.

Every module here keeps its heavy imports (torch, NeMo) inside functions, so
importing the package on a machine without them is harmless.
"""
