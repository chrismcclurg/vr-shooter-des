import os

from src.gnn.common import CallbackManager, build_opt, ensure_tensor, get_acc, get_acc_random, log, make_weighted_loss

# Allow selecting model via environment variable, fallback to model03
_model_choice = os.getenv("SHOOTER_MODEL", "model03")

if _model_choice == "model03":
    from .model03.model import create_model, get_info, neighbor_probs, test, train, validate
else:
    raise ImportError(f"Unknown model choice: {_model_choice}")

__all__ = ["train", "validate", "test", "create_model", "get_info", "neighbor_probs"]
