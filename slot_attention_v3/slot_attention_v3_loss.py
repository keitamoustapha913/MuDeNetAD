

from typing import Optional, Tuple, Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F



def full_feature_prediction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = F.layer_norm(pred.float(), (pred.size(-1),))
    target = F.layer_norm(target.detach().float(), (target.size(-1),))
    return F.mse_loss(pred, target) + (1.0 - F.cosine_similarity(pred, target, dim=-1).mean())
