import torch
import torch.nn.functional as F


def predictive_loss(pred1, z2, pred2, z1, loss_type='mse'):
    if loss_type == 'smooth_l1':
        return 0.5 * (F.smooth_l1_loss(pred1, z2) + F.smooth_l1_loss(pred2, z1))
    if loss_type == 'cosine':
        return 0.5 * ((1 - F.cosine_similarity(pred1, z2, dim=-1)).mean() + (1 - F.cosine_similarity(pred2, z1, dim=-1)).mean())
    return 0.5 * (F.mse_loss(pred1, z2) + F.mse_loss(pred2, z1))
