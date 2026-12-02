import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__(); self.gamma = float(gamma)
    def forward(self, logits, target):
        log_pt = F.log_softmax(logits, dim=1).gather(1, target.view(-1,1)).squeeze(1)
        pt = log_pt.exp()
        return (((1.0 - pt).clamp_min(0) ** self.gamma) * (-log_pt)).mean()

class BSCEGRALoss(nn.Module):
    """BSCE-GRA-style uncertainty-weighted CE. Weight is detached (stop-gradient).

    w_i = ||one_hot(y_i)-softmax(logits_i)||_p^gamma; loss = mean(stopgrad(w_i)*CE_i).
    This follows the paper's uncertainty-weighted-gradient principle and official repo's
    BSCELossGra family; parameters must be reported because variants exist in the repo.
    """
    def __init__(self, gamma=1.0, norm=2.0):
        super().__init__(); self.gamma=float(gamma); self.norm=float(norm)
    def forward(self, logits, target):
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(target.view(-1), num_classes=logits.shape[1]).to(dtype=probs.dtype)
        uncertainty = torch.linalg.vector_norm(one_hot - probs, ord=self.norm, dim=1).pow(self.gamma)
        ce = F.cross_entropy(logits, target.view(-1), reduction='none')
        return (uncertainty.detach() * ce).mean()

def make_loss(name, config):
    if name == 'ce': return nn.CrossEntropyLoss()
    if name == 'focal': return FocalLoss(config['focal_gamma'])
    if name == 'bsce_gra': return BSCEGRALoss(config['bsce_gamma'], config['bsce_norm'])
    raise ValueError(f'未知损失: {name}')
