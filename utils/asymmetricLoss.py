import torch


class AsymmetricLoss(torch.nn.Module):
    def __init__(self, gamma_neg=1.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super(AsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, inputs, targets):
        # Clip predictions to stabilize training
        inputs = torch.clamp(inputs, min=self.clip, max=1.0 - self.clip)

        # Calculate positive and negative losses
        positive_loss = -targets * torch.log(inputs + self.eps) * torch.pow(1 - inputs, self.gamma_pos)
        negative_loss = -(1 - targets) * torch.log(1 - inputs + self.eps) * torch.pow(inputs, self.gamma_neg)

        # Combine losses
        loss = positive_loss + negative_loss
        return loss.mean()