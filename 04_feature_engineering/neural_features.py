"""Neural feature extractors used in the development-set comparisons."""

import torch
import torch.nn as nn


SEED = 42
torch.manual_seed(SEED)


class NeuralEmbedder(nn.Module):
    """用于开发集特征比较的简单全连接嵌入网络。"""

    def __init__(self, in_dim, latent_dim=20, mode="ae"):
        super().__init__()
        self.mode = mode
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        if mode == "vae":
            self.mu = nn.Linear(latent_dim, latent_dim)
            self.logvar = nn.Linear(latent_dim, latent_dim)
        if mode in ("ae", "dae", "vae", "sup"):
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 128),
                nn.ReLU(),
                nn.Linear(128, in_dim),
            )
        if mode == "sup":
            self.classifier = nn.Linear(latent_dim, 3)

    def encode(self, x):
        z = self.encoder(x)
        if self.mode == "vae":
            return self.mu(z), self.logvar(z)
        return z

    def forward(self, x):
        # VAE 返回重建值、均值和方差；监督模式额外返回分类结果。
        if self.mode == "vae":
            mu, logvar = self.encode(x)
            eps = torch.randn_like(mu)
            z = mu + torch.exp(0.5 * logvar) * eps
            return self.decoder(z), mu, logvar
        z = self.encode(x)
        if self.mode == "sup":
            return self.decoder(z), self.classifier(z), z
        return self.decoder(z), z


def neural_features(X, y, mode, epochs=200):
    """训练网络并返回编码层特征。"""
    model = NeuralEmbedder(X.shape[1], mode=mode)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss()
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    model.train()
    # 不同模式对应普通 AE、去噪 AE、VAE 和监督 AE。
    for _ in range(epochs):
        opt.zero_grad()
        if mode == "vae":
            recon, mu, logvar = model(Xt)
            loss = mse(recon, Xt) + 0.1 * torch.mean(
                0.5 * (logvar.exp() + mu.pow(2) - 1 - logvar)
            )
        elif mode == "dae":
            noisy = Xt + 0.2 * torch.randn_like(Xt)
            recon, _ = model(noisy)
            loss = mse(recon, Xt)
        elif mode == "sup":
            recon, logits, _ = model(Xt)
            loss = mse(recon, Xt) + ce(logits, yt)
        else:
            recon, _ = model(Xt)
            loss = mse(recon, Xt)
        loss.backward()
        opt.step()
    # 推理阶段只取编码层输出作为特征。
    model.eval()
    with torch.no_grad():
        if mode == "vae":
            mu, _ = model.encode(Xt)
            z = mu
        else:
            z = model.encode(Xt)
    return z.numpy()
