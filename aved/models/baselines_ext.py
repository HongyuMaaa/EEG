"""External representative EEG baselines & fused multi-expert grouped-convolution accelerators.

Includes:
1. ``BatchedEEGNet``: Fuses M independent EEGNet models into a single grouped-convolution PyTorch graph
   (zero cross-talk between experts, mathematically identical BatchNorm2d & max-norm constraints), giving a
   ~10x wall-clock speedup when training/adapting M=9 subject-bagged LOSO experts on RTX GPUs.
2. ``ShallowConvNet`` (Schirrmeister et al., Human Brain Mapping 2017): classic filter-bank log-bandpower CNN
   adapted to 200 Hz short-window ERPs.
3. ``EEGConformer`` (Song et al., IEEE TNSRE 2023): compact spatio-temporal CNN + Multi-Head Self-Attention
   Transformer backbone with clean feature taps for model-agnostic FPD (Chapter 1) and Co-RAPL-Distill1 (Chapter 2).
4. ``XdawnTSLR`` (Rivet et al., 2009; Barachant et al., IEEE TBME 2012): xDAWN spatial filtering + OAS covariance
   Riemannian Tangent-Space Logistic Regression via ``pyriemann`` and ``scikit-learn``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .eegnet import EEGNet


def _same_pad(length: int) -> nn.ZeroPad2d:
    return nn.ZeroPad2d((length // 2 - 1, length - length // 2, 0, 0))


def cos_distill_loss(student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
    s = F.normalize(student_feat.flatten(1), dim=1, eps=1e-8)
    t = F.normalize(teacher_feat.flatten(1), dim=1, eps=1e-8)
    return (1.0 - (s * t).sum(dim=1)).mean()


class BatchedEEGNet(nn.Module):
    """M completely independent EEGNet models executed in parallel via ``groups=M`` convolutions.

    Input ``x`` has shape ``(B, M, C, T)`` or ``(B, 1, C, T)``.
    Output logits have shape ``(M, B, n_classes)``.
    """

    def __init__(
        self,
        n_experts: int,
        n_channels: int,
        n_times: int,
        n_classes: int = 2,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kern_length: int = 32,
        sep_length: int = 16,
        pool1: int = 4,
        pool2: int = 2,
        dropout: float = 0.5,
        spatial_max_norm: float = 1.0,
        dense_max_norm: float = 0.25,
    ):
        super().__init__()
        M = n_experts
        if F2 != F1 * D:
            raise ValueError(f"EEGNet expects F2 == F1 * D ({F1 * D}), got {F2}")
        self.M = M
        self.F1, self.D, self.F2 = F1, D, F2
        self.n_channels, self.n_times, self.n_classes = n_channels, n_times, n_classes
        self.model_cfg = {
            "F1": F1, "D": D, "F2": F2, "kern_length": kern_length, "sep_length": sep_length,
            "pool1": pool1, "pool2": pool2, "spatial_max_norm": spatial_max_norm,
            "dense_max_norm": dense_max_norm,
        }
        self.dropout_p = dropout
        self.dw_max, self.cls_max = spatial_max_norm, dense_max_norm

        self.pad1 = _same_pad(kern_length)
        self.conv_t = nn.Conv2d(M, M * F1, (1, kern_length), groups=M, bias=False)
        self.bn1 = nn.BatchNorm2d(M * F1)
        self.conv_s = nn.Conv2d(M * F1, M * F1 * D, (n_channels, 1), groups=M * F1, bias=False)
        self.bn2 = nn.BatchNorm2d(M * F1 * D)
        self.act = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, pool1))
        self.drop1 = nn.Dropout(dropout)

        self.pad2 = _same_pad(sep_length)
        self.sep_dw = nn.Conv2d(M * F1 * D, M * F1 * D, (1, sep_length), groups=M * F1 * D, bias=False)
        self.sep_pw = nn.Conv2d(M * F1 * D, M * F2, 1, groups=M, bias=False)
        self.bn3 = nn.BatchNorm2d(M * F2)
        self.pool2 = nn.AvgPool2d((1, pool2))
        self.drop2 = nn.Dropout(dropout)

        with torch.no_grad():
            dummy = EEGNet(n_channels, n_times, n_classes, dropout=dropout, **self.model_cfg)
            self.feat_dim = dummy.classifier.in_features
        self.cls_weight = nn.Parameter(torch.empty(M, n_classes, self.feat_dim))
        self.cls_bias = nn.Parameter(torch.zeros(M, n_classes))
        nn.init.kaiming_uniform_(self.cls_weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(self.feat_dim)
        nn.init.uniform_(self.cls_bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1 and self.M > 1:
            x = x.expand(-1, self.M, -1, -1)
        B = x.shape[0]
        h = self.bn1(self.conv_t(self.pad1(x)))
        h = self.drop1(self.pool1(self.act(self.bn2(self.conv_s(h)))))
        h = self.drop2(self.pool2(self.act(self.bn3(self.sep_pw(self.sep_dw(self.pad2(h)))))))
        h = h.reshape(B, self.M, self.feat_dim)
        return torch.einsum("bmf,mcf->mbc", h, self.cls_weight) + self.cls_bias[:, None, :]

    @torch.no_grad()
    def apply_max_norm(self) -> None:
        for w, c, dims in ((self.conv_s.weight, self.dw_max, (1, 2, 3)),
                           (self.cls_weight, self.cls_max, (2,))):
            norm = torch.linalg.vector_norm(w, dim=dims, keepdim=True).clamp(min=1e-8)
            w.mul_(torch.clamp(c / norm, max=1.0))

    @torch.no_grad()
    def load_from_experts(self, nets: list[EEGNet]) -> None:
        assert len(nets) == self.M
        self.conv_t.weight.copy_(torch.cat([n.block1[1].weight for n in nets], dim=0))
        for dst, getter in (
            (self.bn1, lambda n: n.block1[2]),
            (self.bn2, lambda n: n.block1b[0]),
            (self.bn3, lambda n: n.block2[3]),
        ):
            dst.weight.copy_(torch.cat([getter(n).weight for n in nets], dim=0))
            dst.bias.copy_(torch.cat([getter(n).bias for n in nets], dim=0))
            dst.running_mean.copy_(torch.cat([getter(n).running_mean for n in nets], dim=0))
            dst.running_var.copy_(torch.cat([getter(n).running_var for n in nets], dim=0))
        self.conv_s.weight.copy_(torch.cat([n.spatial.weight for n in nets], dim=0))
        self.sep_dw.weight.copy_(torch.cat([n.block2[1].weight for n in nets], dim=0))
        self.sep_pw.weight.copy_(torch.cat([n.block2[2].weight for n in nets], dim=0))
        self.cls_weight.copy_(torch.stack([n.classifier.weight for n in nets], dim=0))
        self.cls_bias.copy_(torch.stack([n.classifier.bias for n in nets], dim=0))

    @torch.no_grad()
    def extract_expert(self, m: int) -> EEGNet:
        net = EEGNet(self.n_channels, self.n_times, self.n_classes, dropout=self.dropout_p, **self.model_cfg)
        net = net.to(self.conv_t.weight.device)
        F1, F1D, F2 = self.F1, self.F1 * self.D, self.F2
        net.block1[1].weight.copy_(self.conv_t.weight[m * F1:(m + 1) * F1])
        for dst, src, ch in (
            (net.block1[2], self.bn1, F1),
            (net.block1b[0], self.bn2, F1D),
            (net.block2[3], self.bn3, F2),
        ):
            sl = slice(m * ch, (m + 1) * ch)
            dst.weight.copy_(src.weight[sl])
            dst.bias.copy_(src.bias[sl])
            dst.running_mean.copy_(src.running_mean[sl])
            dst.running_var.copy_(src.running_var[sl])
            dst.num_batches_tracked.copy_(src.num_batches_tracked)
        net.spatial.weight.copy_(self.conv_s.weight[m * F1D:(m + 1) * F1D])
        net.block2[1].weight.copy_(self.sep_dw.weight[m * F1D:(m + 1) * F1D])
        net.block2[2].weight.copy_(self.sep_pw.weight[m * F2:(m + 1) * F2])
        net.classifier.weight.copy_(self.cls_weight[m])
        net.classifier.bias.copy_(self.cls_bias[m])
        return net.eval()


class ShallowConvNet(nn.Module):
    """Schirrmeister et al. (2017) ShallowConvNet adapted to 200 Hz short-window ERPs (T=58)."""

    def __init__(self, n_channels: int, n_times: int, n_classes: int = 2, n_filters: int = 24,
                 kern_length: int = 14, pool_length: int = 15, pool_stride: int = 3, dropout: float = 0.5):
        super().__init__()
        self.pad = _same_pad(kern_length)
        self.conv_t = nn.Conv2d(1, n_filters, (1, kern_length), bias=False)
        self.conv_s = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)
        self.pool = nn.AvgPool2d((1, pool_length), stride=(1, pool_stride))
        self.drop = nn.Dropout(dropout)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            n_feat = self.pool(self.bn(self.conv_s(self.conv_t(self.pad(dummy)))).square()).flatten(1).shape[1]
        self.classifier = nn.Linear(n_feat, n_classes)

    def _feat(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        h = self.bn(self.conv_s(self.conv_t(self.pad(x))))
        p = torch.log(self.pool(h.square()).clamp(min=1e-6))
        return h.squeeze(2), p.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, f = self._feat(x)
        return self.classifier(self.drop(f))

    @torch.no_grad()
    def apply_max_norm(self) -> None:
        for w, c, dims in ((self.conv_s.weight, 2.0, (1, 2, 3)), (self.classifier.weight, 0.5, (1,))):
            norm = torch.linalg.vector_norm(w, dim=dims, keepdim=True).clamp(min=1e-8)
            w.mul_(torch.clamp(c / norm, max=1.0))


class EEGConformer(nn.Module):
    """Song et al. (IEEE TNSRE 2023) compact Convolution-Transformer adapted to short-epoch ERPs.

    Exposes ``encode_with_clean`` -> ``(h1, h1_clean, f2_clean, feat)`` and
    ``encode_deterministic`` -> ``(h1_clean, f2_clean, logits)`` matching ``EEGNet``!
    """

    def __init__(self, n_channels: int, n_times: int, n_classes: int = 2, d_model: int = 32,
                 kern_length: int = 16, pool: int = 2, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.4):
        super().__init__()
        self.pad = _same_pad(kern_length)
        self.conv_t = nn.Conv2d(1, d_model, (1, kern_length), bias=False)
        self.bn1 = nn.BatchNorm2d(d_model)
        self.conv_s = nn.Conv2d(d_model, d_model, (n_channels, 1), groups=d_model // 2, bias=False)
        self.bn2 = nn.BatchNorm2d(d_model)
        self.act = nn.ELU()
        self.pool = nn.AvgPool2d((1, pool))
        self.stem_drop = nn.Dropout(dropout)

        n_tokens = n_times // pool
        self.pos_emb = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm_out = nn.LayerNorm(d_model)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(n_tokens * d_model, n_classes)

    def encode_with_clean(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        s = self.pool(self.act(self.bn2(self.conv_s(self.bn1(self.conv_t(self.pad(x)))))))  # (B, D, 1, T')
        h1_clean = s
        h1_drop = self.stem_drop(s)
        tok_in = h1_drop.squeeze(2).transpose(1, 2) + self.pos_emb                          # (B, T', D)
        tok_out = self.norm_out(self.transformer(tok_in))                                   # (B, T', D)
        f2_clean = tok_out.flatten(1)
        feat = self.head_drop(tok_out).flatten(1)
        return h1_drop, h1_clean, f2_clean, feat

    @torch.no_grad()
    def encode_deterministic(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        s = self.pool(self.act(self.bn2(self.conv_s(self.bn1(self.conv_t(self.pad(x)))))))
        tok_in = s.squeeze(2).transpose(1, 2) + self.pos_emb
        was_training = self.transformer.training
        self.transformer.eval()
        tok_out = self.norm_out(self.transformer(tok_in))
        if was_training:
            self.transformer.train()
        f2_clean = tok_out.flatten(1)
        return s, f2_clean, self.classifier(f2_clean)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, feat = self.encode_with_clean(x)
        return self.classifier(feat)

    @torch.no_grad()
    def apply_max_norm(self) -> None:
        for w, c, dims in ((self.conv_s.weight, 1.5, (1, 2, 3)), (self.classifier.weight, 0.5, (1,))):
            norm = torch.linalg.vector_norm(w, dim=dims, keepdim=True).clamp(min=1e-8)
            w.mul_(torch.clamp(c / norm, max=1.0))


class XdawnTSLR:
    """xDAWN spatial filtering + OAS covariance Riemannian Tangent-Space Logistic Regression."""

    def __init__(self, nfilter: int = 4, c_grid: tuple[float, ...] = (0.05, 0.2, 1.0, 5.0)):
        self.nfilter = nfilter
        self.c_grid = c_grid
        self.best_c_: float = 1.0
        self.val_acc_: float = 0.0

    def fit_with_val(self, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray) -> "XdawnTSLR":
        xd = XdawnCovariances(nfilter=self.nfilter, estimator="oas", xdawn_estimator="oas")
        ts = TangentSpace(metric="riemann")
        sc = StandardScaler()
        Ztr = sc.fit_transform(ts.fit_transform(xd.fit_transform(Xtr.astype(np.float64), ytr)))
        Zva = sc.transform(ts.transform(xd.transform(Xva.astype(np.float64))))
        best_acc, best_clf, best_c = -1.0, None, 1.0
        for c_val in self.c_grid:
            clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")
            clf.fit(Ztr, ytr)
            acc = float((clf.predict(Zva) == yva).mean())
            if acc > best_acc:
                best_acc, best_clf, best_c = acc, clf, c_val
        self.best_c_ = best_c
        self.val_acc_ = best_acc
        self.xd_, self.ts_, self.sc_, self.clf_ = xd, ts, sc, best_clf
        return self

    def predict_proba1(self, X: np.ndarray) -> np.ndarray:
        Z = self.sc_.transform(self.ts_.transform(self.xd_.transform(X.astype(np.float64))))
        return self.clf_.predict_proba(Z)[:, 1]
