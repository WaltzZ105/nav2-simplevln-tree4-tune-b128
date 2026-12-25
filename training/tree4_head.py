"""Tree4 r2 Q512 head, initialization and loss identical to chunk4_train/model4.py."""

from training.tree4_labels import IDS, DIGITS as NP_DIGITS

import torch
import torch.nn as nn
import torch.nn.functional as F

NR, NA = 31, 37
NQ = NR * NA
D = 2560


def polar_geom_features():
    rhos = torch.arange(NR, dtype=torch.float32) * 0.05
    ths = torch.deg2rad(torch.arange(NA, dtype=torch.float32) * 5.0 - 90.0)
    rr, tt = torch.meshgrid(rhos, ths, indexing="ij")
    r = rr.reshape(-1)
    t = tt.reshape(-1)
    return torch.stack(
        [
            r,
            r * torch.sin(t),
            r * torch.cos(t),
            torch.sin(t),
            torch.cos(t),
            (r / 1.5) ** 2,
            torch.sin(2 * t),
            torch.cos(2 * t),
        ],
        -1,
    )  # [NQ, 8]


class Head(nn.Module):
    def __init__(self, d_model=D, n_heads=8, ffn=5120, layers=2, n_actions=16, polar_dim=8, cell_embed=256):
        super().__init__()
        self.cell_embed = nn.Embedding(NQ, cell_embed)
        self.query_in = nn.Linear(polar_dim + cell_embed, d_model)
        self.dec_layers = nn.ModuleList()
        for _ in range(layers):
            self.dec_layers.append(
                nn.ModuleList(
                    [
                        nn.LayerNorm(d_model),
                        nn.MultiheadAttention(d_model, n_heads, batch_first=True),
                        nn.LayerNorm(d_model),
                        nn.MultiheadAttention(d_model, n_heads, batch_first=True),
                        nn.LayerNorm(d_model),
                        nn.Sequential(nn.Linear(d_model, ffn), nn.GELU(), nn.Linear(ffn, d_model)),
                        nn.LayerNorm(d_model),
                    ]
                )
            )
        self.trunk = nn.Sequential(nn.Linear(d_model, 1024), nn.GELU())
        self.hm_head = nn.Linear(1024, 1)
        self.ac_head = nn.Linear(1024, n_actions)
        idx = torch.as_tensor(IDS, dtype=torch.long)
        self.register_buffer("geom", polar_geom_features().index_select(0, idx), persistent=False)
        self.cell_embed = nn.Embedding.from_pretrained(
            self.cell_embed.weight.detach().index_select(0, idx), freeze=False
        )

    def forward(self, memory, attention_mask=None):
        # memory: [B, T, D] backbone hidden states
        B = memory.shape[0]
        padding_mask = None
        if attention_mask is not None:
            if tuple(attention_mask.shape) != tuple(memory.shape[:2]):
                raise ValueError("attention_mask must match [batch, token] dimensions")
            padding_mask = ~attention_mask.to(dtype=torch.bool, device=memory.device)
            if padding_mask.all(dim=1).any():
                raise ValueError("each sample must contain at least one unmasked token")
        q = self.query_in(
            torch.cat(
                [
                    self.geom.unsqueeze(0).expand(B, -1, -1),
                    self.cell_embed.weight.unsqueeze(0).expand(B, -1, -1),
                ],
                -1,
            )
        )
        x = q
        for ln1, selfat, ln2, xat, ln3, ffn, ln4 in self.dec_layers:
            h = ln1(x)
            x = x + selfat(h, h, h, need_weights=False)[0]
            h = ln2(x)
            x = (
                x
                + xat(h, memory.float(), memory.float(), key_padding_mask=padding_mask, need_weights=False)[
                    0
                ]
            )
            h = ln3(x)
            x = x + ffn(h)
            x = ln4(x)
        z = self.trunk(x)
        hm = self.hm_head(z).squeeze(-1).view(B, 512)
        ac = self.ac_head(z).view(B, 512, 4, 4)
        return hm, ac


DIGITS = torch.as_tensor(NP_DIGITS, dtype=torch.long)


def joint(ac):
    lp = ac.float().log_softmax(-1)
    d = DIGITS.to(ac.device)
    return sum(lp[..., k, :].index_select(-1, d[:, k]) for k in range(4))


def loss_sums(outputs, y):
    h, a = outputs
    heat = F.binary_cross_entropy_with_logits(
        h, y["heat"], pos_weight=h.new_tensor(10.0), reduction="none"
    ).mean(1)
    action = -(a.float().log_softmax(-1) * y["action"]).sum(-1).mean(-1)
    return torch.stack(((heat * y["real"]).sum(), (action * y["mask"]).sum()))
