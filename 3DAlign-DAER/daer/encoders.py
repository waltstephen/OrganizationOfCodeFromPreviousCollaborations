"""Frozen pre-trained Uni3D-g encoders (point cloud + EVA02-E-14-plus text tower).

Both encoders are initialised from the pre-trained Uni3D-g checkpoint.  The point
encoder below implements the Uni3D point encoder with two differences that do not
change the computation:
  * furthest point sampling is written in plain PyTorch instead of the `pointnet2_ops` CUDA op;
  * `forward_tokens` returns *all* 513 output tokens (CLS + 512 patch tokens) projected into the
    1024-d CLIP space, instead of only the CLS token.  Token 0 is exactly the Uni3D-g shape
    embedding, so the Uni3D-g baseline is read from the same cache.
"""
from __future__ import annotations

import json

import open_clip
import timm
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

UNI3D_REPO = "BAAI/Uni3D"
UNI3D_G_FILE = "modelzoo/uni3d-g/model.pt"
CLIP_REPO = "timm/eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k"
CLIP_NAME = "EVA02-E-14-plus"

# Uni3D-g inference configuration.
UNI3D_G_CFG = dict(pc_model="eva_giant_patch14_560", trans_dim=1408, embed_dim=1024,
                   group_size=64, num_group=512, encoder_dim=512)


def furthest_point_sample(xyz: torch.Tensor, n: int) -> torch.Tensor:
    """Iterative FPS starting from point 0 (same seed point as pointnet2_ops). xyz: B,N,3 -> B,n idx."""
    b, num, _ = xyz.shape
    idx = torch.zeros(b, n, dtype=torch.long, device=xyz.device)
    dist = torch.full((b, num), float("inf"), device=xyz.device)
    farthest = torch.zeros(b, dtype=torch.long, device=xyz.device)
    ar = torch.arange(b, device=xyz.device)
    for i in range(n):
        idx[:, i] = farthest
        centroid = xyz[ar, farthest].unsqueeze(1)
        dist = torch.minimum(dist, ((xyz - centroid) ** 2).sum(-1))
        farthest = dist.argmax(-1)
    return idx


def knn_point(k: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    d = torch.cdist(new_xyz, xyz) ** 2
    return torch.topk(d, k, dim=-1, largest=False, sorted=False).indices


class Group(nn.Module):
    def __init__(self, num_group: int, group_size: int):
        super().__init__()
        self.num_group, self.group_size = num_group, group_size

    def forward(self, xyz, color):
        b, n, _ = xyz.shape
        ar = torch.arange(b, device=xyz.device)[:, None]
        center = xyz[ar, furthest_point_sample(xyz.float(), self.num_group)]  # B G 3
        idx = knn_point(self.group_size, xyz.float(), center.float())  # B G M
        neigh = xyz[ar[:, :, None], idx] - center.unsqueeze(2)
        neigh_color = color[ar[:, :, None], idx]
        return center, torch.cat((neigh, neigh_color), dim=-1)


class Encoder(nn.Module):
    """Mini-PointNet patch embedding (identical to Uni3D)."""

    def __init__(self, encoder_channel: int):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(nn.Conv1d(6, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                                        nn.Conv1d(128, 256, 1))
        self.second_conv = nn.Sequential(nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
                                         nn.Conv1d(512, encoder_channel, 1))

    def forward(self, groups):
        bs, g, n, _ = groups.shape
        x = groups.reshape(bs * g, n, 6).transpose(2, 1)
        f = self.first_conv(x)
        f = torch.cat([f.max(dim=2, keepdim=True)[0].expand(-1, -1, n), f], dim=1)
        f = self.second_conv(f)
        return f.max(dim=2)[0].reshape(bs, g, self.encoder_channel)


class PointcloudEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.group_divider = Group(cfg["num_group"], cfg["group_size"])
        self.encoder = Encoder(cfg["encoder_dim"])
        self.encoder2trans = nn.Linear(cfg["encoder_dim"], cfg["trans_dim"])
        self.trans2embed = nn.Linear(cfg["trans_dim"], cfg["embed_dim"])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg["trans_dim"]))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, cfg["trans_dim"]))
        self.pos_embed = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, cfg["trans_dim"]))
        self.visual = timm.create_model(cfg["pc_model"], pretrained=False)

    def forward_tokens(self, xyz, color):
        """Returns (tokens B x 513 x 1024 in the shared CLIP space, group centers B x 512 x 3)."""
        center, feats = self.group_divider(xyz, color)
        tok = self.encoder2trans(self.encoder(feats))
        b = tok.size(0)
        x = torch.cat((self.cls_token.expand(b, -1, -1), tok), dim=1)
        pos = torch.cat((self.cls_pos.expand(b, -1, -1), self.pos_embed(center)), dim=1)
        x = self.visual.pos_drop(x + pos)
        for blk in self.visual.blocks:
            x = blk(x)
        x = self.visual.fc_norm(self.visual.norm(x))
        return self.trans2embed(x), center


class Uni3DPointEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.point_encoder = PointcloudEncoder(UNI3D_G_CFG)
        path = hf_hub_download(UNI3D_REPO, UNI3D_G_FILE)
        sd = torch.load(path, map_location="cpu", weights_only=False)["module"]
        sd = {k: v.float() for k, v in sd.items() if k.startswith("point_encoder.")}
        self.load_state_dict(sd, strict=True)

    @torch.no_grad()
    def forward(self, pc: torch.Tensor):
        """pc: B x N x 6 (xyz normalised to the unit sphere, rgb in [0,1])."""
        return self.point_encoder.forward_tokens(pc[..., :3].contiguous(), pc[..., 3:].contiguous())


class EvaTextEncoder(nn.Module):
    """Text tower of open_clip EVA02-E-14-plus (laion2b_s9b_b144k) — the Uni3D-g text encoder."""

    def __init__(self):
        super().__init__()
        cfg = json.load(open(hf_hub_download(CLIP_REPO, "open_clip_config.json")))["model_cfg"]
        self.text = open_clip.model._build_text_tower(cfg["embed_dim"], cfg["text_cfg"],
                                                      quick_gelu=cfg.get("quick_gelu", False))
        full = load_file(hf_hub_download(CLIP_REPO, "open_clip_model.safetensors"))
        sd = {k[len("text."):]: v for k, v in full.items() if k.startswith("text.")}
        self.text.load_state_dict(sd, strict=True)
        self.text.output_tokens = True
        self.tokenizer = open_clip.get_tokenizer(CLIP_NAME)

    @torch.no_grad()
    def forward(self, captions: list[str]):
        """Returns (tokens B x 77 x 1024 projected into the shared space, valid lengths B)."""
        device = next(self.parameters()).device
        ids = self.tokenizer(captions).to(device)
        pooled, tokens = self.text(ids)
        proj = self.text.text_projection
        tokens = proj(tokens) if isinstance(proj, nn.Linear) else tokens @ proj
        eot = ids.argmax(dim=-1)
        assert torch.allclose(tokens[torch.arange(len(ids)), eot].float(), pooled.float(), atol=1e-2, rtol=1e-2)
        return tokens, eot + 1
