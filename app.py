import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import gradio as gr
from torchvision import transforms
from PIL import Image

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

CFG = {
    "img_size": 224, "patch_size": 16, "mask_ratio": 0.75,
    "enc_dim": 768,  "enc_layers": 12, "enc_heads": 12,
    "dec_dim": 384,  "dec_layers": 12, "dec_heads": 6,
    "device": "cpu"
}
CFG["num_patches"] = (CFG["img_size"] // CFG["patch_size"]) ** 2
CFG["num_visible"] = int(CFG["num_patches"] * (1 - CFG["mask_ratio"]))
CFG["num_masked"]  = CFG["num_patches"] - CFG["num_visible"]

def patchify(imgs, p=16):
    B, C, H, W = imgs.shape
    h = w = H // p
    x = imgs.reshape(B, C, h, p, w, p).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, h * w, C * p * p)

def unpatchify(patches, p=16, img_size=224):
    B, N, D = patches.shape
    h = w = img_size // p
    C = D // (p * p)
    x = patches.reshape(B, h, w, C, p, p).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, C, img_size, img_size)

def random_masking(x, mask_ratio=0.75):
    B, N, D = x.shape
    num_keep    = int(N * (1 - mask_ratio))
    noise       = torch.rand(B, N, device=x.device)
    ids_sort    = noise.argsort(dim=1)
    ids_restore = ids_sort.argsort(dim=1)
    ids_keep    = ids_sort[:, :num_keep]
    x_visible   = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
    mask = torch.ones(B, N, device=x.device)
    mask.scatter_(1, ids_keep, 0)
    return x_visible, mask, ids_restore

class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv   = nn.Linear(dim, dim * 3, bias=False)
        self.proj  = nn.Linear(dim, dim)
    def forward(self, x):
        B, N, C = x.shape
        qkv     = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn    = (q @ k.transpose(-2, -1)) * self.scale
        attn    = attn.softmax(-1)
        x       = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)

class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn  = Attention(dim, heads)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class MAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        p, img    = cfg["patch_size"], cfg["img_size"]
        N         = (img // p) ** 2
        patch_dim = 3 * p * p
        self.patch_embed = nn.Linear(patch_dim, cfg["enc_dim"])
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, cfg["enc_dim"]))
        self.enc_pos_emb = nn.Parameter(torch.zeros(1, N + 1, cfg["enc_dim"]))
        self.encoder     = nn.ModuleList([Block(cfg["enc_dim"], cfg["enc_heads"]) for _ in range(cfg["enc_layers"])])
        self.enc_norm    = nn.LayerNorm(cfg["enc_dim"])
        self.enc_to_dec  = nn.Linear(cfg["enc_dim"], cfg["dec_dim"])
        self.mask_token  = nn.Parameter(torch.zeros(1, 1, cfg["dec_dim"]))
        self.dec_pos_emb = nn.Parameter(torch.zeros(1, N + 1, cfg["dec_dim"]))
        self.decoder     = nn.ModuleList([Block(cfg["dec_dim"], cfg["dec_heads"]) for _ in range(cfg["dec_layers"])])
        self.dec_norm    = nn.LayerNorm(cfg["dec_dim"])
        self.dec_pred    = nn.Linear(cfg["dec_dim"], patch_dim)
        self.mask_ratio  = cfg["mask_ratio"]
        self.patch_size  = p
        self.img_size    = img

    def encode(self, x):
        patches               = patchify(x, self.patch_size)
        tokens, mask, ids_restore = random_masking(patches, self.mask_ratio)
        tokens                = self.patch_embed(tokens)
        tokens                = tokens + self.enc_pos_emb[:, 1:tokens.shape[1] + 1]
        cls                   = self.cls_token.expand(x.shape[0], -1, -1) + self.enc_pos_emb[:, :1]
        tokens                = torch.cat([cls, tokens], dim=1)
        for blk in self.encoder: tokens = blk(tokens)
        return self.enc_norm(tokens), mask, ids_restore

    def decode(self, tokens, ids_restore):
        tokens      = self.enc_to_dec(tokens[:, 1:])
        B, nv, D    = tokens.shape
        N           = ids_restore.shape[1]
        mask_tokens = self.mask_token.expand(B, N - nv, -1)
        full        = torch.cat([tokens, mask_tokens], dim=1)
        full        = torch.gather(full, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D))
        full        = full + self.dec_pos_emb[:, 1:]
        for blk in self.decoder: full = blk(full)
        return self.dec_pred(self.dec_norm(full))

    def forward(self, x):
        latent, mask, ids_restore = self.encode(x)
        pred   = self.decode(latent, ids_restore)
        target = patchify(x, self.patch_size)
        loss   = ((pred - target) ** 2).mean(dim=-1)
        loss   = (loss * mask).sum() / mask.sum()
        return loss, pred, mask

device = CFG["device"]
model  = MAE(CFG).to(device)
model.load_state_dict(torch.load("mae_weights.pth", map_location=device))
model.eval()

def denorm(t):
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std  = torch.tensor(STD).view(3, 1, 1)
    return (t.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

def reconstruct(pil_img, mask_ratio):
    tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)
    ])
    x = tf(pil_img).unsqueeze(0).to(device)
    model.mask_ratio = mask_ratio
    with torch.no_grad():
        _, pred, mask = model(x)

    p, img_size    = CFG["patch_size"], CFG["img_size"]
    patches        = patchify(x, p)
    mk             = mask[0].bool().unsqueeze(-1).expand_as(patches[0])
    masked_patches = patches[0].clone()
    masked_patches[mk] = 0

    masked_img = denorm(unpatchify(masked_patches.unsqueeze(0), p, img_size)[0])
    recon_img  = denorm(unpatchify(pred, p, img_size)[0])
    orig_img   = denorm(x[0])

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, im, t in zip(ax,
                        [masked_img, recon_img, orig_img],
                        ["Masked Input", "Reconstruction", "Ground Truth"]):
        a.imshow(im); a.set_title(t); a.axis("off")
    plt.tight_layout()
    return fig

gr.Interface(
    fn=reconstruct,
    inputs=[
        gr.Image(type="pil", label="Upload Image"),
        gr.Slider(0.1, 0.9, value=0.75, step=0.05, label="Mask Ratio")
    ],
    outputs=gr.Plot(label="Results"),
    title="Masked Autoencoder (MAE)",
    description="Upload any image to see MAE masking and reconstruction."
).launch()