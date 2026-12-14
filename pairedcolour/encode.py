"""Frozen image encoders. Store only frame-level, label-free features."""
import argparse
import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
import torchvision

from . import CACHE, WEIGHTS

torch.set_num_threads(2)
cv2.setNumThreads(1)


def backbone(name):
    state = torch.load(WEIGHTS / f"{name}.pth", map_location="cpu", weights_only=True)
    if name == "dino":
        model = timm.create_model("vit_base_patch14_dinov2", num_classes=0, dynamic_img_size=True)
        state.pop("mask_token")
        model.load_state_dict(state)
    else:
        model = torchvision.models.convnext_tiny()
        model.load_state_dict(state)
        model.classifier[-1] = torch.nn.Identity()
    return model.cuda().eval()


def normalize(x):
    mu = x.new_tensor([.485, .456, .406])[None, :, None, None]
    sd = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x - mu) / sd


def standard(x, name, model):
    a = x.permute(0, 3, 1, 2).float() / 255.
    if name == "conv":
        a = F.interpolate(a, (320, 320), mode="bilinear", align_corners=False)
    a = normalize(a)
    with torch.autocast("cuda", torch.bfloat16):
        if name == "dino":
            y = model.forward_features(a)
            z = torch.cat([F.normalize(y[:, 0].float()),
                           F.normalize(y[:, 1:].float().mean(1))], 1)
        else:
            z = F.normalize(model(a).float())
    return F.normalize(z)


def multiscale(x, name, model, kind):
    a = x.permute(0, 3, 1, 2).float() / 255.
    if kind == "zoom":
        a = a[:, :, 38:-38, 38:-38]
    if kind in ("intensity", "chroma"):
        y = (a * a.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        a = y.expand_as(a) if kind == "intensity" else (.5 + 1.35 * (a - y)).clamp(0, 1)
    if kind == "medium":
        n = 336 if name == "dino" else 288
    else:
        n = 448 if name == "dino" else 384
    z = normalize(F.interpolate(a, (n, n), mode="bilinear", align_corners=False))

    def forward(q):
        with torch.autocast("cuda", torch.bfloat16):
            if name == "dino":
                b = model.forward_features(q).float()
                parts = [b[:, 0], b[:, 1:].mean(1), b[:, 1:].std(1)]
            else:
                b = model.features(q).float().flatten(2)
                parts = [b.mean(2), b.std(2)]
            return F.normalize(torch.cat([F.normalize(v) for v in parts], 1))

    return F.normalize(forward(z) + forward(z.flip(3)))


@torch.inference_mode()
def extract(name):
    model = backbone(name)
    images = np.load(CACHE / "images.npy", mmap_mode="r")
    batch = 64 if name == "dino" else 96
    for kind in ("raw", "crop"):
        embeddings = []
        for start in range(0, len(images), batch):
            x = np.array(images[start:start + batch])
            if kind == "crop":
                x = np.stack([cv2.resize(z[49:-49, 49:-49], (392, 392)) for z in x])
            a = torch.from_numpy(x).pin_memory().to("cuda", non_blocking=True)
            v = F.normalize(standard(a, name, model) + standard(a.flip(2), name, model))
            embeddings.append(v.cpu().numpy())
        np.save(CACHE / f"{name}_{kind}.npy", np.concatenate(embeddings))
        print(name, kind, flush=True)

    out = {}
    tensor = torch.tensor(np.array(images), device="cuda")
    for kind in ("medium", "zoom", "intensity", "chroma"):
        out[kind] = np.vstack([multiscale(x, name, model, kind).cpu().numpy()
                               for x in tensor.split(64)])
        assert np.isfinite(out[kind]).all()
        print(name, kind, flush=True)
    np.savez(CACHE / f"colour_{name}.npz", idx=np.arange(len(images)), **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", choices=["dino", "conv"])
    extract(parser.parse_args().encoder)
