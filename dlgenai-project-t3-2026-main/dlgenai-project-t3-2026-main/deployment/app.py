"""SurfaceGuard AI - steel surface defect segmentation demo (Gradio).
Loads the final ensemble (U-Net++ EfficientNet-B4, SegFormer-B2, U-Net EfficientNet-B3 + SCSE, U-Net ConvNeXt-Base,
U-Net MiT-B4; all trained on the full labelled data) from a private Hugging Face model repo
and predicts pixel masks for 4 defect types on a 128 x 800 grayscale steel image."""
import json, os, time
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import gradio as gr
import segmentation_models_pytorch as smp
try:                                             # Hugging Face "spaces" package: @spaces.GPU attaches a ZeroGPU GPU per call
    import spaces                                #   (the decorator has no effect outside ZeroGPU)
except ImportError:
    spaces = None
GPU = spaces.GPU(duration=20) if spaces is not None else (lambda f: f)
ON_ZEROGPU = bool(os.environ.get("SPACES_ZERO_GPU"))
from huggingface_hub import hf_hub_download

MODEL_REPO = os.environ.get("MODEL_REPO", "RShunmugam/surfaceguard-ens5")   # set in the Space settings
ENS_NAME   = os.environ.get("ENS_NAME", "surfaceguard_ens5_fulldata_v1")
TOKEN      = os.environ.get("HF_TOKEN")                                         # secret: read access to the private repo
torch.set_num_threads(max(1, os.cpu_count() or 1))
COLORS = {"defect_a": (231, 76, 60), "defect_b": (241, 196, 15), "defect_c": (52, 152, 219), "defect_d": (46, 204, 113)}

# ---------------- the architectures, exactly as in the training notebook (weights come from the .pt file) ----------------
class SegFormerWrap(nn.Module):
    def __init__(self, checkpoint="nvidia/mit-b2", n_cls=4, scale=(2, 2)):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation, SegformerConfig
        self.net = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(checkpoint, num_labels=n_cls))
        self.scale = scale
    def forward(self, x):
        h, w = x.shape[-2:]
        if x.shape[1] == 1: x = x.repeat(1, 3, 1, 1)
        if self.scale != (1, 1):
            x = F.interpolate(x, size=(h * self.scale[0], w * self.scale[1]), mode="bilinear", align_corners=False)
        logits = self.net(pixel_values=x).logits
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)

class Rep3(nn.Module):                           # 1-channel input -> 3 identical channels (MiT encoders expect RGB)
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, x):
        return self.net(x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x)

def build(key):
    kw = dict(encoder_weights=None, in_channels=1, classes=4, activation=None)
    if key == "unet_effb3":        return smp.Unet("efficientnet-b3", **kw)
    if key == "unet_effb3_scse":   return smp.Unet("efficientnet-b3", decoder_attention_type="scse", **kw)
    if key == "unetpp_effb4":      return smp.UnetPlusPlus("efficientnet-b4", **kw)
    if key == "unet_se_resnext50": return smp.Unet("se_resnext50_32x4d", **kw)
    if key == "segformer_b2":      return SegFormerWrap("nvidia/mit-b2", 4, (2, 2))
    if key == "unet_convnext_base": return smp.Unet("tu-convnext_base", **kw)
    if key == "unet_mit_b4":       return Rep3(smp.Unet("mit_b4", encoder_weights=None, in_channels=3, classes=4, activation=None))
    raise ValueError(f"unknown architecture {key}")

def tta_views(m, x, views):                      # 2 = original + vertical flip; 4 = + horizontal flip + both
    p = torch.sigmoid(m(x)) + torch.sigmoid(m(x.flip(-2))).flip(-2)
    if views == 4:
        p = p + torch.sigmoid(m(x.flip(-1))).flip(-1) + torch.sigmoid(m(x.flip(-2, -1))).flip(-2, -1)
    return p / views

class EnsembleNet(nn.Module):                    # same structure as in the notebook, so the state_dict keys match
    def __init__(self, models, views):
        super().__init__(); self.models, self.views = nn.ModuleList(models), list(views)
    def forward(self, x):                        # returns averaged probabilities
        return torch.stack([tta_views(m, x, v) for m, v in zip(self.models, self.views)]).mean(0)

# ---------------- load the ensemble once, at start-up ----------------
ck_path  = hf_hub_download(MODEL_REPO, f"{ENS_NAME}.pt", token=TOKEN)
cfg_path = hf_hub_download(MODEL_REPO, f"{ENS_NAME}_cfg.json", token=TOKEN)
CFG = json.load(open(cfg_path))
ck  = torch.load(ck_path, map_location="cpu", weights_only=False)        # our own file: members, views, settings + weights
NET = EnsembleNet([build(k) for _, k in ck["members"]], ck["tta_views"]).eval()
NET.load_state_dict(ck["state_dict"])
DEVICE = "cuda" if (ON_ZEROGPU or torch.cuda.is_available()) else "cpu"
NET.to(DEVICE)                                   # on ZeroGPU the move takes effect when the GPU is attached
DEFECTS = CFG["defects"]; H, W = CFG["input_shape"][1:]; MEAN, STD = CFG["mean"], CFG["std"]; TUNED = CFG["cfg"]
MEMBERS = ", ".join(f"{n} ({v} views)" for (n, _), v in zip(ck["members"], ck["tta_views"]))
print("loaded:", MEMBERS)

# CPU copy of the same ensemble, used only if ZeroGPU cannot give a GPU (scheduler errors): the app still answers.
# 2 flip views per member on CPU (instead of 4 for the strong members) to keep the time per image reasonable.
CPU_NET = None
if DEVICE != "cpu":
    CPU_NET = EnsembleNet([build(k) for _, k in ck["members"]], [min(v, 2) for v in ck["tta_views"]]).eval()
    CPU_NET.load_state_dict(ck["state_dict"])
    print("CPU fallback ready")

def rle_encode(mask):                            # competition format: column-major, 1-based starts
    px = np.concatenate([[0], mask.flatten(order="F"), [0]])
    runs = np.where(px[1:] != px[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))

def run_model(image, net, device):
    t0 = time.time()
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    orig_hw = gray.shape
    g = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA) if gray.shape != (H, W) else gray
    x = torch.from_numpy(((g.astype(np.float32) / 255.0) - MEAN) / STD)[None, None].to(device)
    prob = net(x)[0].float().cpu().numpy()       # [4, H, W]

    overlay = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB).astype(np.float32)
    panels, rows = [], []
    for j, d in enumerate(DEFECTS):
        c = TUNED[d]
        m = (prob[j] > c["thr"]).astype(np.uint8)
        if m.sum() < max(c["min_area"], 1): m[:] = 0
        col = np.array(COLORS[d], np.float32)
        overlay[m > 0] = 0.45 * overlay[m > 0] + 0.55 * col
        panel = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB).astype(np.float32) * 0.6
        panel[m > 0] = col
        panel = np.ascontiguousarray(panel.clip(0, 255).astype(np.uint8))      # putText needs an 8-bit image
        cv2.putText(panel, d, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)
        rows.append(dict(defect=d, detected="yes" if m.any() else "no", pixels=int(m.sum()),
                         area_pct=round(100 * m.mean(), 3), max_prob=round(float(prob[j].max()), 3),
                         threshold=c["thr"], min_area=c["min_area"], rle=(rle_encode(m)[:60] + " …") if m.any() else ""))
    found = [r["defect"] for r in rows if r["detected"] == "yes"]
    msg = (f"Defects found: {', '.join(found) if found else 'none'}  ·  {time.time() - t0:.1f} s on {device.upper()}"
           + (f"  ·  image resized from {orig_hw[0]} × {orig_hw[1]} to {H} × {W}" if orig_hw != (H, W) else ""))
    return overlay.clip(0, 255).astype(np.uint8), np.vstack(panels), pd.DataFrame(rows), msg

@GPU
@torch.inference_mode()
def predict_gpu(image):
    return run_model(image, NET, DEVICE)

def predict(image):
    if image is None:
        return None, None, pd.DataFrame(), "Upload a steel image first."
    if CPU_NET is None:                                  # CPU hardware: no GPU involved
        with torch.inference_mode():
            return run_model(image, NET, "cpu")
    try:
        return predict_gpu(image)
    except Exception as e:                               # ZeroGPU unavailable (e.g. scheduler error, quota): run on CPU
        print("ZeroGPU unavailable, CPU fallback:", type(e).__name__, e)
        with torch.inference_mode():
            *out, msg = run_model(image, CPU_NET, "cpu")
        return (*out, msg + "  ·  GPU busy: computed on CPU with 2 flip views per model")

EXAMPLES = sorted(os.path.join("examples", f) for f in os.listdir("examples")) if os.path.isdir("examples") else None

with gr.Blocks(title="SurfaceGuard AI") as demo:
    gr.Markdown("# SurfaceGuard AI: steel surface defect segmentation\n"
                "Upload a grayscale steel image (128 × 800; other sizes are resized). The model "
                f"predicts a mask for each of the 4 defect types.  \n**Members:** {MEMBERS}")
    with gr.Row():
        inp = gr.Image(label="Steel image", type="numpy", image_mode="L", sources=["upload"])
    with gr.Row():
        btn = gr.Button("Detect defects", variant="primary", scale=3)
        clr = gr.ClearButton(value="Clear", scale=1)     # resets the image and all results
    msg = gr.Markdown()
    out_overlay = gr.Image(label="Prediction overlay (a: red · b: yellow · c: blue · d: green)")
    out_panels = gr.Image(label="Mask per defect")
    out_table = gr.Dataframe(label="Results per defect", wrap=True)
    btn.click(predict, inp, [out_overlay, out_panels, out_table, msg])
    clr.add([inp, out_overlay, out_panels, out_table, msg])
    _reset = lambda: (None, None, None, "")                # the image's own × (and a newly uploaded image) also clear the results
    inp.clear(_reset, None, [out_overlay, out_panels, out_table, msg])
    inp.upload(_reset, None, [out_overlay, out_panels, out_table, msg])
    if EXAMPLES: gr.Examples(EXAMPLES, inp)

if __name__ == "__main__":
    demo.launch()
