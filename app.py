"""
Flowers-102 · CNN vs ViT  —  Gradio app for Hugging Face Spaces
Layout:
    app.py, requirements.txt, packages.txt
    models/<model_name>/{config.json, model.pt, results.json}
    examples/*.jpg  (optional)
"""
import json, math, os, time
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# ───────────────────────── Settings (EDIT) ─────────────────────────
PROJECT_TITLE = "Flowers-102: CNN vs Vision Transformers"
TEAM = "Team: Name 1 · Name 2 · Name 3"
COURSE = "Neural Networks · Practical Sessions · Final Project"
from huggingface_hub import snapshot_download
MODELS_DIR = Path(snapshot_download("Kirmina/flowers102-models"))
EXAMPLES_DIR = Path("examples")

MODEL_META = {
    "small_cnn":             {"label": "Small CNN (baseline)", "family": "CNN",         "color": "#94a3b8", "icon": "🧱"},
    "convnext_tiny":         {"label": "ConvNeXt-Tiny",        "family": "CNN",         "color": "#10b981", "icon": "🏗️"},
    "vit_base_patch16_224":  {"label": "ViT-Base/16",          "family": "Transformer", "color": "#6366f1", "icon": "🔭"},
    "deit_base_patch16_224": {"label": "DeiT-Base/16",         "family": "Transformer", "color": "#f59e0b", "icon": "🧪"},
}

FLOWER_NAMES = ["pink primrose","hard-leaved pocket orchid","canterbury bells","sweet pea","english marigold","tiger lily","moon orchid","bird of paradise","monkshood","globe thistle","snapdragon","colt's foot","king protea","spear thistle","yellow iris","globe-flower","purple coneflower","peruvian lily","balloon flower","giant white arum lily","fire lily","pincushion flower","fritillary","red ginger","grape hyacinth","corn poppy","prince of wales feathers","stemless gentian","artichoke","sweet william","carnation","garden phlox","love in the mist","mexican aster","alpine sea holly","ruby-lipped cattleya","cape flower","great masterwort","siam tulip","lenten rose","barbeton daisy","daffodil","sword lily","poinsettia","bolero deep blue","wallflower","marigold","buttercup","oxeye daisy","common dandelion","petunia","wild pansy","primula","sunflower","pelargonium","bishop of llandaff","gaura","geranium","orange dahlia","pink-yellow dahlia","cautleya spicata","japanese anemone","black-eyed susan","silverbush","californian poppy","osteospermum","spring crocus","bearded iris","windflower","tree poppy","gazania","azalea","water lily","rose","thorn apple","morning glory","passion flower","lotus","toad lily","anthurium","frangipani","clematis","hibiscus","columbine","desert-rose","tree mallow","magnolia","cyclamen","watercress","canna lily","hippeastrum","bee balm","ball moss","foxglove","bougainvillea","camellia","mallow","mexican petunia","bromelia","blanket flower","trumpet creeper","blackberry lily"]


# ───────────────────────── Small CNN (REPLACE with your own class!) ─────────────────────────
class SmallCNN(nn.Module):
    """⚠️ لازم تطابق الكلاس اللي دربتوا بيه في الـ notebook بالظبط (أسماء الـ layers)."""
    def __init__(self, num_classes=102):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


# ───────────────────────── Model utils ─────────────────────────
MODELS = [k for k in MODEL_META if (MODELS_DIR / k / "model.pt").exists()]


def read_json(key, name):
    p = MODELS_DIR / key / name
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


@lru_cache(maxsize=8)
def load_model(key):
    cfg = read_json(key, "config.json") or {}
    n = int(cfg.get("num_classes", 102))
    obj = torch.load(MODELS_DIR / key / "model.pt", map_location="cpu", weights_only=False)
    if isinstance(obj, nn.Module):
        model = obj
    else:
        for k in ("state_dict", "model_state_dict", "model"):
            if isinstance(obj, dict) and isinstance(obj.get(k), dict):
                obj = obj[k]
                break
        sd = {k.replace("module.", "", 1): v for k, v in obj.items()}
        model = SmallCNN(n) if key == "small_cnn" else timm.create_model(
            cfg.get("model_name", key), pretrained=False, num_classes=n)
        model.load_state_dict(sd)
    return model.eval(), cfg


def img_size(cfg):
    s = cfg.get("img_size", 224)
    return int(s[0] if isinstance(s, (list, tuple)) else s)


def preprocess(cfg):
    mean = cfg.get("mean", [0.485, 0.456, 0.406])
    std = cfg.get("std", [0.229, 0.224, 0.225])
    s = img_size(cfg)
    return transforms.Compose([transforms.Resize((s, s)), transforms.ToTensor(), transforms.Normalize(mean, std)])


def class_names(cfg, n):
    names = cfg.get("class_names")
    if names and len(names) == n:
        return names
    return FLOWER_NAMES if n == len(FLOWER_NAMES) else [f"class {i}" for i in range(n)]


def predict(key, img):
    try:
        model, cfg = load_model(key)
        x = preprocess(cfg)(img).unsqueeze(0)
        t = time.perf_counter()
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        ms = (time.perf_counter() - t) * 1000
        top = torch.topk(probs, 5)
        names = class_names(cfg, probs.numel())
        return {"names": [names[i].title() for i in top.indices.tolist()], "probs": top.values.tolist(),
                "ms": ms, "params": sum(p.numel() for p in model.parameters()) / 1e6}
    except Exception as e:
        return {"error": str(e)}


def vit_reshape(t):
    n = t.size(1)
    s = int(math.sqrt(n))
    r = t[:, -s * s:, :].reshape(t.size(0), s, s, t.size(2))
    return r.permute(0, 3, 1, 2)


def gradcam(key, img):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    model, cfg = load_model(key)
    s = img_size(cfg)
    x = preprocess(cfg)(img).unsqueeze(0)
    rgb = np.array(img.resize((s, s))).astype(np.float32) / 255
    if hasattr(model, "blocks"):
        layer, rt = model.blocks[-1].norm1, vit_reshape
    elif hasattr(model, "stages"):
        layer, rt = model.stages[-1], None
    else:
        layer, rt = [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1], None
    with GradCAM(model=model, target_layers=[layer], reshape_transform=rt) as cam:
        gray = cam(input_tensor=x, targets=None)[0]
    return show_cam_on_image(rgb, gray, use_rgb=True)


# ───────────────────────── results.json parsing (schema-agnostic) ─────────────────────────
ACC_KEYS = {"test_acc", "test_accuracy", "accuracy", "acc", "top1", "top1_acc", "best_test_acc"}
F1_KEYS = {"f1", "macro_f1", "test_f1", "f1_macro"}


def find_key(d, names):
    if isinstance(d, dict):
        for k, v in d.items():
            if k.lower() in names and isinstance(v, (int, float)):
                return v
        for v in d.values():
            r = find_key(v, names)
            if r is not None:
                return r
    return None


def find_curves(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, list) and len(v) >= 2 and all(isinstance(x, (int, float)) for x in v):
                out[prefix + k] = v
            elif isinstance(v, dict):
                out.update(find_curves(v, prefix + k + "."))
    return out


def to_float(s):
    try:
        return float(str(s).replace("%", "").replace("_", "."))
    except ValueError:
        return None


def find_series(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        if len(d) >= 2 and all(to_float(k) is not None for k in d):
            vals = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    v = find_key(v, {"acc", "accuracy", "test_acc", "test_accuracy", "val_acc"})
                if isinstance(v, (int, float)):
                    vals[to_float(k)] = v
            if len(vals) >= 2:
                out[prefix.rstrip(".") or "series"] = vals
                return out
        for k, v in d.items():
            if isinstance(v, dict):
                out.update(find_series(v, prefix + k + "."))
    return out


def pct(v):
    return None if v is None else (v * 100 if v <= 1 else v)


# ───────────────────────── Figures ─────────────────────────
def style_fig(fig, h=340):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def top5_fig(p, color):
    fig = go.Figure(go.Bar(x=[v * 100 for v in p["probs"]][::-1], y=p["names"][::-1], orientation="h",
                           marker_color=color, text=[f"{v*100:.1f}%" for v in p["probs"]][::-1], textposition="outside"))
    fig.update_xaxes(range=[0, 115], title="Confidence (%)")
    fig.update_layout(title="Top-5 predictions")
    return style_fig(fig, 320)


def stats_html(p, m):
    if "error" in p:
        return f"<div style='color:#dc2626'>⚠️ Could not run this model: {p['error']}</div>"
    def card(t, v):
        return (f"<div style='flex:1;min-width:120px;padding:12px 16px;border-radius:12px;background:rgba(128,128,128,.1)'>"
                f"<div style='font-size:.75rem;opacity:.7'>{t}</div><div style='font-size:1.15rem;font-weight:700'>{v}</div></div>")
    return ("<div style='display:flex;gap:10px;flex-wrap:wrap'>"
            + card("Prediction", p["names"][0]) + card("Confidence", f"{p['probs'][0]*100:.1f}%")
            + card("Inference", f"{p['ms']:.0f} ms") + card("Params", f"{p['params']:.1f}M") + "</div>")


def model_results_figs(key):
    """Static figures built from results.json."""
    res = read_json(key, "results.json")
    if not res:
        return None, []
    acc, f1 = pct(find_key(res, ACC_KEYS)), pct(find_key(res, F1_KEYS))
    figs = []
    curves = find_curves(res)
    if curves:
        fig = go.Figure()
        for name, vals in curves.items():
            fig.add_trace(go.Scatter(x=list(range(1, len(vals) + 1)), y=vals, mode="lines+markers", name=name))
        fig.update_layout(title="Training curves", xaxis_title="Epoch")
        figs.append(style_fig(fig))
    for name, vals in find_series(res).items():
        xs = sorted(vals)
        fig = go.Figure(go.Scatter(x=xs, y=[pct(vals[x]) for x in xs], mode="lines+markers",
                                   line_color=MODEL_META[key]["color"]))
        fig.update_layout(title=name, yaxis_title="Accuracy (%)")
        figs.append(style_fig(fig, 300))
    cm = res.get("confusion_matrix") if isinstance(res, dict) else None
    if cm:
        figs.append(style_fig(px.imshow(np.array(cm), color_continuous_scale="Purples", title="Confusion matrix"), 480))
    summary = (f"**Test accuracy:** {acc:.2f}%" if acc is not None else "**Test accuracy:** —") + \
              (f"  ·  **Macro F1:** {f1:.2f}%" if f1 is not None else "")
    return summary, figs


# ───────────────────────── Inference callbacks ─────────────────────────
def analyze(img):
    if img is None:
        raise gr.Error("Upload a flower image first 🌸")
    img = img.convert("RGB")
    preds = {k: predict(k, img) for k in MODELS}
    outs = []
    for k in MODELS:
        p = preds[k]
        outs += [stats_html(p, MODEL_META[k]), None if "error" in p else top5_fig(p, MODEL_META[k]["color"])]

    ok = {k: p for k, p in preds.items() if "error" not in p}
    if not ok:
        return outs + ["", None, None, None, None]
    tops = {p["names"][0] for p in ok.values()}
    banner = (f"<div style='padding:12px 16px;border-radius:12px;background:#dcfce7;color:#166534'>✅ All models agree: <b>{next(iter(tops))}</b></div>"
              if len(tops) == 1 else
              f"<div style='padding:12px 16px;border-radius:12px;background:#fef3c7;color:#92400e'>⚠️ Models disagree — {len(tops)} different top-1 predictions</div>")
    df = pd.DataFrame([{"Model": MODEL_META[k]["label"], "Family": MODEL_META[k]["family"], "Top-1": p["names"][0],
                        "Confidence (%)": round(p["probs"][0] * 100, 2), "Inference (ms)": round(p["ms"], 1),
                        "Params (M)": round(p["params"], 1)} for k, p in ok.items()])
    cmap = {MODEL_META[k]["label"]: MODEL_META[k]["color"] for k in ok}
    f1 = px.bar(df, x="Model", y="Confidence (%)", color="Model", text="Top-1", color_discrete_map=cmap)
    f1.update_layout(title="Top-1 confidence", showlegend=False)
    f2 = px.scatter(df, x="Params (M)", y="Inference (ms)", size="Params (M)", color="Model", text="Model",
                    color_discrete_map=cmap)
    f2.update_traces(textposition="top center")
    f2.update_layout(title="Model size vs speed", showlegend=False)
    classes = list(dict.fromkeys(n for p in ok.values() for n in p["names"]))
    z = [[dict(zip(p["names"], [v * 100 for v in p["probs"]])).get(c, 0) for p in ok.values()] for c in classes]
    f3 = px.imshow(z, x=[MODEL_META[k]["label"] for k in ok], y=classes, color_continuous_scale="Purples",
                   text_auto=".1f", aspect="auto")
    f3.update_layout(title="Top-5 probability heatmap (%)")
    return outs + [banner, df, style_fig(f1), style_fig(f2), style_fig(f3, 80 + 38 * len(classes))]


def run_gradcam(img):
    if img is None:
        raise gr.Error("Upload a flower image first 🌸")
    img = img.convert("RGB")
    items = [(img.resize((224, 224)), "Original")]
    for k in MODELS:
        try:
            p = predict(k, img)
            items.append((gradcam(k, img), f"{MODEL_META[k]['label']} → {p['names'][0]} ({p['probs'][0]*100:.0f}%)"))
        except Exception as e:
            gr.Warning(f"{MODEL_META[k]['label']}: {e}")
    return items


# ───────────────────────── UI ─────────────────────────
HEADER = f"""
<div style="background:linear-gradient(120deg,#ec4899 0%,#8b5cf6 50%,#3b82f6 100%);padding:26px 30px;border-radius:18px;color:#fff;margin-bottom:8px">
  <div style="font-size:1.9rem;font-weight:800">🌸 {PROJECT_TITLE}</div>
  <div style="opacity:.92;margin-top:4px">{COURSE} · {TEAM}</div>
</div>"""

examples = [str(p) for p in sorted(EXAMPLES_DIR.glob("*.*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}] \
    if EXAMPLES_DIR.exists() else []

with gr.Blocks(title="Flowers-102 · CNN vs ViT") as demo:
    gr.HTML(HEADER)
    if not MODELS:
        gr.Markdown(f"### ❌ No models found in `{MODELS_DIR}/`. Expected `models/<name>/model.pt`.")

    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            inp = gr.Image(type="pil", label="Upload a flower image", height=320)
            btn = gr.Button("🔍 Analyze", variant="primary")
            if examples:
                gr.Examples(examples=examples, inputs=inp, label="Examples")
            gr.Markdown(f"✅ Loaded models: **{len(MODELS)}/4**")

        with gr.Column(scale=3):
            with gr.Tabs():
                with gr.Tab("🏠 Overview"):
                    gr.Markdown(
                        "### About the project\n"
                        "We fine-tuned and compared **CNN vs Vision Transformer** architectures on the **Oxford Flowers-102** "
                        "dataset (102 flower categories), against a small CNN baseline trained from scratch.\n\n"
                        "- **Baseline:** small CNN from scratch\n- **CNN:** ConvNeXt-Tiny (pretrained, fine-tuned)\n"
                        "- **Transformers:** ViT-Base/16 and DeiT-Base/16 (pretrained, fine-tuned)\n"
                        "- **Analysis:** accuracy, F1, confusion matrix, Grad-CAM, data-fraction ablation\n\n"
                        "👈 Upload a flower image, press **Analyze**, then browse the tabs.")

                model_outs = []
                for k in MODELS:
                    m = MODEL_META[k]
                    with gr.Tab(f"{m['icon']} {m['label']}"):
                        gr.Markdown(f"### {m['icon']} {m['label']}  ·  `{m['family']}`")
                        s_html = gr.HTML("<i>Press Analyze to see predictions.</i>")
                        s_plot = gr.Plot(label="Top-5")
                        model_outs += [s_html, s_plot]
                        gr.Markdown("#### 📈 Training & evaluation")
                        summary, figs = model_results_figs(k)
                        gr.Markdown(summary or "_No results.json for this model._")
                        for f in figs:
                            gr.Plot(value=f, label=None)
                        cfg = read_json(k, "config.json")
                        if cfg:
                            with gr.Accordion("⚙️ config.json", open=False):
                                gr.JSON(value=cfg)

                with gr.Tab("⚖️ Comparison"):
                    c_banner = gr.HTML()
                    c_df = gr.Dataframe(label="Side-by-side", interactive=False)
                    with gr.Row():
                        c_f1 = gr.Plot()
                        c_f2 = gr.Plot()
                    c_f3 = gr.Plot()

                with gr.Tab("🔥 Grad-CAM"):
                    gr.Markdown("Red regions = the areas that influenced the predicted class the most. "
                                "CNNs usually focus on local textures/petals, while ViTs spread attention across the flower.")
                    g_btn = gr.Button("Generate Grad-CAM", variant="primary")
                    g_gal = gr.Gallery(columns=5, height="auto", object_fit="contain", label="Grad-CAM")

                with gr.Tab("📊 Results"):
                    rows, allseries = [], {}
                    for k in MODELS:
                        res = read_json(k, "results.json") or {}
                        rows.append({"Model": MODEL_META[k]["label"], "Family": MODEL_META[k]["family"],
                                     "Test acc (%)": pct(find_key(res, ACC_KEYS)), "Macro F1 (%)": pct(find_key(res, F1_KEYS))})
                        for name, vals in find_series(res).items():
                            allseries[(MODEL_META[k]["label"], name)] = vals
                    rdf = pd.DataFrame(rows)
                    gr.Dataframe(value=rdf, interactive=False, label="Leaderboard")
                    if len(rdf) and rdf["Test acc (%)"].notna().any():
                        fig = px.bar(rdf, x="Model", y="Test acc (%)", color="Model", text_auto=".2f",
                                     color_discrete_map={MODEL_META[k]["label"]: MODEL_META[k]["color"] for k in MODELS})
                        fig.update_layout(title="Test accuracy leaderboard", showlegend=False)
                        gr.Plot(value=style_fig(fig))
                    if allseries:
                        fig = go.Figure()
                        for (label, name), vals in allseries.items():
                            xs = sorted(vals)
                            fig.add_trace(go.Scatter(x=xs, y=[pct(vals[x]) for x in xs], mode="lines+markers", name=f"{label} · {name}"))
                        fig.update_layout(title="Ablation: accuracy vs. training-data fraction / setting", yaxis_title="Accuracy (%)")
                        gr.Plot(value=style_fig(fig, 420))
                    gr.Markdown("#### Limitations\nFlowers-102 is small and class-balanced; results may differ on real-world photos "
                                "with clutter or unusual lighting. Visually similar classes (e.g., different dahlias or irises) "
                                "remain the main source of errors.")

    all_outs = model_outs + [c_banner, c_df, c_f1, c_f2, c_f3]
    btn.click(analyze, inputs=inp, outputs=all_outs)
    inp.upload(analyze, inputs=inp, outputs=all_outs)
    g_btn.click(run_gradcam, inputs=inp, outputs=g_gal)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
