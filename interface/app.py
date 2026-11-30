"""
Adversarial Saldırı Arayüzü
Bitirme Projesi: Derin Öğrenme Modellerinin Adversarial Saldırılara Karşı Performansının Değerlendirilmesi
Sudem Zeynep Yeşil, Sakarya Üniversitesi

Seçilen görüntü, seçilen saldırı yöntemi ve kaynak modelle bozulur; bozulan görüntü
ResNet-50 ve ViT-B/16 modellerine verilerek white-box, modeller arası ve
çözünürlükler arası (512 -> 224) sonuçlar karşılaştırılır.

Çalıştırma:  python app.py   ->  tarayıcıda http://127.0.0.1:7860
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import timm
import gradio as gr
from PIL import Image

torch.set_grad_enabled(True)
device = "cuda" if torch.cuda.is_available() else "cpu"
PRETRAINED = os.environ.get("NO_PRETRAINED") != "1"   # yalnızca test için


# ---------------------------------------------------------------------------
# 1. Modeller
# ---------------------------------------------------------------------------
class Normalized(nn.Module):
    """Normalizasyonu modelin içine alır; saldırı [0, 1] aralığındaki gerçek piksellere yapılır."""
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def load_models():
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    resnet = Normalized(torchvision.models.resnet50(weights=w if PRETRAINED else None),
                        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    vit_raw = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k",
                                pretrained=PRETRAINED, dynamic_img_size=True)
    cfg = timm.data.resolve_model_data_config(vit_raw)
    vit = Normalized(vit_raw, cfg["mean"], cfg["std"])

    ms = {"ResNet-50": resnet, "ViT-B/16": vit}
    for m in ms.values():
        m.eval().to(device)
        for p in m.parameters():
            p.requires_grad_(False)          # ağırlıklar sabit, yalnızca girdiye göre gradyan alınır
    return ms, w.meta["categories"]


print(f"Modeller yükleniyor ({device})...")
MODELS, CLASSES = load_models()
print("Modeller hazır.")

# Imagenette: ara rapordaki veri seti (10 sınıf, doğrulama setinden sınıf başına 20 resim)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def data_dir():
    """Tam boyutlu sürüm indirildiyse onu, yoksa 320 piksellik sürümü kullanır."""
    tam = os.path.join(BASE_DIR, "ornekler_tam")
    return tam if os.path.exists(os.path.join(tam, "TAMAM.txt")) else os.path.join(BASE_DIR, "ornekler")
IMAGENETTE = [  # (klasör, ImageNet sınıf no, Türkçe ad)
    ("n01440764", 0, "Kadife balığı (tench)"),
    ("n02102040", 217, "İngiliz springer spanieli"),
    ("n02979186", 482, "Kaset çalar"),
    ("n03000684", 491, "Motorlu testere"),
    ("n03028079", 497, "Kilise"),
    ("n03394916", 566, "Korno (French horn)"),
    ("n03417042", 569, "Çöp kamyonu"),
    ("n03425413", 571, "Benzin pompası"),
    ("n03445777", 574, "Golf topu"),
    ("n03888257", 701, "Paraşüt"),
]
CLASS_NAMES = [c[2] for c in IMAGENETTE]


def class_files(cls_name):
    wnid, idx, _ = IMAGENETTE[CLASS_NAMES.index(cls_name)]
    d = os.path.join(data_dir(), wnid)
    files = sorted(os.listdir(d)) if os.path.isdir(d) else []
    return [os.path.join(d, f) for f in files], idx


HAS_DATA = os.path.isdir(data_dir())


# ---------------------------------------------------------------------------
# 2. Saldırılar (L∞, hedefsiz)
# ---------------------------------------------------------------------------
def grad_of(model, x, y):
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    return torch.autograd.grad(loss, x)[0]


def fgsm(model, x, y, eps):
    return (x + eps * grad_of(model, x, y).sign()).clamp(0, 1)


def pgd(model, x, y, eps, alpha=2 / 255, steps=10):
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)   # rastgele başlangıç
    for _ in range(steps):
        x_adv = x_adv + alpha * grad_of(model, x_adv, y).sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1)          # ε-topuna izdüşüm
    return x_adv


def mi_fgsm(model, x, y, eps, steps=10, mu=1.0):
    alpha = eps / steps
    g = torch.zeros_like(x)
    x_adv = x.clone()
    for _ in range(steps):
        grad = grad_of(model, x_adv, y)
        g = mu * g + grad / grad.abs().mean(dim=(1, 2, 3), keepdim=True)   # momentum
        x_adv = x_adv + alpha * g.sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1)
    return x_adv


def input_diversity(x, p=0.5, low=0.9):
    """p olasılıkla görüntüyü %90–100 boyutuna küçültüp rastgele dolgu ile eski boyuta getirir."""
    if torch.rand(1).item() >= p:
        return x
    h = x.shape[-1]
    rnd = int(torch.randint(int(h * low), h + 1, (1,)).item())
    x_r = F.interpolate(x, size=(rnd, rnd), mode="nearest")
    pad = h - rnd
    top = int(torch.randint(0, pad + 1, (1,)).item())
    left = int(torch.randint(0, pad + 1, (1,)).item())
    return F.pad(x_r, (left, pad - left, top, pad - top), value=0)


def di_fgsm(model, x, y, eps, steps=10):
    alpha = eps / steps
    x_adv = x.clone()
    for _ in range(steps):
        xa = x_adv.clone().requires_grad_(True)
        loss = F.cross_entropy(model(input_diversity(xa)), y)
        grad = torch.autograd.grad(loss, xa)[0]           # gradyan dönüştürülmüş görüntüde
        x_adv = x_adv + alpha * grad.sign()                # gürültü orijinal görüntüye
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1)
    return x_adv


ATTACKS = {"FGSM": fgsm, "PGD": pgd, "MI-FGSM": mi_fgsm, "DI-FGSM": di_fgsm}


# ---------------------------------------------------------------------------
# 3. Yardımcı fonksiyonlar
# ---------------------------------------------------------------------------
def to_tensor(img: Image.Image, size: int):
    """Deneylerdeki ön işlemle aynı: Resize(size) + CenterCrop(size), [0, 1] aralığında [1, 3, H, W]."""
    tf = torchvision.transforms.Compose([torchvision.transforms.Resize(size),
                                         torchvision.transforms.CenterCrop(size),
                                         torchvision.transforms.ToTensor()])
    return tf(img.convert("RGB")).unsqueeze(0).to(device)


def to_image(x):
    return (x[0].detach().permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def downscale(x, size=224):
    return F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)


@torch.no_grad()
def predict(model, x):
    p = F.softmax(model(x), dim=1)[0]
    conf, idx = p.max(0)
    return int(idx), float(conf), p


def top5(p):
    v, i = p.topk(5)
    return {CLASSES[int(k)]: float(c) for c, k in zip(v, i)}


# ---------------------------------------------------------------------------
# 4. Ana işlem
# ---------------------------------------------------------------------------
def run(img, attack, eps_txt, source, res_txt, clf_name, true_idx=None):
    if img is None:
        raise gr.Error("Lütfen önce bir görüntü yükleyin.")

    eps = int(eps_txt.split("/")[0]) / 255
    res = int(res_txt.split("×")[0])
    src_model = MODELS[source]

    x = to_tensor(img, res)
    if true_idx is None:                                  # kendi resmi: kaynak modelin temiz tahmini
        y, _, _ = predict(src_model, x)
    else:                                                 # veri setinden: gerçek etiket (deneylerdeki gibi)
        y = int(true_idx)
    y = torch.tensor([y], device=device)

    t0 = time.time()
    x_adv = ATTACKS[attack](src_model, x, y, eps)
    elapsed = time.time() - t0

    delta = (x_adv - x)
    noise_vis = to_image((delta / (2 * eps) + 0.5).clamp(0, 1))   # gürültü görünür olsun diye büyütüldü

    # Çapraz test tablosu
    inputs = [(f"{res}×{res}", x, x_adv)]
    if res == 512:
        inputs.append(("512 → 224 (küçültülmüş)", downscale(x), downscale(x_adv)))

    rows, fooled_total, visuals = [], 0, []
    for inp_name, xc, xa in inputs:
        preds = []
        for name, m in MODELS.items():
            c0, p0, _ = predict(m, xc)
            c1, p1, _ = predict(m, xa)
            if true_idx is None:
                fooled = c0 != c1                             # tahmin değişti mi?
                res_txt_ = "Kandırıldı" if fooled else "Dayandı"
            else:
                ok0, ok1 = c0 == true_idx, c1 == true_idx
                fooled = ok0 and not ok1
                res_txt_ = ("Kandırıldı" if fooled else "Dayandı") if ok0 else "Zaten yanlış"
            fooled_total += fooled
            kind = "White-box" if name == source else "Transfer"
            if inp_name.startswith("512 →"):
                kind += " + küçültme"
            preds.append(f"{name}: {CLASSES[c0]} → {CLASSES[c1]}")
            rows.append([name, inp_name, kind,
                         f"{CLASSES[c0]} ({p0:.2f})",
                         f"{CLASSES[c1]} ({p1:.2f})",
                         res_txt_])
        d = xa - xc
        visuals.append((to_image(xa), f"Bozulan görüntü ({inp_name}) | " + " | ".join(preds)))
        visuals.append((to_image((d / (2 * eps) + 0.5).clamp(0, 1)),
                        f"Gürültü ({inp_name}), en büyük değişim {d.abs().max().item() * 255:.1f}/255"))

    # Seçilen sınıflandırma modeli için ilk 5 tahmin (çizimdeki alt bölüm)
    clf = MODELS[clf_name]
    _, _, p_clean = predict(clf, x)
    _, _, p_adv = predict(clf, x_adv)

    linf = delta.abs().max().item() * 255
    truth = f"**Gerçek sınıf:** {CLASSES[int(true_idx)]}  \n" if true_idx is not None else ""
    info = truth + (f"**Saldırı:** {attack} | **ε:** {eps_txt} | **Kaynak model:** {source} | "
            f"**Çözünürlük:** {res}×{res}  \n"
            f"**Süre:** {elapsed:.1f} sn ({device.upper()}) | "
            f"**En büyük piksel değişimi:** {linf:.1f}/255 | "
            f"**Kandırılan test:** {fooled_total}/{len(rows)}")

    return (to_image(x), to_image(x_adv), noise_vis, rows, visuals,
            top5(p_clean), top5(p_adv), info)


# ---------------------------------------------------------------------------
# 5. Arayüz
# ---------------------------------------------------------------------------
with gr.Blocks(title="Adversarial Saldırı Arayüzü") as demo:
    gr.Markdown("# Adversarial Saldırı Arayüzü\n"
                "Görüntüyü seçilen yöntem ve modelle bozun, ardından bozulan görüntünün "
                "ResNet-50 ve ViT-B/16 üzerindeki etkisini karşılaştırın.")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Saldırı ayarları")
            true_idx = gr.State(None)
            with gr.Accordion("Imagenette veri setinden seç", open=HAS_DATA):
                if not HAS_DATA:
                    gr.Markdown("Veri seti bulunamadı. `python veri_hazirla.py` ile indirin.")
                cls_dd = gr.Dropdown(CLASS_NAMES, value=CLASS_NAMES[1], label="Sınıf")
                gallery = gr.Gallery(value=class_files(CLASS_NAMES[1])[0], columns=4, height=260,
                                     label="Doğrulama resimleri (birine tıklayın)", allow_preview=False)
            img_in = gr.Image(type="pil", label="Seçilen / yüklenen görüntü", height=260)
            btn = gr.Button("Saldır", variant="primary")
            attack = gr.Radio(list(ATTACKS), value="PGD", label="Saldırı yöntemi")
            eps = gr.Radio(["2/255", "4/255", "8/255", "16/255"], value="8/255",
                           label="Pertürbasyon bütçesi (ε)")
            source = gr.Radio(list(MODELS), value="ResNet-50", label="Saldırı için kaynak model")
            res = gr.Radio(["224×224", "512×512"], value="224×224", label="Çözünürlük")
            clf = gr.Radio(list(MODELS), value="ResNet-50", label="Sınıflandırma modeli (ilk 5 tahmin)")

        with gr.Column(scale=2):
            gr.Markdown("### 2. Görüntüler")
            with gr.Row():
                out_clean = gr.Image(label="Orijinal", height=230)
                out_adv = gr.Image(label="Bozulan görüntü (adversarial)", height=230)
                out_noise = gr.Image(label="Eklenen gürültü (büyütülmüş)", height=230)
            info = gr.Markdown()

            gr.Markdown("### 3. Çapraz test")
            table = gr.Dataframe(headers=["Test edilen model", "Girdi", "Test türü",
                                          "Orijinal tahmin (güven)", "Adversarial tahmin (güven)",
                                          "Sonuç"],
                                 interactive=False, wrap=True)
            cross_gal = gr.Gallery(label="Çapraz test görselleri (tahminler: temiz → saldırı sonrası)",
                                   columns=4, height=300, object_fit="contain")

            gr.Markdown("### 4. Seçilen sınıflandırma modelinin ilk 5 tahmini")
            with gr.Row():
                lbl_clean = gr.Label(num_top_classes=5, label="Orijinal görüntü")
                lbl_adv = gr.Label(num_top_classes=5, label="Bozulan görüntü")

    cls_dd.change(lambda c: class_files(c)[0], cls_dd, gallery)

    def pick(c, evt: gr.SelectData):
        files, idx = class_files(c)
        return Image.open(files[evt.index]).convert("RGB"), idx

    gallery.select(pick, cls_dd, [img_in, true_idx])
    img_in.upload(lambda: None, None, true_idx)          # kendi resmi yüklenince gerçek etiket bilinmez

    btn.click(run, [img_in, attack, eps, source, res, clf, true_idx],
              [out_clean, out_adv, out_noise, table, cross_gal, lbl_clean, lbl_adv, info])

if __name__ == "__main__":
    demo.launch(inbrowser=True)
