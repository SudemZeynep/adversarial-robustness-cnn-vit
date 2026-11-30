# Interactive Adversarial Attack Interface

Gradio interface for the graduation project *Evaluating the Performance of Deep Learning Models Against Adversarial Attacks*.

A selected image is perturbed with a chosen attack (FGSM, PGD, MI-FGSM, DI-FGSM), perturbation budget (ε = 2, 4, 8, 16 /255) and source model (ResNet-50 or ViT-B/16). The adversarial image is then given to both models, so that white-box, cross-model and cross-resolution (512 → 224) results can be compared side by side.

## Files

| File | Purpose |
|---|---|
| `app.py` | Models, attacks, cross-test logic and the Gradio interface |
| `veri_hazirla.py` | Downloads Imagenette and selects the same 200 validation images as `02_pretrained_setup.ipynb` (20 per class, `seed=0`) |
| `calistir.bat` | Windows launcher: creates a Python 3.13 environment, installs the packages, prepares the images and starts the interface |
| `requirements.txt` | Required packages |

## Running (Windows)

Double-click `calistir.bat`. The first run installs the packages and downloads the model weights and the Imagenette images (about 1.5 GB); later runs start in about 20 seconds. The interface opens at http://127.0.0.1:7860.

Manual start on any OS:

```
pip install -r requirements.txt
python veri_hazirla.py tam   # optional: experiment images
python app.py
```

The interface runs on a CPU; a 10-step PGD attack at 224 × 224 takes about 2 seconds. The interface labels are in Turkish.
