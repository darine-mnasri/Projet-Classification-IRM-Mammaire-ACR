from pathlib import Path
import numpy as np
import streamlit as st
import torch
from matplotlib import colormaps
from PIL import Image
from irm_model import preprocess, to_tensor, build, gradcam

HERE = Path(__file__).parent

@st.cache_resource
def load():
    b = torch.load(HERE / "modele_final.pt", map_location="cpu")
    encoder, head = build(b["name"])
    encoder.load_state_dict(b["encoder"]); head.load_state_dict(b["head"])
    return b, encoder.eval(), head.eval()

st.title("Classification d'IRM mammaires (ACR2 à ACR5)")
bundle, encoder, head = load()
st.warning(f"Prototype académique, non destiné au diagnostic. Macro-F1 en validation croisée : "
           f"{bundle['macro_f1_cv']:.2f} (hasard environ 0,25).")
files = st.file_uploader("Coupes d'un même sein (une ou plusieurs)", type=["jpg", "jpeg", "png"],
                         accept_multiple_files=True)
if files:
    x = to_tensor([preprocess(Image.open(f)) for f in files])
    probs, cams = gradcam(bundle["name"], encoder, head, x)
    st.subheader(f"Classe prédite : {bundle['classes'][int(probs.argmax())]}")
    for c, p in zip(bundle["classes"], probs):
        st.progress(float(p), text=f"{c} : {p:.1%}")
    for f, img, cam in zip(files[:8], x[:, 0].detach().cpu().numpy(), cams):
        left, right = st.columns(2)
        left.image(Image.open(f), caption=f.name)
        overlay = 0.65 * np.stack([img] * 3, -1) + 0.35 * colormaps["jet"](cam)[..., :3]
        right.image(overlay, caption="Grad-CAM (indicatif)")
