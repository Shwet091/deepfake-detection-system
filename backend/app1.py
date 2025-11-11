# ------------------ IMPORTS ------------------
import os, io, base64, re
from typing import Tuple, Optional, List, Dict

import numpy as np
import cv2
from PIL import Image

from fastapi import FastAPI, File, UploadFile, Form, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import tensorflow as tf
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import vit_b_16

from mtcnn import MTCNN

# ------------------ PATHS ------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESNET_PATH = os.path.join(MODELS_DIR, "dfd_resnet50v2_final.keras")
VIT_PATH    = os.path.join(MODELS_DIR, "vit_final.pth")
TARGET_SIZE = 224

# ------------------ FASTAPI ------------------
app = FastAPI(title="Deepfake Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # restrict in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ GLOBALS ------------------
tf_resnet = None
torch_vit = None
device = "cuda" if torch.cuda.is_available() else "cpu"
detector = MTCNN()  # used when user ticks "Face-focus"

# ------------------ HELPERS ------------------
def normalize_model_name(name: str) -> str:
    if not name:
        return "vit"
    s = re.sub(r"[^a-z0-9]", "", name.lower())
    if "ensemble" in s:
        return "ensemble"
    if "resnet" in s:
        return "resnet50"
    if "vit" in s or "visiontransformer" in s:
        return "vit"
    return "vit"

def pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def as_is_224_pil(img_bgr: np.ndarray) -> Image.Image:
    h, w = img_bgr.shape[:2]
    if (h, w) == (TARGET_SIZE, TARGET_SIZE):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    resized = cv2.resize(img_bgr, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def face224_like_extractor(img_bgr: np.ndarray) -> Image.Image:
    # Note: your extractor used MTCNN on cv2 frames (BGR). Keeping it identical.
    dets = detector.detect_faces(img_bgr)
    if not dets:
        raise ValueError("No face detected")
    dets = sorted(dets, key=lambda r: r['box'][2] * r['box'][3], reverse=True)
    x, y, w, h = dets[0]["box"]
    x, y = max(0, x), max(0, y)
    face = img_bgr[y:y+h, x:x+w]
    if face.size == 0:
        raise ValueError("Empty face crop")
    face_224 = cv2.resize(face, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_CUBIC)
    face_rgb = cv2.cvtColor(face_224, cv2.COLOR_BGR2RGB)
    return Image.fromarray(face_rgb)

# ------------------ LOADERS ------------------
def load_resnet():
    global tf_resnet
    if tf_resnet is not None:
        return tf_resnet
    if not os.path.exists(RESNET_PATH):
        raise FileNotFoundError(f"ResNet model not found at {RESNET_PATH}")
    print("🔍 Loading ResNet50V2 (.keras)...")
    tf_resnet = tf.keras.models.load_model(RESNET_PATH, compile=False)
    print("✅ ResNet50V2 ready")
    return tf_resnet

def load_vit():
    global torch_vit
    if torch_vit is not None:
        return torch_vit
    if not os.path.exists(VIT_PATH):
        raise FileNotFoundError(f"ViT model not found at {VIT_PATH}")
    print("🔍 Loading ViT (.pth)...")
    # Try TorchScript
    try:
        model = torch.jit.load(VIT_PATH, map_location=device)
        model.eval()
        torch_vit = model
        print("✅ ViT (TorchScript) ready")
        return torch_vit
    except Exception:
        pass
    # Load into vit_b_16 backbone
    state = torch.load(VIT_PATH, map_location=device)
    if isinstance(state, dict):
        if "model_state_dict" in state: state = state["model_state_dict"]
        elif "state_dict" in state:     state = state["state_dict"]
    model = vit_b_16(weights=None)
    in_feats = model.heads.head.in_features
    out_classes = state.get("heads.head.weight", torch.zeros((2, in_feats))).shape[0] or 2
    model.heads.head = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(in_feats, out_classes))
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    torch_vit = model
    print("✅ ViT ready")
    return torch_vit

# ------------------ PREPROCESS ------------------
def preprocess_for_resnet(pil_img: Image.Image) -> np.ndarray:
    if pil_img.size != (TARGET_SIZE, TARGET_SIZE):
        pil_img = pil_img.resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR)
    arr = np.asarray(pil_img).astype("float32")
    arr = tf.keras.applications.resnet_v2.preprocess_input(arr)  # [-1,1]
    return np.expand_dims(arr, axis=0)  # [1,224,224,3]

def preprocess_for_vit(pil_img: Image.Image) -> torch.Tensor:
    tfm = transforms.Compose([
        transforms.Resize((TARGET_SIZE, TARGET_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    return tfm(pil_img).unsqueeze(0).to(device)

# ------------------ TTA (orig + hflip) returning p_real ------------------
def resnet_prob_real_tta(model, pil_img: Image.Image) -> float:
    # Keras binary sigmoid -> class-1 prob = REAL
    x1 = preprocess_for_resnet(pil_img)
    p1_real = float(model(x1, training=False).numpy().reshape(-1)[0])
    x2 = preprocess_for_resnet(pil_img.transpose(Image.FLIP_LEFT_RIGHT))
    p2_real = float(model(x2, training=False).numpy().reshape(-1)[0])
    return (p1_real + p2_real) / 2.0

def vit_prob_real_tta(model, pil_img: Image.Image) -> float:
    # softmax[:,1] = prob of class index 1 = REAL
    x1 = preprocess_for_vit(pil_img)
    with torch.no_grad():
        p1_real = float(F.softmax(model(x1), dim=-1)[0][1].item())
    x2 = preprocess_for_vit(pil_img.transpose(Image.FLIP_LEFT_RIGHT))
    with torch.no_grad():
        p2_real = float(F.softmax(model(x2), dim=-1)[0][1].item())
    return (p1_real + p2_real) / 2.0

# ------------------ STARTUP ------------------
@app.on_event("startup")
def _startup():
    load_resnet()
    load_vit()

# ------------------ PREDICT (single model) ------------------
@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model: str = Form(...),                 # "resnet50" | "vit" | "ensemble"
    # 👇 map current frontend flags to your original behavior
    face_focus: Optional[str] = Form("false"),   # "true" => face224_like_extractor
    fallback_center: Optional[str] = Form("true")
):
    raw_model = model
    model = normalize_model_name(model)

    try:
        data = await file.read()
        arr = np.frombuffer(data, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return JSONResponse(status_code=400, content={"error": "Invalid image"})

        # Map flags -> your original preprocess choices
        use_face = str(face_focus).lower() in {"1","true","yes","on"}
        use_fallback = str(fallback_center).lower() in {"1","true","yes","on"}

        if use_face:
            try:
                pil_img = face224_like_extractor(img_bgr)
                pre_info = "face224_exact"
            except Exception as e:
                if use_fallback:
                    pil_img = as_is_224_pil(img_bgr)
                    pre_info = "as_is_224_fallback"
                else:
                    return JSONResponse(status_code=400, content={"error": f"No face detected: {e}"})
        else:
            pil_img = as_is_224_pil(img_bgr)
            pre_info = "as_is_224"

        # Inference
        if model == "resnet50":
            net = load_resnet()
            p_real = resnet_prob_real_tta(net, pil_img)
            used_model = "resnet50"

        elif model == "vit":
            vit = load_vit()
            p_real = vit_prob_real_tta(vit, pil_img)
            used_model = "vit"

        else:  # ensemble inside /predict (kept for backward-compat)
            net = load_resnet()
            vit = load_vit()
            p_r = resnet_prob_real_tta(net, pil_img)
            p_v = vit_prob_real_tta(vit, pil_img)
            p_real = (p_r + p_v) / 2.0
            used_model = "ensemble"

        label = "REAL" if p_real >= 0.5 else "FAKE"
        confidence = p_real if label == "REAL" else (1 - p_real)

        print(f"[Predict] recv='{raw_model}' norm='{model}' used='{used_model}' pre='{pre_info}' p_real={p_real:.4f} label={label}")

        return {
            "label": label,
            "confidence": confidence,
            "model": used_model,
            "processed_image_b64": "data:image/png;base64," + pil_to_b64(pil_img),
        }

    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})

# ------------------ PREDICT (ensemble with weights) ------------------
@app.post("/predict_ensemble")
async def predict_ensemble(
    file: UploadFile = File(...),
    w_resnet: Optional[str] = Form("0.5"),
    w_vit: Optional[str] = Form("0.5"),
    face_focus: Optional[str] = Form("false"),
    fallback_center: Optional[str] = Form("true")
):
    try:
        data = await file.read()
        arr = np.frombuffer(data, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return JSONResponse(status_code=400, content={"error": "Invalid image"})

        use_face = str(face_focus).lower() in {"1","true","yes","on"}
        use_fallback = str(fallback_center).lower() in {"1","true","yes","on"}

        if use_face:
            try:
                pil_img = face224_like_extractor(img_bgr)
            except Exception:
                if use_fallback:
                    pil_img = as_is_224_pil(img_bgr)
                else:
                    return JSONResponse(status_code=400, content={"error": "No face detected"})
        else:
            pil_img = as_is_224_pil(img_bgr)

        # normalize weights
        try: wr = float(w_resnet)
        except: wr = 0.5
        try: wv = float(w_vit)
        except: wv = 0.5
        s = max(wr + wv, 1e-6)
        wr, wv = wr / s, wv / s

        net = load_resnet()
        vit = load_vit()

        p_r = resnet_prob_real_tta(net, pil_img)
        p_v = vit_prob_real_tta(vit, pil_img)
        p_real = wr * p_r + wv * p_v

        label = "REAL" if p_real >= 0.5 else "FAKE"
        confidence = p_real if label == "REAL" else (1 - p_real)

        return {
            "label": label,
            "confidence": confidence,
            "model": "ensemble",
            "processed_image_b64": "data:image/png;base64," + pil_to_b64(pil_img),
            "details": {
                "p_real_resnet": p_r,
                "p_real_vit": p_v,
                "p_real_ens": p_real,
                "w_resnet": wr,
                "w_vit": wv
            }
        }

    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})

# ======================================================================
#                          📎 Chatbot / FAQ
# ======================================================================

# =========================
# ======================================================================
#                          📎 Chatbot / FAQ
# ======================================================================
from typing import List, Dict
from fastapi import Body
import string

# ---- Predefined FAQs (kept simple and safe) ----
FAQ_ITEMS: List[Dict[str, str]] = [
    {
        "id": "what_is_app",
        "q": "What does this web app do?",
        "a": "It checks if a face image is REAL or FAKE (deepfake) using ResNet-50 and Vision Transformer, and you can combine them via Ensemble.",
        "tags": "overview purpose about detect deepfake real fake",
    },
    {
        "id": "what_is_resnet",
        "q": "What is ResNet-50?",
        "a": "A convolutional neural network with residual blocks. It learns local visual patterns and outputs p(REAL) from a 224×224 face crop.",
        "tags": "resnet cnn residual convolution",
    },
    {
        "id": "what_is_vit",
        "q": "What is ViT (Vision Transformer)?",
        "a": "A transformer for images that attends to patches. Often robust to lighting/pose changes. It also outputs p(REAL).",
        "tags": "vit transformer patches attention",
    },
    {
        "id": "what_is_ensemble",
        "q": "What is Ensemble mode?",
        "a": "It blends probabilities from both models using weight sliders, e.g., 0.6 ViT + 0.4 ResNet, for steadier predictions.",
        "tags": "ensemble combine average weight",
    },
    {
        "id": "what_are_weights",
        "q": "What are the weights sliders?",
        "a": "They set how much each model contributes. The server normalizes them to sum to 1.",
        "tags": "weights sliders influence normalize",
    },
    {
        "id": "what_if_change_weights",
        "q": "What happens if I change weights?",
        "a": "Final p(REAL) = w_resnet×p_real_resnet + w_vit×p_real_vit. More weight = more influence.",
        "tags": "weights effect blend",
    },
    {
        "id": "what_is_face_focus",
        "q": "What is Face-focus + 224×224?",
        "a": "Runs MTCNN face detection, crops the biggest face, and resizes to 224×224—exactly like training.",
        "tags": "face focus mtcnn crop 224 resize",
    },
    {
        "id": "why_confidence_low",
        "q": "Why can confidence be low?",
        "a": "Confidence is the distance from 0.5 after combining models. Ambiguous images or conflicting model signals can lower it.",
        "tags": "confidence probability certainty low",
    },
]

# ---- fuzzy matching helpers ----
_PUNCT = str.maketrans("", "", string.punctuation)
_STOP = {
    "a","an","the","is","are","of","to","for","and","or","in","on",
    "what","does","do","this","it","with","if","why","how","my"
}

def _norm(s: str) -> list[str]:
    s = (s or "").lower().translate(_PUNCT)
    return [t for t in s.split() if t and t not in _STOP]

def _score(q: str, item: Dict[str, str]) -> float:
    uq = set(_norm(q))
    if not uq:
        return 0.0
    bag = (item["q"] + " " + item.get("tags", "")).lower()
    tq = set(_norm(bag))
    inter = len(uq & tq)
    union = len(uq | tq) or 1
    return inter / union

# ---- endpoints ----
@app.get("/chatbot/faqs")
def chatbot_faqs():
    # Return both question and answer so the frontend can show answer instantly
    return {
        "faqs": [
            {"key": it["id"], "question": it["q"], "answer": it["a"]}
            for it in FAQ_ITEMS
        ]
    }

@app.post("/chatbot/ask")
def chatbot_ask(payload: Dict[str, str] = Body(...)):
    """
    Accepts either:
      - {"id": "<faq id>"} for an exact answer, or
      - {"question": "<free text>"} for fuzzy match.
    """
    pid = (payload or {}).get("id", "").strip()
    if pid:
        for it in FAQ_ITEMS:
            if it["id"] == pid:
                return {
                    "id": it["id"],
                    "matched_question": it["q"],
                    "answer": it["a"],
                    "confidence": 1.0,
                }
        return {"answer": "I couldn't find that topic.", "matched_question": "", "confidence": 0.0}

    q = (payload or {}).get("question", "").strip()
    if not q:
        return {"answer": "Please pick a question.", "matched_question": "", "confidence": 0.0}

    best, best_s = None, -1.0
    for it in FAQ_ITEMS:
        s = _score(q, it)
        if s > best_s:
            best_s, best = s, it
    conf = float(min(1.0, max(0.0, best_s * 1.15)))
    return {
        "id": best["id"],
        "matched_question": best["q"],
        "answer": best["a"],
        "confidence": round(conf, 3),
    }
