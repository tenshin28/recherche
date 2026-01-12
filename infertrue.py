#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Exports:
  1) unified_votes.csv  -> votes agrégés par morceau (id), méthode, détecteur, modèle
  2) unified_long.csv   -> 1 ligne par segment ET par modèle (CLAP + SONICS)

- CLAP:
  - full: 1 ligne par fichier .npy et par modèle (svc/rf/knn)
  - segments: 1 ligne par segment .npy et par modèle
- SONICS:
  - full + segments: 1 ligne par mp3 et par modèle SONICS, avec prob_fake/logit

A lancer depuis la racine du projet:
  python unify_clap_sonics_votes_and_long.py
"""

import os
import csv
import glob
import time
import joblib
from pathlib import Path
from collections import defaultdict

import numpy as np

# SONICS
import torch
import librosa
from sonics import HFAudioClassifier


# =========================
# CONFIG À ADAPTER
# =========================

# ---- CLAP bundle (scaler + models)
CLAP_BUNDLE_PATH = "models_and_scaler.pkl"
CLAP_MODEL_NAMES = ["svc", "rf", "knn"]

# ---- CLAP embeddings (npy)
CLAP_EMB_FULL = "./my_audio/embeddings/clap-laion-music"

CLAP_EMB_SEGMENTS = {
    "30s": "./my_audio/segments_30s/embeddings/clap-laion-music",
    "15s": "./my_audio/segments_15s/embeddings/clap-laion-music",
    "5s":  "./my_audio/segments_5s/embeddings/clap-laion-music",
}

# ---- SONICS audio folders (mp3)
SONICS_AUDIO_DIRS = {
    "full": "./my_audio",
    "30s": "./my_audio/segments_30s",
    "15s": "./my_audio/segments_15s",
    "5s":  "./my_audio/segments_5s",
}

SONICS_MODELS = [
    "awsaf49/sonics-spectttra-alpha-5s",
    "awsaf49/sonics-spectttra-beta-5s",
    "awsaf49/sonics-spectttra-gamma-5s",
    "awsaf49/sonics-spectttra-alpha-120s",
    "awsaf49/sonics-spectttra-beta-120s",
    "awsaf49/sonics-spectttra-gamma-120s",
]

# ---- Output
OUT_AGG = "unified_votes1.csv"
OUT_LONG = "unified_long1.csv"

AI_LABEL = "AI"
NONAI_LABEL = "nonAI"

# ---- SONICS settings
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SR_TARGET = 16000  # comme le gradio


# =========================
# HELPERS
# =========================

def extract_id_from_filename(name: str) -> str:
    # id = 3 premiers chars (ex: 005__...)
    return name[:3]

def safe_list_npy(folder: str):
    return sorted(glob.glob(os.path.join(folder, "*.npy")))

def safe_list_mp3(folder: str):
    return sorted(Path(folder).glob("*.mp3"))

def decision_majority(ai: int, nonai: int) -> str:
    if ai > nonai:
        return AI_LABEL
    if nonai > ai:
        return NONAI_LABEL
    return "tie"

def add_vote(votes_dict, key, decision):
    votes_dict[key]["total"] += 1
    if decision == AI_LABEL:
        votes_dict[key]["AI"] += 1
    else:
        votes_dict[key]["nonAI"] += 1

def parse_segment_index_from_stem(stem: str):
    """
    Essaie d'extraire un index de segment depuis le nom.
    Exemples possibles: 005__xxx_seg00012, 005__xxx__00012, etc.
    Si non trouvé -> ""
    """
    # heuristique simple: dernier token numérique
    import re
    m = re.findall(r"(\d+)$", stem)
    return m[0] if m else ""


# =========================
# CLAP
# =========================

def load_clap_bundle():
    bundle = joblib.load(CLAP_BUNDLE_PATH)
    scaler = bundle["scaler"]
    models = bundle["models"]
    for m in CLAP_MODEL_NAMES:
        if m not in models:
            raise SystemExit(f"[CLAP] Modèle '{m}' absent dans bundle['models']")
    return scaler, models

def clap_predict_parent_child(models, scaler, model_name: str, emb_path: str):
    """
    Retourne parent, child.
    parent: AI/nonAI
    child : suno/udio/lastfm/...
    """
    X = np.load(emb_path)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    Xs = scaler.transform(X)
    y = models[model_name].predict(Xs)  # shape (1,2)
    parent = str(y[0, 0])
    child = str(y[0, 1]) if y.shape[1] > 1 else ""
    return parent, child


# =========================
# SONICS
# =========================

def extract_middle_chunk(audio: np.ndarray, chunk_samples: int) -> np.ndarray:
    """
    même logique que ton gradio SONICS: chunk centré sur le milieu + padding
    """
    if chunk_samples <= 0:
        return audio

    total_chunks = len(audio) // chunk_samples
    middle_chunk_idx = total_chunks // 2
    start = middle_chunk_idx * chunk_samples
    end = start + chunk_samples

    chunk = audio[start:end]
    if len(chunk) < chunk_samples:
        chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
    return chunk

@torch.no_grad()
def sonics_predict_one(model: torch.nn.Module, mp3_path: str):
    """
    Retourne:
      decision (AI/nonAI), prob_fake, logit, max_time, audio_seconds
    """
    audio, _ = librosa.load(mp3_path, sr=SR_TARGET, mono=True)
    audio_seconds = float(len(audio) / SR_TARGET) if len(audio) else 0.0

    max_time = float(model.config.audio.max_time)  # 5 ou 120
    chunk_samples = int(max_time * SR_TARGET)

    chunk = extract_middle_chunk(audio, chunk_samples)
    x = torch.from_numpy(chunk).float().to(DEVICE).unsqueeze(0)

    out = model(x)

    # logit extraction robuste
    if isinstance(out, torch.Tensor):
        logit = float(out.reshape(-1)[0].detach().cpu().item())
    else:
        logit = float(np.array(out).reshape(-1)[0])

    prob_fake = float(torch.sigmoid(torch.tensor(logit)).item())
    decision = AI_LABEL if prob_fake >= 0.5 else NONAI_LABEL
    return decision, prob_fake, logit, max_time, audio_seconds


# =========================
# PIPELINE -> LONG + AGG
# =========================

def process_clap_full(votes, long_rows):
    print("[CLAP] FULL...")
    if not os.path.isdir(CLAP_EMB_FULL):
        print(f"[CLAP][WARN] Dossier introuvable: {CLAP_EMB_FULL} (skip)")
        return

    scaler, models = load_clap_bundle()
    files = safe_list_npy(CLAP_EMB_FULL)
    print(f"[CLAP] full embeddings: {len(files)}")

    for emb in files:
        fname = os.path.basename(emb)
        stem = Path(fname).stem
        sid = extract_id_from_filename(fname)
        seg_idx = ""  # full => pas d'index segment

        for m in CLAP_MODEL_NAMES:
            parent, child = clap_predict_parent_child(models, scaler, m, emb)
            key = (sid, "full", "clap", m)
            add_vote(votes, key, parent)

            long_rows.append({
                "id": sid,
                "methode": "full",
                "detecteur": "clap",
                "modele": m,
                "file": fname,
                "segment_index": seg_idx,
                "parent": parent,
                "child": child,
                "prob_fake": "",   # CLAP: pas de score proba fiable ici
                "logit": "",
                "max_time": "",
                "audio_seconds": "",
            })

def process_clap_segments(votes, long_rows):
    scaler, models = load_clap_bundle()

    for methode, folder in CLAP_EMB_SEGMENTS.items():
        print(f"[CLAP] SEGMENTS {methode}...")
        if not os.path.isdir(folder):
            print(f"[CLAP][WARN] Dossier introuvable: {folder} (skip)")
            continue

        files = safe_list_npy(folder)
        print(f"[CLAP] {methode} embeddings: {len(files)}")

        for emb in files:
            fname = os.path.basename(emb)
            stem = Path(fname).stem
            sid = extract_id_from_filename(fname)
            seg_idx = parse_segment_index_from_stem(stem)

            for m in CLAP_MODEL_NAMES:
                parent, child = clap_predict_parent_child(models, scaler, m, emb)
                key = (sid, methode, "clap", m)
                add_vote(votes, key, parent)

                long_rows.append({
                    "id": sid,
                    "methode": methode,
                    "detecteur": "clap",
                    "modele": m,
                    "file": fname,
                    "segment_index": seg_idx,
                    "parent": parent,
                    "child": child,
                    "prob_fake": "",
                    "logit": "",
                    "max_time": "",
                    "audio_seconds": "",
                })

def process_sonics(votes, long_rows, include_full=True):
    print(f"[SONICS] Device={DEVICE}")
    print("[SONICS] Chargement modèles...")
    models = {}
    t0 = time.time()
    for mid in SONICS_MODELS:
        print("  -", mid)
        models[mid] = HFAudioClassifier.from_pretrained(mid).to(DEVICE).eval()
    print(f"[SONICS] modèles chargés en {time.time()-t0:.1f}s\n")

    for methode, folder in SONICS_AUDIO_DIRS.items():
        if methode == "full" and not include_full:
            continue

        folder = Path(folder)
        if not folder.exists():
            print(f"[SONICS][WARN] Dossier introuvable: {folder} (skip)")
            continue

        mp3s = safe_list_mp3(str(folder))
        print(f"[SONICS] {methode} mp3: {len(mp3s)} | dir={folder}")

        for mp3 in mp3s:
            sid = extract_id_from_filename(mp3.name)
            seg_idx = "" if methode == "full" else parse_segment_index_from_stem(mp3.stem)

            for model_id, model in models.items():
                try:
                    decision, prob_fake, logit, max_time, audio_seconds = sonics_predict_one(model, str(mp3))
                    key = (sid, methode, "sonics", model_id)
                    add_vote(votes, key, decision)

                    long_rows.append({
                        "id": sid,
                        "methode": methode,
                        "detecteur": "sonics",
                        "modele": model_id,
                        "file": mp3.name,
                        "segment_index": seg_idx,
                        "parent": decision,   # on met la décision dans parent pour homogénéiser
                        "child": "",          # SONICS n'a pas de "child dataset"
                        "prob_fake": prob_fake,
                        "logit": logit,
                        "max_time": max_time,
                        "audio_seconds": audio_seconds,
                    })

                except Exception as e:
                    print(f"[SONICS][ERROR] {mp3.name} | {model_id} -> {type(e).__name__}: {e}")


# =========================
# EXPORTS
# =========================

def export_unified_votes_csv(votes_dict):
    with open(OUT_AGG, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "methode", "detecteur", "modele",
            "ai_votes", "nonai_votes", "total_segments",
            "decision_majoritaire", "ai_ratio"
        ])

        order_m = {"full": 0, "5s": 1, "15s": 2, "30s": 3}
        def sort_key(k):
            sid, methode, det, model = k
            return (sid, order_m.get(methode, 99), det, model)

        for k in sorted(votes_dict.keys(), key=sort_key):
            sid, methode, det, model = k
            c = votes_dict[k]
            ai = c["AI"]
            nonai = c["nonAI"]
            total = c["total"]
            maj = decision_majority(ai, nonai)
            ratio = round(ai / total, 6) if total else 0.0
            w.writerow([sid, methode, det, model, ai, nonai, total, maj, ratio])

    print(f"[OK] CSV agrégé généré : {OUT_AGG}")


def export_unified_long_csv(long_rows):
    """
    1 ligne par segment et par modèle, avec colonnes homogènes CLAP/SONICS
    """
    cols = [
        "id",
        "methode",
        "detecteur",
        "modele",
        "file",
        "segment_index",
        "parent",
        "child",
        "prob_fake",
        "logit",
        "max_time",
        "audio_seconds",
    ]

    with open(OUT_LONG, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in long_rows:
            # sécurise l'ordre + colonnes manquantes
            w.writerow({c: r.get(c, "") for c in cols})

    print(f"[OK] CSV long généré : {OUT_LONG}")


def main():
    votes = defaultdict(lambda: {"AI": 0, "nonAI": 0, "total": 0})
    long_rows = []

    # CLAP
    process_clap_full(votes, long_rows)
    process_clap_segments(votes, long_rows)

    # SONICS
    process_sonics(votes, long_rows, include_full=True)

    # Exports
    export_unified_votes_csv(votes)
    export_unified_long_csv(long_rows)

    print("✅ Terminé.")


if __name__ == "__main__":
    main()
