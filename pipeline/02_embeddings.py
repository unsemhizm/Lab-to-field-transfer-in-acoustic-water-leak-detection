"""Step 2: frozen PANNs CNN14 (and optionally AST) embeddings of every window -> cache/panns.npz.

GPU required. PANNs: ~10 min on a laptop RTX 4050. AST (``--ast``, Appendix C only) needs the
'transformers' package and downloads MIT/ast-finetuned-audioset-10-10-0.4593.
"""
import argparse

import numpy as np
import torch

from lab2field import caches, dsp
from lab2field.features import PannsEmbedder
from lab2field.paths import cache_path
from lab2field.runtime import require_cuda, timed


def embed_ast(W, device, batch=32):
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    name = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = ASTFeatureExtractor.from_pretrained(name)
    model = ASTForAudioClassification.from_pretrained(name).to(device).eval()
    E, L = [], []
    with torch.no_grad():
        for i in range(0, len(W), batch):
            up = [dsp.resample(w.astype(np.float64), dsp.SR, 16000).astype(np.float32) for w in W[i:i + batch]]
            inp = fe(up, sampling_rate=16000, return_tensors="pt").to(device)
            pooled = model.audio_spectrogram_transformer(**inp).pooler_output
            E.append(pooled.cpu().numpy())
            L.append(torch.sigmoid(model.classifier(pooled)).cpu().numpy())
    return np.concatenate(E), np.concatenate(L)


def main(ast: bool):
    device = require_cuda()
    W = caches.load_windows().W
    with timed(f"PANNs embeddings of {len(W)} windows"):
        E, L = PannsEmbedder(device).embed(W, return_clipwise=True)
        np.savez(cache_path("panns.npz"), E=E, L=L)
    if ast:
        with timed("AST embeddings"):
            E, L = embed_ast(W, device)
            np.savez(cache_path("ast.npz"), E=E, L=L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ast", action="store_true", help="also compute AST embeddings (Appendix C)")
    main(ap.parse_args().ast)
