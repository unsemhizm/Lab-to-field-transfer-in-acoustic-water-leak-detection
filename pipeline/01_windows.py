"""Step 1: common-band windows of every recording -> cache/windows.npz.

For each lab hydrophone, field hydrophone and 4096 Hz noise-logger recording:
signal at 4096 Hz -> band-pass 50-1946 Hz -> 2 s windows with 1 s hop -> RMS 0.05 per window.
Lab training recordings also get one background-augmented copy of every window ('aug' kind;
used only by the zero-shot table of Appendix C).

Runtime: a few minutes on the CPU (signal processing only). No GPU needed.
"""
import numpy as np
import pandas as pd

from lab2field import data, dsp
from lab2field.paths import cache_path
from lab2field.runtime import SEED, timed

WIN, HOP = 2 * dsp.SR, dsp.SR


def main():
    recs = data.list_recordings()
    rng = np.random.default_rng(SEED)
    lab_train = [r for r in recs if r.domain == "lab" and r.split == "train"]
    sig = {}
    for r in recs:
        x, sr = data.load_signal(r)
        sig[str(r.path)] = (dsp.bandpass(x), sr)

    noise_pool = [sig[str(r.path)][0] for r in lab_train if r.exp == "Background Noise"]
    allw = np.concatenate([np.array(dsp.sliding_windows(sig[str(r.path)][0], WIN, HOP)) for r in lab_train])
    p_ref = float(np.median(np.mean(allw ** 2, axis=1)))   # reference power for the background level

    W, meta = [], []
    for ri, r in enumerate(recs):
        x, sr = sig[str(r.path)]
        ws = dsp.sliding_windows(x, WIN, HOP)
        variants = [("clean", ws)]
        if r.domain == "lab" and r.split == "train":
            variants.append(("aug", [dsp.bandpass(a) for a in dsp.add_background(ws, noise_pool, p_ref, rng)]))
        for kind, wl in variants:
            for w in wl:
                W.append(dsp.rms_normalize(w).astype(np.float32))
                meta.append(dict(domain=r.domain, kind=kind, y=r.label, group=r.group, split=r.split, rec=ri, sr=sr))
    meta = pd.DataFrame(meta)
    np.savez(cache_path("windows.npz"), W=np.stack(W), meta=np.array(meta.to_dict("records"), dtype=object))
    print(meta.groupby(["domain", "kind", "y"]).size().to_string())


if __name__ == "__main__":
    with timed("windows"):
        main()
