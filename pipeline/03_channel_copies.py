"""Step 3: simulated recording channels on clean lab windows, embedded with PANNs (GPU).

Outputs
  cache/panns_channel_aug.npz        random channel augmentation: 2 copies per window, each passed through a
                                     random 4th-order low-pass (600-1800 Hz) and/or high-pass (60-250 Hz)
                                     with probability 0.5 each (seed 123). Used by Table 7, Appendix B and Appendix D.4.
  cache/filter_pair_<name>.npz       the two "devices" A and B of the controlled channel experiment (Appendix B):
      AB                in-family pair: 900 Hz low-pass / 120 Hz high-pass (4th order)
      P2_lp400_bandstop out-of-family: 400 Hz low-pass / 500-900 Hz band-stop
      P3_tilt           out-of-family: 1st-order 500 Hz low-pass / high-pass
      tilt_<k>db        opposing linear spectral tilts with k dB contrast between 50 and 1946 Hz

Every filtered window is RMS-normalised again before embedding. Runtime ~1 h on an RTX 4050 (13 pairs).
"""
import numpy as np
from scipy.signal import sosfilt

from lab2field import caches, dsp
from lab2field.channels import PAIRS, random_channel, tilt
from lab2field.features import PannsEmbedder
from lab2field.paths import cache_path
from lab2field.runtime import require_cuda, timed

N_COPIES = 2
TILTS_DB = (1, 3, 6, 9, 12, 18, 24)


def main():
    require_cuda()
    win = caches.load_windows()
    W = win.W[win.mask(domain="lab", kind="clean")]
    emb = PannsEmbedder()

    with timed("random channel copies"):
        rng = np.random.default_rng(123)
        E = np.stack([emb.embed(np.stack([random_channel(w, rng) for w in W]).astype(np.float32)) for _ in range(N_COPIES)])
        np.savez(cache_path("panns_channel_aug.npz"), E=E)

    for name, (sa, sb) in PAIRS.items():
        with timed(f"filter pair {name}"):
            EA, EB = [emb.embed(np.stack([dsp.rms_normalize(sosfilt(s, w)) for w in W]).astype(np.float32)) for s in (sa, sb)]
            np.savez(cache_path(f"filter_pair_{name}.npz"), EA=EA, EB=EB)

    Wf = W.astype(np.float32)
    for k in TILTS_DB:
        with timed(f"tilt pair {k} dB"):
            np.savez_compressed(cache_path(f"filter_pair_tilt_{k}db.npz"),
                                EA=emb.embed(tilt(Wf, float(k), +1.0)), EB=emb.embed(tilt(Wf, float(k), -1.0)))


if __name__ == "__main__":
    main()
