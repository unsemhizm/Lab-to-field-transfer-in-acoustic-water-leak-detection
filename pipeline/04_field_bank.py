"""Step 4: hydrophone feature bank -> cache/field_bank.npz.

For each of the 80 field hydrophone recordings: the original signal plus 5 augmentation types x 5
seeds (time shift, gain, pitch, synthetic noise, lab background noise), each represented two ways:
78 hand-crafted features on 1 s windows (CPU, parallel) and PANNs embeddings on 2 s windows (GPU).

Runtime: ~15 min (hand-crafted features on all CPU cores) + ~10 min PANNs on the GPU.
"""
import numpy as np
from joblib import Parallel, delayed

from lab2field import data, dsp, features, field_loso
from lab2field.paths import cache_path
from lab2field.runtime import require_cuda, timed


def hand_job(ri, x, kind, seed, noise_pool):
    return features.hand_feature_windows(field_loso.augment(x, kind, field_loso.job_rng(ri, kind, seed), noise_pool))


def main():
    require_cuda()
    recs = data.hydrophone_recordings()
    sigs = [data.load_signal(r) for r in recs]
    lab_bg = [dsp.read_lab_raw(r.path) for r in data.lab_recordings() if r.exp == "Background Noise"]
    jobs = field_loso.bank_jobs(len(recs))
    print(f"{len(recs)} recordings x {len(jobs) // len(recs)} variants")

    with timed("hand-crafted features (CPU)"):
        hand = Parallel(n_jobs=-1)(delayed(hand_job)(ri, sigs[ri][0], k, s, lab_bg) for ri, k, s in jobs)

    with timed("PANNs embeddings (GPU)"):
        windows, owner = [], []
        for ji, (ri, k, s) in enumerate(jobs):
            ws = features.panns_windows(field_loso.augment(sigs[ri][0], k, field_loso.job_rng(ri, k, s), lab_bg))
            windows.extend(ws)
            owner.extend([ji] * len(ws))
        E = features.PannsEmbedder().embed(windows)

    job_arr = np.array([(ri, field_loso.AUG_TYPES.index(k) if k != "orig" else -1, s) for ri, k, s in jobs])
    np.savez(cache_path("field_bank.npz"),
             hX=np.concatenate(hand), hjob=np.concatenate([[ji] * len(h) for ji, h in enumerate(hand)]),
             pE=E, pjob=np.array(owner), jobs=job_arr,
             rec_y=np.array([r.label for r in recs]), rec_site=np.array([r.group for r in recs]),
             rec_sr=np.array([s[1] for s in sigs]))


if __name__ == "__main__":
    main()
