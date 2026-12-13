#!/usr/bin/env python3
"""
Accuracy evaluation for the Sonic Signatures music identifier.

For every (or a random subset of) song(s) in songs/, cut random clips, add
Gaussian noise at several SNR levels, identify them against the shipped
song_database.pkl and report top-1 accuracy, offset error and query time.

Usage:
    python evaluate.py                       # 20 songs, 10 s clips
    python evaluate.py --songs 50 --clip 5   # all songs, 5 s clips
    python evaluate.py --snr 20 10 5 0 -5    # custom SNR list (dB)

Outputs: eval_results.csv, eval_summary.md, accuracy_vs_snr.png
"""
import argparse
import os
import pickle
import random
import time

import numpy as np

from project import MusicFingerprinter

SONG_EXT = (".mp3", ".wav")


def add_noise(clip: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise so that the clip has the requested SNR (dB)."""
    if snr_db is None:
        return clip
    p_signal = np.mean(clip ** 2) + 1e-12
    p_noise = p_signal / (10 ** (snr_db / 10))
    return (clip + rng.normal(0, np.sqrt(p_noise), clip.shape)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs-dir", default="songs")
    ap.add_argument("--db", default="song_database.pkl")
    ap.add_argument("--songs", type=int, default=20, help="number of songs to test")
    ap.add_argument("--clip", type=float, default=10.0, help="clip length in seconds")
    ap.add_argument("--clips-per-song", type=int, default=1)
    ap.add_argument("--snr", type=float, nargs="*", default=[20, 10, 0],
                    help="SNR levels in dB (clean is always included)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    with open(args.db, "rb") as f:
        database = pickle.load(f)
    fp = MusicFingerprinter()

    files = sorted(f for f in os.listdir(args.songs_dir) if f.lower().endswith(SONG_EXT))
    files = [f for f in files if os.path.splitext(f)[0] in database]
    random.shuffle(files)
    files = files[: args.songs]

    conditions = [None] + list(args.snr)  # None = clean
    rows = []
    t_start = time.time()

    for i, fname in enumerate(files, 1):
        truth = os.path.splitext(fname)[0]
        audio, sr = fp.load_audio(os.path.join(args.songs_dir, fname))
        n = int(args.clip * sr)
        if len(audio) <= n:
            continue
        for _ in range(args.clips_per_song):
            start = random.randint(0, len(audio) - n)
            clip = audio[start:start + n]
            for snr in conditions:
                noisy = add_noise(clip, snr, rng)
                t0 = time.time()
                res = fp.match_query(noisy, sr, database, use_pairs=True)
                dt = time.time() - t0
                ranked = sorted(res.items(), key=lambda kv: kv[1]["score"], reverse=True)
                pred, best = ranked[0]
                runner_up = ranked[1][1]["score"] if len(ranked) > 1 else 0
                off_err = (abs(best["best_offset"] - start / sr)
                           if best["best_offset"] is not None else float("nan"))
                rows.append(dict(
                    song=truth, snr_db="clean" if snr is None else snr,
                    clip_s=args.clip, start_s=round(start / sr, 1),
                    prediction=pred, correct=int(pred == truth),
                    score=best["score"], runner_up=runner_up,
                    offset_err_s=round(off_err, 2), query_time_s=round(dt, 2)))
        print(f"[{i}/{len(files)}] {truth}  ({time.time() - t_start:.0f}s elapsed)", flush=True)

    # ---- summary ---------------------------------------------------------
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv("eval_results.csv", index=False)
    df["snr_db"] = df["snr_db"].astype(str)
    order = ["clean"] + [str(float(s)) for s in args.snr]
    df["snr_db"] = df["snr_db"].replace({str(s): str(float(s)) for s in args.snr})
    g = df.groupby("snr_db").agg(
        clips=("correct", "size"), correct=("correct", "sum"),
        accuracy=("correct", "mean"),
        median_score=("score", "median"), median_runner_up=("runner_up", "median"),
        median_query_s=("query_time_s", "median")).reindex(order)

    lines = ["| Condition | Clips | Correct | Accuracy | Median query time (s) |",
             "|---|---|---|---|---|"]
    for cond, r in g.iterrows():
        label = "Clean" if cond == "clean" else f"SNR {float(cond):g} dB"
        lines.append(f"| {label} | {int(r.clips)} | {int(r.correct)} | "
                     f"{r.accuracy * 100:.0f}% | {r.median_query_s:.2f} |")
    summary = (f"Evaluated {df['song'].nunique()} songs, {args.clip:g}-second random clips "
               f"against a {len(database)}-song database.\n\n" + "\n".join(lines))
    open("eval_summary.md", "w").write(summary + "\n")
    print("\n" + summary)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = list(range(len(g)))
        plt.figure(figsize=(6, 3.8))
        plt.plot(xs, g["accuracy"] * 100, "o-")
        plt.xticks(xs, ["Clean" if c == "clean" else f"{float(c):g} dB" for c in g.index])
        plt.ylim(0, 105)
        plt.ylabel("Top-1 accuracy (%)")
        plt.xlabel("Noise level (SNR)")
        plt.title(f"Identification accuracy vs noise ({args.clip:g} s clips)")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("accuracy_vs_snr.png", dpi=150)
    except Exception as e:  # plotting is optional
        print("Plot skipped:", e)


if __name__ == "__main__":
    main()
