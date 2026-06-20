import streamlit as st
import numpy as np
import librosa
import scipy.ndimage
import pickle
import gzip
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import io
import os
import tempfile
import csv
import time

st.set_page_config(page_title="EE200: Audio Fingerprinting", page_icon="🎵", layout="wide")

WINDOW_SIZE = 2048
STEP_SIZE = WINDOW_SIZE // 2
SAMPLE_RATE = 48000
FREQUENCY_STEP = SAMPLE_RATE / WINDOW_SIZE
MAX_FREQUENCY = 5000
NUM_FREQ_BINS = int(MAX_FREQUENCY // FREQUENCY_STEP) + 1
DB_CUTOFF = -35
LOCAL_MAX_TIME = 40
LOCAL_MAX_FREQ = 4
PAIR_WINDOW = 0.5


@st.cache_resource
def load_database():
    db_path = os.path.join(os.path.dirname(__file__), "fingerprint_database.pkl.gz")
    if os.path.exists(db_path):
        with gzip.open(db_path, "rb") as f:
            return pickle.load(f)
    db_path2 = os.path.join(os.path.dirname(__file__), "fingerprint_database.pkl")
    with open(db_path2, "rb") as f:
        return pickle.load(f)


def compute_spectrogram(audio):
    n = audio.size
    num_win = (n - WINDOW_SIZE) // STEP_SIZE + 1
    spec = np.zeros((num_win, NUM_FREQ_BINS))
    for i in range(num_win):
        spec[i] = np.abs(np.fft.fft(audio[STEP_SIZE * i : STEP_SIZE * i + WINDOW_SIZE])[:NUM_FREQ_BINS])
    eps = 1e-10
    db = 20 * np.log10(spec + eps)
    db = db - np.max(db)
    return db


def find_peaks(db_spec):
    tr = db_spec.T
    local_max = scipy.ndimage.maximum_filter(tr, footprint=np.ones((LOCAL_MAX_FREQ, LOCAL_MAX_TIME)))
    mask = (tr == local_max)
    mask[local_max < DB_CUTOFF] = False
    fb, ts = np.where(mask)
    freqs = fb * SAMPLE_RATE / WINDOW_SIZE
    times = ts * STEP_SIZE / SAMPLE_RATE
    order = np.argsort(times)
    return fb[order], ts[order], freqs[order], times[order]


def generate_hashes(freq_bins, time_steps, times):
    n = freq_bins.size
    hashes = {}
    for i in range(n - 1):
        j = i + 1
        while j < n and times[j] < times[i] + PAIR_WINDOW:
            key = (int(freq_bins[i]), int(freq_bins[j]), int(time_steps[j] - time_steps[i]))
            if key not in hashes:
                hashes[key] = []
            hashes[key].append(int(time_steps[i]))
            j += 1
    return hashes


def match_song(query_hashes, database):
    total = sum(len(v) for v in query_hashes.values())
    histogram = {}
    matched_songs = set()
    for hk, qtimes in query_hashes.items():
        if hk in database:
            for qt in qtimes:
                for sname, dbt in database[hk]:
                    offset = int(dbt) - qt
                    bk = (sname, offset)
                    histogram[bk] = histogram.get(bk, 0) + 1
                    matched_songs.add(sname)
    if not histogram:
        return None, 0, None, 0, histogram, 0
    winner = max(histogram, key=histogram.get)
    best = winner[0]
    best_count = histogram[winner]
    conf = (best_count / total) * 100 if total > 0 else 0
    rest = {k: v for k, v in histogram.items() if k[0] != best}
    if rest:
        ru = max(rest, key=rest.get)
        return best, conf, ru[0], (rest[ru] / total) * 100, histogram, len(matched_songs)
    return best, conf, None, 0, histogram, len(matched_songs)


def identify_clip(audio, database):
    timings = {}

    t0 = time.time()
    spec = compute_spectrogram(audio)
    timings["spectrogram"] = (time.time() - t0) * 1000

    t0 = time.time()
    fb, ts, freqs, times = find_peaks(spec)
    timings["constellation"] = (time.time() - t0) * 1000

    t0 = time.time()
    hashes = generate_hashes(fb, ts, times)
    timings["hashing"] = (time.time() - t0) * 1000
    total_hashes = sum(len(v) for v in hashes.values())

    t0 = time.time()
    best, conf, runner, rconf, hist, n_tracks = match_song(hashes, database)
    timings["lookup"] = (time.time() - t0) * 1000

    peak_offset = 0
    peak_count = 0
    if hist and best:
        best_bins = {k: v for k, v in hist.items() if k[0] == best}
        if best_bins:
            wb = max(best_bins, key=best_bins.get)
            peak_offset = wb[1]
            peak_count = best_bins[wb]

    return {
        "spec": spec, "fb": fb, "ts": ts, "freqs": freqs, "times": times,
        "best": best, "conf": conf, "runner": runner, "rconf": rconf,
        "hist": hist, "timings": timings, "n_peaks": len(freqs),
        "n_hashes": total_hashes, "n_tracks": n_tracks,
        "peak_offset": peak_offset, "peak_count": peak_count,
    }


def plot_spectrogram_fig(spec):
    fig, ax = plt.subplots(figsize=(10, 3.5), facecolor="#0E1117")
    ax.set_facecolor("#0E1117")
    extent = [0, spec.shape[0], 0, NUM_FREQ_BINS]
    ax.imshow(spec.T, aspect="auto", origin="lower", extent=extent, cmap="magma")
    ax.set_xlabel("time (frames)", color="#aaa", fontsize=10)
    ax.set_ylabel("freq bin", color="#aaa", fontsize=10)
    ax.tick_params(colors="#888", labelsize=8)
    plt.tight_layout()
    return fig


def plot_constellation_fig(fb, ts):
    fig, ax = plt.subplots(figsize=(10, 3.5), facecolor="#0E1117")
    ax.set_facecolor("#0E1117")
    ax.scatter(ts, fb, s=3, c="#EF9F27", alpha=0.7, edgecolors="none")
    ax.set_xlabel("time (frames)", color="#aaa", fontsize=10)
    ax.set_ylabel("freq bin", color="#aaa", fontsize=10)
    ax.tick_params(colors="#888", labelsize=8)
    plt.tight_layout()
    return fig


def plot_histogram_fig(hist, matched_song, peak_count):
    fig, ax = plt.subplots(figsize=(10, 3.5), facecolor="#0E1117")
    ax.set_facecolor("#0E1117")
    if matched_song and hist:
        data = {}
        for (song, off), cnt in hist.items():
            if song == matched_song:
                data[off] = data.get(off, 0) + cnt
        if data:
            offsets = sorted(data.keys())
            counts = [data[o] for o in offsets]
            ax.fill_between(offsets, counts, color="#EF9F27", alpha=0.8, step="mid")
            ax.plot(offsets, counts, color="#EF9F27", linewidth=0.8)
            peak_off = max(data, key=data.get)
            ax.annotate(f"{peak_count:,} hashes\nalign here", xy=(peak_off, data[peak_off]),
                        xytext=(peak_off + len(offsets)*0.1, data[peak_off]*0.8),
                        color="#1DB954", fontsize=9,
                        arrowprops=dict(arrowstyle="->", color="#1DB954", lw=1))
            ax.text(max(offsets)*0.8, max(counts)*0.3, "chance\nmatches\n(noise floor)",
                    color="#666", fontsize=8, ha="center")
    ax.set_xlabel("time offset (database frame − query frame)", color="#aaa", fontsize=10)
    ax.set_ylabel("# hashes", color="#aaa", fontsize=10)
    ax.tick_params(colors="#888", labelsize=8)
    plt.tight_layout()
    return fig


database = load_database()

all_songs = set()
song_hash_counts = {}
for val_list in database.values():
    for sname, _ in val_list:
        all_songs.add(sname)
        song_hash_counts[sname] = song_hash_counts.get(sname, 0) + 1

st.markdown("""
# 🎵 EE200: Audio Fingerprinting
<span style='color:#1DB954; font-size:13px; letter-spacing:2px;'>SIGNALS, SYSTEMS & NETWORKS</span>

Index a library of songs as spectrogram fingerprints, then identify any short clip against it.
""", unsafe_allow_html=True)

tab_lib, tab_id, tab_batch = st.tabs(["◆ LIBRARY", "◎ IDENTIFY", "▣ BATCH"])

with tab_lib:
    st.markdown("#### Library")
    st.info("Song indexing is managed by the admin. Drop a clip in the Identify tab to test the library.")
    st.markdown(f"**In the database** — {len(all_songs)} songs")
    cols = st.columns(4)
    for idx, song in enumerate(sorted(all_songs)):
        with cols[idx % 4]:
            st.markdown(f"""
<div style='background:#1a1a2e; border-radius:8px; padding:12px; margin-bottom:8px;'>
<p style='color:#fafafa; font-size:13px; margin:0 0 2px;'>{song}</p>
<p style='color:#1DB954; font-size:11px; margin:0;'>{song_hash_counts.get(song, 0):,} hashes</p>
</div>""", unsafe_allow_html=True)

with tab_id:
    st.markdown("#### Identify a clip")
    uploaded = st.file_uploader("Upload", type=["mp3", "wav", "ogg", "flac", "m4a"], key="single")

    if uploaded:
        with tempfile.NamedTemporaryFile(suffix=os.path.splitext(uploaded.name)[1], delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        with st.spinner("Fingerprinting..."):
            audio, _ = librosa.load(tmp_path, sr=SAMPLE_RATE)
            r = identify_clip(audio, database)
        os.unlink(tmp_path)

        total_ms = sum(r["timings"].values())
        cols = st.columns(5)
        steps = [
            ("SPECTROGRAM", r["timings"]["spectrogram"], f"{r['spec'].shape[0]}×{r['spec'].shape[1]}"),
            ("CONSTELLATION", r["timings"]["constellation"], f"{r['n_peaks']} peaks"),
            ("HASHING", r["timings"]["hashing"], f"{r['n_hashes']:,} hashes"),
            ("DB LOOKUP", r["timings"]["lookup"], f"{r['n_tracks']} tracks"),
            ("SCORING", 0, f"offset {r['peak_offset']}"),
        ]
        for col, (label, ms, detail) in zip(cols, steps):
            col.markdown(f"""
<div style='background:#1a1a2e; border-radius:8px; padding:10px; text-align:center;'>
<p style='color:#1DB954; font-size:10px; letter-spacing:1px; margin:0;'>①</p>
<p style='color:#aaa; font-size:10px; letter-spacing:1px; margin:2px 0;'>{label}</p>
<p style='color:#fafafa; font-size:18px; font-weight:500; margin:2px 0;'>{ms:.0f} ms</p>
<p style='color:#888; font-size:10px; margin:0;'>{detail}</p>
</div>""", unsafe_allow_html=True)
        st.markdown(f"<p style='text-align:right; color:#1DB954; font-size:13px;'>total {total_ms:.0f} ms</p>", unsafe_allow_html=True)

        if r["best"]:
            st.markdown(f"""
<div style='background:#0d2818; border-left:4px solid #1DB954; border-radius:8px; padding:20px; margin:16px 0;'>
<p style='color:#1DB954; font-size:11px; letter-spacing:2px; margin:0 0 8px;'>MATCH FOUND</p>
<p style='color:#fafafa; font-size:28px; font-weight:600; margin:0;'>{r["best"]}</p>
<p style='color:#aaa; font-size:13px; margin:4px 0 0;'>Confidence: {r["conf"]:.2f}%{f" &nbsp;|&nbsp; Runner-up: {r['runner']} ({r['rconf']:.2f}%)" if r["runner"] else ""}</p>
</div>""", unsafe_allow_html=True)
        else:
            st.error("No match found.")

        st.markdown("##### Step 1 · Spectrogram")
        st.pyplot(plot_spectrogram_fig(r["spec"]))

        st.markdown("##### Step 2 · Constellation map")
        st.pyplot(plot_constellation_fig(r["fb"], r["ts"]))

        if r["hist"] and r["best"]:
            st.markdown("##### Step 3 · The alignment spike")
            st.markdown(f"Every matched hash votes for a time offset. A genuine match makes them converge: **<span style='color:#1DB954;'>{r['peak_count']:,} hashes agreed on a single offset</span>**. That spike cannot be a coincidence.", unsafe_allow_html=True)
            st.pyplot(plot_histogram_fig(r["hist"], r["best"], r["peak_count"]))

with tab_batch:
    st.markdown("#### Identify many clips at once")
    st.markdown("Upload a set of query clips. Each is identified against the **currently indexed library**, and the results are written to a standardised `results.csv` with columns `filename, prediction`. The `prediction` is the matched track's filename without extension, or `none` when no candidate clears the confidence threshold.")

    batch_files = st.file_uploader("Upload", type=["mp3", "wav", "ogg", "flac", "m4a"], accept_multiple_files=True, key="batch")

    if batch_files and st.button("Run batch", type="primary"):
        results = []
        bar = st.progress(0)

        for idx, f in enumerate(batch_files):
            with tempfile.NamedTemporaryFile(suffix=os.path.splitext(f.name)[1], delete=False) as tmp:
                tmp.write(f.read())
                tmp_path = tmp.name
            audio, _ = librosa.load(tmp_path, sr=SAMPLE_RATE)
            r = identify_clip(audio, database)
            os.unlink(tmp_path)

            prediction = r["best"] if r["best"] and r["conf"] > 1.0 else "none"
            results.append({"filename": f.name, "prediction": prediction})
            bar.progress((idx + 1) / len(batch_files))

        st.table(results)

        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=["filename", "prediction"])
        w.writeheader()
        w.writerows(results)
        st.download_button("Download results.csv", buf.getvalue(), file_name="results.csv", mime="text/csv")
