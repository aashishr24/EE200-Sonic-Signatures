"""
Q3B: Signals to Software - Interactive Music Identifier App
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from project import MusicFingerprinter
from db_loader import load_or_build_database
import tempfile
import os
from collections import defaultdict
import json

st.set_page_config(page_title="Sonic Signatures | Music Identifier", page_icon="🎵", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap');
:root{--bg:#0B0F1A;--panel:#131A2B;--panel2:#18213A;--line:#243049;--text:#E8ECF6;--muted:#8A94AD;--violet:#8B7CFF;--cyan:#22D3EE;}
html, body, [class*="css"], .stApp {font-family:'Inter',sans-serif;}
.stApp{background:radial-gradient(1100px 500px at 85% -10%, rgba(139,124,255,.16), transparent 60%),
                radial-gradient(900px 480px at -5% 0%, rgba(34,211,238,.10), transparent 55%), var(--bg);}
.block-container{padding-top:2.2rem; max-width:1180px;}
h1,h2,h3{font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.01em;}
h2{font-size:1.7rem !important;} h3{font-size:1.2rem !important; color:var(--text);}
header[data-testid="stHeader"]{background:transparent;}

/* hero */
.hero{padding:6px 0 18px 0;}
.hero-title{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:clamp(2.1rem,5vw,3.4rem);line-height:1.05;margin:0;
  background:linear-gradient(90deg,#fff 0%,#C9C2FF 45%,#22D3EE 100%);-webkit-background-clip:text;background-clip:text;color:transparent;}
.hero-sub{color:var(--muted);font-size:1.05rem;margin:.7rem 0 1.1rem 0;max-width:62ch;}
.chips{display:flex;flex-wrap:wrap;gap:10px;}
.chip{background:rgba(255,255,255,.04);border:1px solid var(--line);border-radius:999px;padding:7px 14px;font-size:.88rem;color:var(--text);}
.chip b{color:var(--cyan);font-weight:600;}

/* tabs as pills */
.stTabs [data-baseweb="tab-list"]{gap:8px;border-bottom:1px solid var(--line);padding-bottom:10px;}
.stTabs [data-baseweb="tab"]{height:42px;padding:0 18px;border-radius:999px;background:transparent;color:var(--muted);font-weight:500;}
.stTabs [aria-selected="true"]{background:linear-gradient(90deg,rgba(139,124,255,.25),rgba(34,211,238,.18));color:#fff;border:1px solid rgba(139,124,255,.5);}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{display:none;}

/* metric cards */
[data-testid="stMetric"]{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:14px;padding:16px 18px;}
[data-testid="stMetricLabel"] p{color:var(--muted);font-size:.85rem;}
[data-testid="stMetricValue"]{font-family:'Space Grotesk',sans-serif;font-weight:700;}

/* alerts become soft cards */
[data-testid="stAlert"]{border-radius:12px;border:1px solid var(--line);background:var(--panel);}

/* uploader */
[data-testid="stFileUploaderDropzone"]{background:var(--panel);border:1.5px dashed rgba(139,124,255,.55);border-radius:14px;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--cyan);}

/* buttons */
.stButton>button{border-radius:10px;border:1px solid rgba(139,124,255,.6);background:linear-gradient(90deg,#6D5BFF,#22A5E8);color:#fff;font-weight:600;padding:.55rem 1.2rem;}
.stButton>button:hover{filter:brightness(1.12);border-color:var(--cyan);color:#fff;}

/* sidebar */
[data-testid="stSidebar"]{background:var(--panel);border-right:1px solid var(--line);}

/* best-match card */
.match{background:linear-gradient(135deg,rgba(139,124,255,.22),rgba(34,211,238,.12));border:1px solid rgba(139,124,255,.55);
  border-radius:18px;padding:22px 26px;margin:6px 0 18px 0;}
.match small{color:var(--muted);letter-spacing:.04em;}
.match .song{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:clamp(1.5rem,3.4vw,2.3rem);margin:2px 0 10px 0;}
.match .stats{display:flex;flex-wrap:wrap;gap:22px;color:var(--text);}
.match .stats b{color:var(--cyan);font-size:1.15rem;}
hr{border-color:var(--line) !important;}
.tips{display:flex;flex-direction:column;gap:10px;}
.tips div{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 14px;color:var(--text);font-size:.93rem;}
.card{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:14px;padding:18px 20px;height:100%;}
.card h4{font-family:'Space Grotesk',sans-serif;margin:0 0 8px 0;font-size:1.05rem;}
.card p,.card li{color:#C5CCDF;font-size:.93rem;line-height:1.55;}
.card ul{margin:6px 0 0 0;padding-left:18px;}
.good h4{color:#34D399;} .bad h4{color:#FB7185;}
.step{display:flex;gap:12px;align-items:flex-start;margin-bottom:10px;}
.step .n{flex:0 0 28px;height:28px;border-radius:50%;background:linear-gradient(135deg,#6D5BFF,#22A5E8);color:#fff;font-weight:700;font-size:.85rem;display:flex;align-items:center;justify-content:center;}
.step div:last-child{color:#C5CCDF;font-size:.95rem;line-height:1.5;}
.step b{color:var(--text);}
</style>
""", unsafe_allow_html=True)

# Initialize fingerprinter
@st.cache_resource
def get_fingerprinter():
    return MusicFingerprinter()

fingerprinter = get_fingerprinter()

# --- Auto-load the pre-indexed database that ships with this app ---
# This runs once per deployment (cached) so the app works immediately for
# graders/users without anyone having to manually re-upload the 50 songs.
if 'database' not in st.session_state:
    st.session_state.database = load_or_build_database()


_db = st.session_state.get('database') or {}
_n_songs = len(_db)
_n_fps = sum(len(v) for v in _db.values()) if _db else 0
st.markdown(f"""
<div class="hero">
  <p class="hero-title">Sonic Signatures</p>
  <p class="hero-sub">A Shazam-style music identifier. It turns audio into spectrogram peaks, hashes pairs of
  peaks into fingerprints, and finds the song whose fingerprints line up in time.</p>
  <div class="chips">
    <span class="chip"><b>{_n_songs}</b> songs indexed</span>
    <span class="chip"><b>{_n_fps:,}</b> fingerprints</span>
    <span class="chip"><b>92%</b> accuracy at 0 dB noise (10 s clips, 50 tested)</span>
    <span class="chip">Answers in <b>under 1 s</b></span>
  </div>
</div>
""", unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.markdown("### ⚙️ Tuning")
st.sidebar.caption("Change how peaks are found. Defaults work well for most songs.")
freq_min = st.sidebar.slider("Min Frequency (Hz)", 20, 200, 40)
freq_max = st.sidebar.slider("Max Frequency (Hz)", 2000, 10000, 8000)
threshold_db = st.sidebar.slider("Peak Detection Threshold (dB)", 5, 20, 10)
use_pairs = st.sidebar.checkbox("Use Peak Pairs (vs Single Peaks)", value=True)

# Update fingerprinter if needed
if freq_min != fingerprinter.freq_min or freq_max != fingerprinter.freq_max:
    fingerprinter.freq_min = freq_min
    fingerprinter.freq_max = freq_max
    fingerprinter.min_freq_bin = int(freq_min * fingerprinter.n_fft / fingerprinter.target_sr)
    fingerprinter.max_freq_bin = int(freq_max * fingerprinter.n_fft / fingerprinter.target_sr)

# Main app tabs
tab1, tab2, tab2b, tab3 = st.tabs(["📚 Library", "🔍 Identify", "🎵 Batch", "📊 How it works"])

# ==================== TAB 1: BUILD DATABASE ====================
with tab1:
    st.header("Song library")

    if st.session_state.get('database'):
        st.success(
            f"Ready to go: the pre-indexed library of **{len(st.session_state.database)} songs** "
            f"is loaded. Head to **Identify** or **Batch** and try a clip."
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Songs in DB", len(st.session_state.database))
        with col2:
            total_fps = sum(len(fps) for fps in st.session_state.database.values())
            st.metric("Total Fingerprints", total_fps)
        with col3:
            avg_fps = total_fps / len(st.session_state.database) if st.session_state.database else 0
            st.metric("Avg FPs per Song", int(avg_fps))
        st.divider()

    st.subheader("➕ Add your own songs (optional)")
    st.info(
        "The 50-song library is already loaded, so you don't need to upload it again. "
        "Add just a few extra songs here (.wav or .mp3). Large batches can exceed the "
        "free-tier memory limit; if the app ever crashes, reboot it and the library reloads automatically."
    )

    # File upload
    uploaded_files = st.file_uploader(
        "Upload audio files",
        type=['wav', 'mp3'],
        accept_multiple_files=True,
        help="Select one or more .wav/.mp3 files to add to the database"
    )

    # Guard against accidentally re-processing a large batch (e.g. the full
    # song library) in one go, which is what actually crashes the free tier.
    LARGE_UPLOAD_THRESHOLD = 8
    proceed = True
    if uploaded_files and len(uploaded_files) > LARGE_UPLOAD_THRESHOLD:
        st.error(
            f"⚠️ You've selected {len(uploaded_files)} files. Processing that "
            f"many at once is what's most likely to crash the app on "
            f"Streamlit Community Cloud's free tier. Confirm below only if "
            f"you're sure you want to proceed anyway."
        )
        proceed = st.checkbox(
            f"Yes, process all {len(uploaded_files)} files anyway (may be slow or crash)"
        )

    # Create database
    if uploaded_files and proceed:
        if st.button("🔨 Build Database From Uploads", key="build_db"):
            st.info("Building database from uploaded files...")

            # Create temporary directory for uploaded files
            temp_dir = tempfile.mkdtemp()

            # Save uploaded files
            for uploaded_file in uploaded_files:
                file_path = os.path.join(temp_dir, uploaded_file.name)
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())

            # Build fingerprints for the uploaded files
            audio_ext = ('.wav', '.mp3')
            valid_files = [f for f in os.listdir(temp_dir) if f.lower().endswith(audio_ext)]
            progress_bar = st.progress(0)
            new_entries = {}

            for idx, filename in enumerate(valid_files):
                filepath = os.path.join(temp_dir, filename)
                song_name = os.path.splitext(filename)[0]

                try:
                    audio, sr = fingerprinter.load_audio(filepath)
                    frequencies, times, magnitude = fingerprinter.compute_spectrogram(audio, sr)
                    peaks = fingerprinter.find_peaks(magnitude, frequencies, threshold_db)

                    if use_pairs:
                        fingerprints = fingerprinter.create_fingerprint_pairs(peaks, frequencies, times)
                    else:
                        fingerprints = fingerprinter.create_single_peak_fingerprints(peaks, frequencies, times)

                    # Build hash map, storing the REAL anchor time of each
                    # fingerprint occurrence (not a hardcoded placeholder) so
                    # matching can vote on a consistent time offset.
                    new_entries[song_name] = defaultdict(list)
                    for fp, anchor_time_sec in fingerprints:
                        fp_hash = hash(fp) % (10 ** 9)
                        new_entries[song_name][fp_hash].append(anchor_time_sec)

                    new_entries[song_name] = dict(new_entries[song_name])

                    progress_bar.progress((idx + 1) / len(valid_files))

                except Exception as e:
                    st.error(f"Error processing {song_name}: {e}")

            # ADD to the existing (pre-loaded) database rather than replacing
            # it outright, matching what this section actually says it does.
            database = dict(st.session_state.get('database') or {})
            database.update(new_entries)

            st.session_state.database = database
            st.session_state.temp_dir = temp_dir
            st.success(f"✅ Added {len(new_entries)} song(s). Database now has {len(database)} songs total.")

            # Display database statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Songs in DB", len(database))
            with col2:
                total_fps = sum(len(fps) for fps in database.values())
                st.metric("Total Fingerprints", total_fps)
            with col3:
                avg_fps = total_fps / len(database) if database else 0
                st.metric("Avg FPs per Song", int(avg_fps))

# ==================== TAB 2: QUERY & IDENTIFY ====================
with tab2:
    st.header("Identify a song")
    
    if 'database' not in st.session_state or not st.session_state.database:
        st.warning("No database loaded yet. Add songs in the **Library** tab first.")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Upload Query Clip")
            query_file = st.file_uploader(
                "Upload a WAV or MP3 file to identify",
                type=['wav', 'mp3'],
                key='query_upload'
            )
        
        with col2:
            st.subheader("Tips for a good match")
            st.markdown(
                """
<div class="tips">
  <div>🎧 <b>5 to 10 seconds</b> of audio is plenty. Shorter clips match less reliably in noise.</div>
  <div>🔊 Clips can start <b>anywhere</b> in the song, since matching aligns by time offset.</div>
  <div>🎚️ Songs must be in the <b>library</b>. Pitch-shifted or sped-up audio will not match.</div>
</div>""",
                unsafe_allow_html=True,
            )
        
        if query_file:
            if st.button("Identify song", key="identify", type="primary"):
                # Save and process query (suffix must match the real file type
                # so load_audio picks the right decoder for .wav vs .mp3)
                query_suffix = os.path.splitext(query_file.name)[1] or '.wav'
                with tempfile.NamedTemporaryFile(delete=False, suffix=query_suffix) as tmp:
                    tmp.write(query_file.getbuffer())
                    query_path = tmp.name
                
                try:
                    query_audio, query_sr = fingerprinter.load_audio(query_path)
                    
                    # Show query info
                    st.subheader("Query Audio Analysis")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Duration", f"{len(query_audio) / query_sr:.2f}s")
                    with col2:
                        st.metric("Sample Rate", f"{query_sr} Hz")
                    with col3:
                        st.metric("Length", f"{len(query_audio)} samples")
                    
                    # Extract fingerprints
                    with st.spinner("Extracting fingerprints..."):
                        frequencies, times, magnitude = fingerprinter.compute_spectrogram(query_audio, query_sr)
                        peaks = fingerprinter.find_peaks(magnitude, frequencies, threshold_db)
                        
                        if use_pairs:
                            query_fps = fingerprinter.create_fingerprint_pairs(peaks, frequencies, times)
                        else:
                            query_fps = fingerprinter.create_single_peak_fingerprints(peaks, frequencies, times)
                        
                        st.success(f"Found {len(peaks)} peaks, {len(query_fps)} fingerprints")
                    
                    # Plot spectrogram
                    st.subheader("Spectrogram")
                    fig = plt.figure(figsize=(12, 5))
                    plt.pcolormesh(times, frequencies, magnitude, shading='auto', cmap='viridis', alpha=0.7)
                    plt.ylabel('Frequency (Hz)')
                    plt.xlabel('Time (s)')
                    plt.colorbar(label='Magnitude (dB)')
                    plt.ylim([fingerprinter.freq_min, fingerprinter.freq_max])
                    st.pyplot(fig)
                    
                    # Plot constellation
                    st.subheader("Peak constellation")
                    fig = plt.figure(figsize=(12, 5))
                    plt.pcolormesh(times, frequencies, magnitude, shading='auto', cmap='viridis', alpha=0.7)
                    if peaks:
                        freq_peaks = frequencies[np.array([p[0] for p in peaks])]
                        time_peaks = times[np.array([p[1] for p in peaks])]
                        plt.scatter(time_peaks, freq_peaks, c='red', s=50, marker='o',
                                   edgecolors='white', linewidth=0.5, alpha=0.8)
                    plt.ylabel('Frequency (Hz)')
                    plt.xlabel('Time (s)')
                    plt.colorbar(label='Magnitude (dB)')
                    plt.ylim([fingerprinter.freq_min, fingerprinter.freq_max])
                    st.pyplot(fig)
                    
                    # Match against database
                    with st.spinner("Matching against database..."):
                        results = fingerprinter.match_query(query_audio, query_sr, 
                                                           st.session_state.database, use_pairs)
                    
                    # Find best match
                    best_match = max(results.items(), key=lambda x: x[1]['score'])
                    best_song = best_match[0]
                    best_score = best_match[1]['score']
                    
                    # Display results
                    st.subheader("Result")
                    
                    # Best match card
                    if best_score > 0:
                        _sorted = sorted((v['score'] for v in results.values()), reverse=True)
                        _runner = _sorted[1] if len(_sorted) > 1 else 0
                        st.markdown(f"""
<div class="match">
  <small>BEST MATCH</small>
  <div class="song">{best_song}</div>
  <div class="stats">
    <span>Aligned votes <b>{best_score}</b></span>
    <span>Runner-up <b>{_runner}</b></span>
    <span>Margin <b>{(best_score / _runner):.0f}x</b></span>
  </div>
</div>""" if _runner else f"""
<div class="match"><small>BEST MATCH</small><div class="song">{best_song}</div>
<div class="stats"><span>Aligned votes <b>{best_score}</b></span></div></div>""", unsafe_allow_html=True)
                        
                        # Score histogram
                        fig = plt.figure(figsize=(10, 5))
                        song_names = list(results.keys())
                        scores = [results[s]['score'] for s in song_names]
                        colors = ['#22D3EE' if s == best_song else '#8B7CFF' for s in song_names]
                        plt.bar(song_names, scores, color=colors, alpha=0.7)
                        plt.ylabel('Match Score')
                        plt.xlabel('Song')
                        plt.title('Matching Scores for All Songs')
                        plt.xticks(rotation=45, ha='right')
                        plt.tight_layout()
                        st.pyplot(fig)
                        
                        # Offset histogram for best match
                        st.subheader("Offset histogram (best match)")
                        st.caption(
                            "Each bar is a time offset (query time vs. database time) at which a "
                            "fingerprint hash matched. A genuine match produces one tall, sharp "
                            "spike (all matching hashes agree on the same alignment); a wrong "
                            "song produces short, scattered bars at random offsets."
                        )
                        if results[best_song]['offset_histogram']:
                            histogram = results[best_song]['offset_histogram']
                            fig = plt.figure(figsize=(10, 5))
                            offsets = sorted(histogram.keys())
                            counts = [histogram[o] for o in offsets]
                            plt.bar(offsets, counts, width=0.15, alpha=0.8, color='green')
                            plt.xlabel('Time Offset (s) = db_time − query_time')
                            plt.ylabel('Number of Matching Fingerprints')
                            best_offset = results[best_song]['best_offset']
                            plt.title(f'Alignment for "{best_song}"  (peak offset ≈ {best_offset:.1f}s, '
                                      f'score = {results[best_song]["score"]})')
                            plt.tight_layout()
                            st.pyplot(fig)
                        
                        # Comparison table
                        st.subheader("All song scores")
                        results_data = []
                        for song, res in sorted(results.items(), key=lambda x: x[1]['score'], reverse=True):
                            results_data.append({
                                'Song': song,
                                'Match Score': res['score'],
                                'Query FPs': res['num_query_peaks'],
                                'Confidence': f"{(res['score'] / max(1, res['num_query_peaks']) * 100):.1f}%"
                            })
                        st.dataframe(results_data, width="stretch")
                    else:
                        st.error("No matches found in the database.")
                    
                    os.unlink(query_path)
                    
                except Exception as e:
                    st.error(f"Error processing query: {e}")

# ==================== TAB 2B: BATCH MODE ====================
with tab2b:
    st.header("Batch identification")
    st.write("Upload multiple WAV files and get predictions for all of them. Results will be saved as `results.csv`")
    
    if 'database' not in st.session_state or not st.session_state.database:
        st.warning("No database loaded yet. Add songs in the **Library** tab first.")
    else:
        st.subheader("Upload Query Clips (Batch)")
        batch_files = st.file_uploader(
            "Upload multiple WAV or MP3 files for batch processing",
            type=['wav', 'mp3'],
            accept_multiple_files=True,
            key='batch_upload'
        )
        
        if batch_files:
            if st.button("Process batch", key="process_batch", type="primary"):
                st.info(f"Processing {len(batch_files)} files...")
                
                # Create temporary directory for batch files
                batch_temp_dir = tempfile.mkdtemp()
                batch_results = []
                progress_bar = st.progress(0)
                
                for idx, batch_file in enumerate(batch_files):
                    file_path = os.path.join(batch_temp_dir, batch_file.name)
                    with open(file_path, 'wb') as f:
                        f.write(batch_file.getbuffer())
                    
                    # Get filename without extension (for results.csv)
                    filename_no_ext = os.path.splitext(batch_file.name)[0]
                    
                    try:
                        # Load and process
                        query_audio, query_sr = fingerprinter.load_audio(file_path)
                        
                        # Extract fingerprints
                        frequencies, times, magnitude = fingerprinter.compute_spectrogram(query_audio, query_sr)
                        peaks = fingerprinter.find_peaks(magnitude, frequencies, threshold_db)
                        
                        if use_pairs:
                            query_fps = fingerprinter.create_fingerprint_pairs(peaks, frequencies, times)
                        else:
                            query_fps = fingerprinter.create_single_peak_fingerprints(peaks, frequencies, times)
                        
                        # Match against database
                        results = fingerprinter.match_query(query_audio, query_sr, 
                                                           st.session_state.database, use_pairs)
                        
                        # Find best match
                        if results:
                            best_match = max(results.items(), key=lambda x: x[1]['score'])
                            best_song = best_match[0]
                            best_score = best_match[1]['score']
                        else:
                            best_song = "NO_MATCH"
                            best_score = 0
                        
                        batch_results.append({
                            'filename': filename_no_ext,
                            'prediction': best_song,
                            'score': best_score
                        })
                        
                    except Exception as e:
                        st.warning(f"Error processing {batch_file.name}: {e}")
                        batch_results.append({
                            'filename': filename_no_ext,
                            'prediction': 'ERROR',
                            'score': 0
                        })
                    
                    progress_bar.progress((idx + 1) / len(batch_files))
                
                # Display results
                st.success(f"Processed {len(batch_results)} files.")
                
                # Create and display results table
                results_df = []
                for result in batch_results:
                    results_df.append({
                        'filename': result['filename'],
                        'prediction': result['prediction'],
                        'confidence': f"{result['score']:.1f}"
                    })
                
                st.subheader("Batch results")
                st.dataframe(results_df, width="stretch")
                
                # Create results.csv in the exact format required
                csv_content = "filename,prediction\n"
                for result in batch_results:
                    csv_content += f"{result['filename']},{result['prediction']}\n"
                
                # Save to session state for download
                st.session_state.results_csv = csv_content
                
                # Download button
                st.download_button(
                    label="Download results.csv",
                    data=csv_content,
                    file_name="results.csv",
                    mime="text/csv"
                )
                
                st.caption("results.csv has two columns: filename, prediction.")

# ==================== TAB 3: HOW IT WORKS ====================
with tab3:
    st.header("How it works")

    st.subheader("The pipeline")
    st.markdown("""
<div class="step"><div class="n">1</div><div><b>Spectrogram.</b> The audio is split into short windows and transformed with an FFT, giving energy per frequency over time.</div></div>
<div class="step"><div class="n">2</div><div><b>Peaks.</b> Local maxima above a dB threshold are kept. These "constellation points" survive noise and volume changes.</div></div>
<div class="step"><div class="n">3</div><div><b>Peak-pair hashes.</b> Each peak is paired with nearby later peaks and hashed as (f₁, f₂, Δt). Two frequencies plus a time gap are far more distinctive than one peak.</div></div>
<div class="step"><div class="n">4</div><div><b>Offset voting.</b> Matching hashes vote for a time offset between the clip and each song. The right song produces one tall spike in that histogram; wrong songs scatter.</div></div>
""", unsafe_allow_html=True)

    st.divider()
    st.subheader("Measured performance")
    st.caption("Random clips cut from all 50 indexed songs, white Gaussian noise added at the stated SNR. "
               "Clips come from the indexed files, so this is not a speaker-recorded test.")
    perf_col1, perf_col2 = st.columns([3, 2])
    with perf_col1:
        st.dataframe(
            {
                "Condition": ["10 s, clean", "10 s, SNR 10 dB", "10 s, SNR 0 dB",
                              "5 s, clean", "5 s, SNR 0 dB", "5 s, SNR -5 dB"],
                "Correct": ["50 / 50", "49 / 50", "46 / 50", "50 / 50", "29 / 50", "10 / 50"],
                "Accuracy": ["100%", "98%", "92%", "100%", "58%", "20%"],
                "Median query": ["0.83 s", "0.82 s", "0.82 s", "0.41 s", "0.40 s", "0.40 s"],
            },
            hide_index=True, width="stretch",
        )
    with perf_col2:
        if os.path.exists("accuracy_vs_snr.png"):
            st.image("accuracy_vs_snr.png", width="stretch")

    st.divider()
    st.subheader("Strengths and limits")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
<div class="card good"><h4>Handles well</h4><ul>
<li>White noise down to 0 dB SNR on 10 s clips (92%)</li>
<li>Clips starting anywhere in the song</li>
<li>Volume and gain changes</li>
<li>Sub-second lookup across about 2 million fingerprints</li>
</ul></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
<div class="card bad"><h4>Struggles with</h4><ul>
<li>Short clips in heavy noise (5 s at -5 dB: 20%)</li>
<li>Pitch shifts, since hashes use absolute frequencies</li>
<li>Strong time stretching and heavy codec compression</li>
</ul></div>""", unsafe_allow_html=True)

    st.divider()
    st.subheader("Why peak pairs beat single peaks")
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("""
<div class="card"><h4>Single peaks</h4><ul>
<li>One frequency appears in many songs</li>
<li>High false-positive rate</li>
<li>Little information to align on</li>
</ul></div>""", unsafe_allow_html=True)
    with p2:
        st.markdown("""
<div class="card"><h4>Peak pairs</h4><ul>
<li>(f₁, f₂, Δt) is a much more distinctive key</li>
<li>Far fewer accidental matches</li>
<li>Pairs carry timing, so offsets line up at the true position</li>
</ul></div>""", unsafe_allow_html=True)

    st.divider()
    st.subheader("Window size trade-off")
    w1, w2 = st.columns(2)
    with w1:
        st.markdown("""
<div class="card"><h4>Short window (e.g. 512)</h4><ul>
<li>Sharper timing, precise note onsets</li>
<li>Blurred frequencies</li>
<li>Suits percussive, fast-changing sound</li>
</ul></div>""", unsafe_allow_html=True)
    with w2:
        st.markdown("""
<div class="card"><h4>Long window (e.g. 4096)</h4><ul>
<li>Sharp frequency peaks</li>
<li>Slower to follow changes</li>
<li>Suits sustained tones and stable peaks</li>
</ul></div>""", unsafe_allow_html=True)

    st.divider()
    st.subheader("Next improvements")
    st.markdown("""
- **Pitch-invariant hashing.** Use frequency ratios (f₂/f₁) or chroma features so small pitch or speed shifts still match.
- **Confidence threshold.** Return "no match" when the best offset spike is not clearly above the runner-up.
- **Faster peak detection.** Vectorized local-maximum filtering to cut indexing time.
- **Speaker-recorded evaluation.** Test with phone recordings, not only synthetic noise.
""")

    st.divider()
    st.subheader("Current parameters")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("FFT size", fingerprinter.n_fft)
    k2.metric("Hop length", fingerprinter.hop_length)
    k3.metric("Frequency range", f"{int(fingerprinter.freq_min)}-{int(fingerprinter.freq_max)} Hz")
    k4.metric("Peak threshold", f"{threshold_db} dB")
    st.caption(f"Fingerprint type: {'peak pairs' if use_pairs else 'single peaks'}. Adjust the sliders in the sidebar.")
