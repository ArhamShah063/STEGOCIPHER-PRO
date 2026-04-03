import io
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

# Optional OpenCV import for keypoint detection
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# ── PAGE CONFIG & STYLING ──────────────────────────────────────────────────
st.set_page_config(page_title="Forensic Image Steganography & Analysis Dashboard", page_icon="🔐", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');
html, body, .stApp { background:#080c14; color:#d0e8ff; font-family:'Rajdhani',sans-serif; }
h1,h2,h3 { font-family:'Share Tech Mono',monospace; color:#00ffe7; }
.stMetric { background:#0d1624; border:1px solid #1a3a5c; border-radius:8px; padding:10px; }
section[data-testid="stSidebar"] { background:#060a12; border-right:1px solid #1a3a5c; }
.stButton button { background:#00ffe7 !important; color:#080c14 !important; font-weight:700 !important; border-radius:6px; width: 100%; }
.metric-card { background:#0d1624; border:1px solid #1a3a5c; border-radius:8px; padding:14px 18px; text-align:center; }
.metric-card .label { font-size:0.78rem; color:#5a8abf; text-transform:uppercase; letter-spacing:1px; }
.metric-card .value { font-size:1.6rem; font-family:'Share Tech Mono',monospace; color:#00ffe7; margin-top:4px; }
.metric-card .sub { font-size:0.7rem; color:#3a6a9c; margin-top:2px; }
.section-header { background:linear-gradient(90deg,#0d1f35,#080c14); border-left:3px solid #00ffe7;
    padding:10px 16px; border-radius:0 6px 6px 0; margin:18px 0 10px 0;
    font-family:'Share Tech Mono',monospace; color:#00ffe7; font-size:1.05rem; }
</style>
""", unsafe_allow_html=True)

DELIMITER = "$$END$$"

# ── CORE ENCODE / DECODE ───────────────────────────────────────────────────
def text_to_bits(text):
    bits = []
    for ch in text:
        bits.extend([int(x) for x in format(ord(ch), '08b')])
    return bits

def bits_to_text(bits):
    chars = []
    for i in range(0, len(bits) - 7, 8):
        byte = ''.join(str(b) for b in bits[i:i+8])
        chars.append(chr(int(byte, 2)))
    return ''.join(chars)

def encode_message(img_array, message):
    full_message = message + DELIMITER
    bits = text_to_bits(full_message)
    flat = img_array.flatten().copy()
    if len(bits) > len(flat):
        return None, "Message too long for this image!"
    for i, bit in enumerate(bits):
        flat[i] = (flat[i] & 0xFE) | bit
    return flat.reshape(img_array.shape), len(bits)

def decode_message(img_array):
    flat = img_array.flatten()
    bits = [int(p) & 1 for p in flat]
    text = bits_to_text(bits)
    if DELIMITER in text:
        return text[:text.index(DELIMITER)]
    return "⚠️ No hidden message found or data corrupted."

# ── QUALITY METRICS ────────────────────────────────────────────────────────
def calculate_mse(original, stego):
    return np.mean((original.astype(np.float64) - stego.astype(np.float64)) ** 2)

def calculate_psnr(mse, max_pixel=255.0):
    if mse == 0:
        return float('inf')
    return 10 * np.log10((max_pixel ** 2) / mse)

# ── PLOT STYLING HELPER ────────────────────────────────────────────────────
def _style_ax(ax, title=None, title_color='#00ffe7'):
    ax.set_facecolor("#0d1624")
    ax.tick_params(colors='#5a8abf', labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor('#1a3a5c')
    if title:
        ax.set_title(title, color=title_color, fontsize=9, fontfamily='monospace')

# ── EXISTING PLOT FUNCTIONS ────────────────────────────────────────────────
def plot_histogram_comparison(orig_arr, stego_arr):
    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    fig.patch.set_facecolor("#080c14")
    channels = ['Red', 'Green', 'Blue']
    colors = ['#ff4444', '#44ff88', '#4488ff']
    for i, (ch, col) in enumerate(zip(channels, colors)):
        for row, arr, lbl in [(0, orig_arr, 'Original'), (1, stego_arr, 'Stego')]:
            _style_ax(axes[row][i], f"{lbl} — {ch}", title_color=col)
            axes[row][i].hist(arr[:, :, i].flatten(), bins=128, color=col, alpha=0.85, linewidth=0)
            axes[row][i].set_xlim(0, 255)
    fig.suptitle("Histogram Comparison: Original vs Stego", color='#00ffe7',
                 fontsize=13, fontfamily='monospace', y=1.01)
    plt.tight_layout()
    return fig

def plot_rgb_channel_graphs(orig_arr, stego_arr):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
    fig.patch.set_facecolor("#080c14")
    channels = ['Red', 'Green', 'Blue']
    colors_orig  = ['#ff6666', '#66ff99', '#6699ff']
    colors_stego = ['#ff0000', '#00ff55', '#0044ff']
    mid_row = orig_arr.shape[0] // 2
    x = np.arange(orig_arr.shape[1])
    for i, (ch, co, cs) in enumerate(zip(channels, colors_orig, colors_stego)):
        _style_ax(axes[i], f"{ch} Channel (Mid Row)", title_color=co)
        axes[i].plot(x, orig_arr[mid_row, :, i],  color=co, label='Original', alpha=0.7, linewidth=1)
        axes[i].plot(x, stego_arr[mid_row, :, i], color=cs, label='Stego',    alpha=0.5, linewidth=1, linestyle='--')
        axes[i].legend(fontsize=7, facecolor='#0d1624', edgecolor='#1a3a5c', labelcolor='#d0e8ff')
        axes[i].set_ylim(0, 255)
    fig.suptitle("RGB Channel Intensity — Original vs Stego (Sampled Row)",
                 color='#00ffe7', fontsize=12, fontfamily='monospace')
    plt.tight_layout()
    return fig

def plot_difference_map(orig_arr, stego_arr):
    diff = np.abs(orig_arr.astype(np.int16) - stego_arr.astype(np.int16))
    return np.clip(diff * 128, 0, 255).astype(np.uint8)

# ══════════════════════════════════════════════════════════════════════════
# NEW GRAPH 1 — BER HEATMAP
# ══════════════════════════════════════════════════════════════════════════
def compute_ber_matrix(img_array, max_steps=14):
    """
    14×14 Bit Error Rate matrix.
    Row i  = encode a synthetic payload of step-i bits.
    Col j  = attempt decode at step-j bit width.
    BER    = fraction of differing bits between encoded payload and extracted bits.
    Diagonal (i==j) should be ~0 for a lossless LSB scheme.
    """
    capacity = img_array.size
    step = max(capacity // (max_steps * 8), 8)
    ber_matrix = np.zeros((max_steps, max_steps), dtype=np.float32)

    for i in range(max_steps):
        n_bits_encode = (i + 1) * step
        rng = np.random.default_rng(seed=i * 31)
        msg_bits = rng.integers(0, 2, size=n_bits_encode).astype(np.uint8)

        flat = img_array.flatten().copy()
        if n_bits_encode > len(flat):
            ber_matrix[i, :] = 0.5
            continue
        flat[:n_bits_encode] = (flat[:n_bits_encode] & 0xFE) | msg_bits

        for j in range(max_steps):
            n_bits_decode = (j + 1) * step
            extract_len   = min(n_bits_encode, n_bits_decode, len(flat))
            extracted     = flat[:extract_len] & 1
            original      = msg_bits[:extract_len]
            ber_matrix[i, j] = float(np.sum(extracted != original)) / extract_len if extract_len else 0.5

    return ber_matrix

def plot_ber_heatmap(ber_matrix):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        'ber', ['#0a0020', '#3b0066', '#8b0000', '#cc3300', '#ff6600', '#ffcc44', '#fffde0'])

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor("#080c14")
    _style_ax(ax)
    im = ax.imshow(ber_matrix, cmap=cmap, vmin=0, vmax=0.5, aspect='auto', interpolation='nearest')

    n = ber_matrix.shape[0]
    for i in range(n):
        for j in range(n):
            val = ber_matrix[i, j]
            tc  = '#ffffff' if val > 0.25 else '#00ffe7'
            ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                    fontsize=7, color=tc, fontfamily='monospace')

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(colors='#5a8abf', labelsize=8)
    cbar.set_label('BER  (0 = perfect  ·  0.5 = random noise)', color='#5a8abf',
                   fontsize=8, fontfamily='monospace')
    ax.set_xlabel("Decode Payload Step  (j)", color='#5a8abf', fontfamily='monospace')
    ax.set_ylabel("Encode Payload Step  (i)", color='#5a8abf', fontfamily='monospace')
    ax.set_title("Bit Error Rate Matrix — Payload Size Stress Test",
                 color='#00ffe7', fontfamily='monospace', fontsize=11, pad=12)
    plt.tight_layout()
    return fig

# ══════════════════════════════════════════════════════════════════════════
# NEW GRAPH 2 — CROSS-IMAGE DETECTION MATRIX
# ══════════════════════════════════════════════════════════════════════════
def compute_detection_matrix(orig_arr, stego_arr):
    """
    2×2 matrix of LSB-plane BER between all pairings:
        [Original↔Original,  Original↔Stego  ]
        [Stego↔Original,     Stego↔Stego     ]
    Low off-diagonal = embed is statistically subtle.
    """
    def lsb_ber(a, b):
        fa = (a.flatten() & 1).astype(np.float32)
        fb = (b.flatten() & 1).astype(np.float32)
        n  = min(len(fa), len(fb))
        return round(float(np.mean(fa[:n] != fb[:n])), 4)

    return np.array([
        [lsb_ber(orig_arr,  orig_arr),  lsb_ber(orig_arr,  stego_arr)],
        [lsb_ber(stego_arr, orig_arr),  lsb_ber(stego_arr, stego_arr)]
    ])

def plot_detection_matrix(matrix, title="LSB Fingerprint\nCross-Detection Matrix"):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        'detect', ['#0a0020', '#3b0066', '#8b0000', '#cc3300', '#ff7722', '#ffeecc'])

    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#080c14")
    _style_ax(ax)
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=0.5, aspect='auto')

    labels = ['Original', 'Stego']
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            tc  = '#ffffff' if val > 0.2 else '#00ffe7'
            ax.text(j, i, f"{val:.4f}", ha='center', va='center',
                    fontsize=14, fontweight='bold', color=tc, fontfamily='monospace')

    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, color='#5a8abf', fontfamily='monospace')
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels, color='#5a8abf', fontfamily='monospace',
                                                rotation=90, va='center')
    ax.set_xlabel("Decode From  →", color='#5a8abf', fontfamily='monospace', fontsize=9)
    ax.set_ylabel("Encode Into  ↓", color='#5a8abf', fontfamily='monospace', fontsize=9)
    ax.set_title(title, color='#00ffe7', fontfamily='monospace', fontsize=9, pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors='#5a8abf', labelsize=7)
    cbar.set_label('BER score', color='#5a8abf', fontsize=7, fontfamily='monospace')
    plt.tight_layout()
    return fig

# ══════════════════════════════════════════════════════════════════════════
# NEW GRAPH 3 — KEYPOINT DISTRIBUTION HEATMAP
# ══════════════════════════════════════════════════════════════════════════
def _gaussian_spread(heatmap, sigma_frac=20):
    from scipy.ndimage import gaussian_filter
    sigma = max(heatmap.shape) // sigma_frac
    return gaussian_filter(heatmap, sigma=sigma)

def keypoint_heatmap_cv2(gray, method='ORB'):
    h, w   = gray.shape
    hm     = np.zeros((h, w), dtype=np.float32)
    det    = cv2.ORB_create(nfeatures=5000) if method == 'ORB' else cv2.SIFT_create(nfeatures=5000)
    kps    = det.detect(gray, None)
    for kp in kps:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        if 0 <= x < w and 0 <= y < h:
            hm[y, x] += 1
    return _gaussian_spread(hm), len(kps)

def keypoint_heatmap_numpy(gray):
    """Harris corner detector — pure numpy fallback (no OpenCV needed)."""
    from scipy.ndimage import gaussian_filter
    f  = gray.astype(np.float32)
    Ix = np.gradient(f, axis=1)
    Iy = np.gradient(f, axis=0)
    Ixx = gaussian_filter(Ix * Ix, sigma=2)
    Iyy = gaussian_filter(Iy * Iy, sigma=2)
    Ixy = gaussian_filter(Ix * Iy, sigma=2)
    R   = (Ixx * Iyy - Ixy ** 2) - 0.05 * (Ixx + Iyy) ** 2
    R   = np.maximum(R, 0)
    n_kps = int(np.sum(R > R.max() * 0.1))
    return _gaussian_spread(R), n_kps

def plot_keypoint_heatmap(heatmap, title, n_kps):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        'kp', ['#000000', '#1a0000', '#5a0000', '#aa0000',
               '#ff4400', '#ff9900', '#ffee00', '#ffffff'])

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#080c14")
    ax.set_facecolor("#000000")
    im = ax.imshow(heatmap, cmap=cmap, interpolation='bilinear', aspect='auto')
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(colors='#5a8abf', labelsize=8)
    cbar.set_label('Keypoint Density', color='#5a8abf', fontsize=8, fontfamily='monospace')
    ax.set_title(f"{title}\n({n_kps:,} keypoints detected)",
                 color='#00ffe7', fontfamily='monospace', fontsize=9, pad=10)
    ax.tick_params(colors='#5a8abf', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#1a3a5c')
    plt.tight_layout()
    return fig

# ══════════════════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════════════════
st.title("🔐 STEGOCIPHER PRO")
st.markdown("### Forensic Image Steganography & Advanced Analysis Dashboard")
st.divider()

tab1, tab2 = st.tabs(["📥 ENCODE & ANALYZE", "📤 DECODE & EXTRACT"])

# ══ ENCODE TAB ═════════════════════════════════════════════════════════════
with tab1:
    col_in, col_pre = st.columns([1, 1])
    with col_in:
        enc_file = st.file_uploader("Upload Carrier PNG", type=["png"], key="uploader")
        secret   = st.text_area("Secret Message to Hide", height=150)

    if enc_file and secret:
        img     = Image.open(enc_file).convert("RGB")
        img_arr = np.array(img)
        h, w, c = img_arr.shape

        encoded_arr, total_bits = encode_message(img_arr, secret)

        if encoded_arr is not None:
            stego_img = Image.fromarray(encoded_arr.astype(np.uint8))

            with col_pre:
                st.image(stego_img, caption="Output Stego-Image", use_container_width=True)
                buf = io.BytesIO()
                stego_img.save(buf, format="PNG")
                st.download_button("⬇️ DOWNLOAD ENCODED IMAGE", buf.getvalue(),
                                   "stego_output.png", "image/png")

            # ── BASIC FORENSIC METRICS ───────────────────────────────────
            st.markdown("## 🕵️ Forensic Analysis")
            m1, m2, m3 = st.columns(3)
            m1.metric("Payload Size",  f"{total_bits} bits")
            m2.metric("Capacity Used", f"{(total_bits / img_arr.size) * 100:.4f}%")
            m3.metric("Integrity",     "Lossless (PNG)")

            st.markdown("### 📍 Data Localization")
            mask_flat = np.zeros(img_arr.size, dtype=np.uint8)
            mask_flat[:total_bits] = 255
            st.image(mask_flat.reshape(img_arr.shape)[:, :, 0],
                     caption="White = location of hidden bits", width=700)

            st.markdown("### 🎞️ Bit-Plane 0 (LSB Visualisation)")
            st.image((encoded_arr[:, :, 0] & 1) * 255,
                     caption="Pure static = message is well hidden.", width=700)

            st.markdown("### 📊 Frequency Spectrum (FFT Analysis)")
            fig_fft, ax_fft = plt.subplots(figsize=(10, 3))
            ax_fft.set_facecolor("#080c14"); fig_fft.patch.set_facecolor("#080c14")
            ax_fft.plot(np.abs(np.fft.rfft(img_arr.flatten()[:10000])),
                        color="cyan",    label="Original", alpha=0.8)
            ax_fft.plot(np.abs(np.fft.rfft(encoded_arr.flatten()[:10000])),
                        color="magenta", label="Stego",    alpha=0.5, linestyle="--")
            ax_fft.legend(facecolor='#0d1624', edgecolor='#1a3a5c', labelcolor='#d0e8ff')
            ax_fft.tick_params(colors='#5a8abf')
            for spine in ax_fft.spines.values(): spine.set_edgecolor('#1a3a5c')
            st.pyplot(fig_fft)

            # ── ADVANCED ANALYSIS TOOLS ──────────────────────────────────
            st.markdown("---")
            st.markdown("## 🧪 Advanced Analysis Tools")

            # PSNR & MSE
            st.markdown('<div class="section-header">📐 Image Quality Degradation — PSNR & MSE</div>',
                        unsafe_allow_html=True)
            mse_val  = calculate_mse(img_arr, encoded_arr)
            psnr_val = calculate_psnr(mse_val)
            qa1, qa2, qa3 = st.columns(3)
            with qa1:
                st.markdown(f"""<div class="metric-card">
                    <div class="label">Mean Squared Error (MSE)</div>
                    <div class="value">{mse_val:.6f}</div>
                    <div class="sub">Lower is better · 0 = identical</div></div>""",
                    unsafe_allow_html=True)
            with qa2:
                psnr_display = f"{psnr_val:.2f} dB" if psnr_val != float('inf') else "∞ dB"
                quality_note = "Excellent" if psnr_val > 50 else ("Good" if psnr_val > 40 else "Detectable")
                st.markdown(f"""<div class="metric-card">
                    <div class="label">Peak Signal-to-Noise Ratio</div>
                    <div class="value">{psnr_display}</div>
                    <div class="sub">&gt; 40 dB = imperceptible · {quality_note}</div></div>""",
                    unsafe_allow_html=True)
            with qa3:
                changed_px = int(total_bits / 3) + 1
                st.markdown(f"""<div class="metric-card">
                    <div class="label">Pixels Modified</div>
                    <div class="value">{changed_px:,}</div>
                    <div class="sub">{(changed_px/(h*w))*100:.4f}% of {h}×{w}</div></div>""",
                    unsafe_allow_html=True)

            if psnr_val != float('inf'):
                bar_pct   = min(psnr_val / 70 * 100, 100)
                bar_color = "#00ff88" if psnr_val > 50 else ("#ffcc00" if psnr_val > 40 else "#ff4444")
                st.markdown(f"""
                <div style="background:#0d1624;border:1px solid #1a3a5c;border-radius:8px;
                            padding:12px 16px;margin:12px 0;">
                    <div style="font-size:.75rem;color:#5a8abf;margin-bottom:6px;font-family:monospace;">
                        PSNR QUALITY METER</div>
                    <div style="background:#060a12;border-radius:4px;height:18px;overflow:hidden;">
                        <div style="width:{bar_pct:.1f}%;height:100%;
                            background:linear-gradient(90deg,#00ffe7,{bar_color});border-radius:4px;"></div></div>
                    <div style="display:flex;justify-content:space-between;font-size:.65rem;
                                color:#3a6a9c;margin-top:4px;font-family:monospace;">
                        <span>0 dB (Destroyed)</span><span>40 dB (Good)</span><span>70 dB (Perfect)</span>
                    </div></div>""", unsafe_allow_html=True)

            # Histogram comparison
            st.markdown('<div class="section-header">📊 Histogram Comparison — Original vs Stego</div>',
                        unsafe_allow_html=True)
            st.caption("Identical histograms confirm statistically subtle steganography.")
            st.pyplot(plot_histogram_comparison(img_arr, encoded_arr))

            # RGB graphs
            st.markdown('<div class="section-header">🌈 RGB Channel Intensity Graph</div>',
                        unsafe_allow_html=True)
            st.caption("Overlaid pixel intensities along the middle row of both images.")
            st.pyplot(plot_rgb_channel_graphs(img_arr, encoded_arr))

            # Difference map
            st.markdown('<div class="section-header">🔬 Amplified Difference Map</div>',
                        unsafe_allow_html=True)
            st.caption("LSB differences amplified ×128 — only the payload region lights up.")
            st.image(plot_difference_map(img_arr, encoded_arr),
                     caption="Amplified per-pixel difference (Original – Stego)", width=700)

            # Per-channel quality
            st.markdown('<div class="section-header">📉 Per-Channel Quality Metrics</div>',
                        unsafe_allow_html=True)
            ch_cols = st.columns(3)
            for i, (col, cname, cbg, cacc) in enumerate(zip(
                    ch_cols,
                    ['Red', 'Green', 'Blue'],
                    ['#1a0808', '#081a0e', '#080e1a'],
                    ['#ff6666', '#66ff99', '#6699ff'])):
                ch_mse  = calculate_mse(img_arr[:, :, i], encoded_arr[:, :, i])
                ch_psnr = calculate_psnr(ch_mse)
                ch_psnr_str = f"{ch_psnr:.2f} dB" if ch_psnr != float('inf') else "∞ dB"
                col.markdown(f"""
                <div style="background:{cbg};border:1px solid {cacc}33;border-radius:8px;
                            padding:12px;text-align:center;">
                    <div style="color:{cacc};font-family:monospace;font-size:.9rem;font-weight:700;">{cname}</div>
                    <div style="color:#d0e8ff;font-size:1.05rem;font-family:monospace;">MSE: {ch_mse:.6f}</div>
                    <div style="color:{cacc};font-size:1.05rem;font-family:monospace;">PSNR: {ch_psnr_str}</div>
                </div>""", unsafe_allow_html=True)

            # ── RESEARCH-GRADE ANALYSIS ──────────────────────────────────
            st.markdown("---")
            st.markdown("## 🔭 Research-Grade Analysis")

            
            # ── NEW GRAPH 2: DETECTION MATRIX ────────────────────────────
            st.markdown('<div class="section-header">🟦 Cross-Image Detection Matrix</div>',
                        unsafe_allow_html=True)
            st.caption(
                "2×2 LSB-fingerprint BER matrix across (Original, Stego) pairings. "
                "Diagonal ≈ 0.000 (image vs itself). "
                "Off-diagonal reveals how detectably the LSB plane changed after embedding. "
                "Lower off-diagonal = better steganography.")

            det_matrix = compute_detection_matrix(img_arr, encoded_arr)
            dc1, dc2 = st.columns(2)
            with dc1:
                st.pyplot(plot_detection_matrix(det_matrix))
            with dc2:
                st.markdown("""
                <div style="background:#0d1624;border:1px solid #1a3a5c;border-radius:8px;
                            padding:16px;font-family:monospace;font-size:.82rem;line-height:2;">
                    <div style="color:#00ffe7;font-size:.9rem;margin-bottom:6px;">📖 HOW TO READ THIS</div>
                    <div style="color:#5a8abf;">Original → Original</div>
                    <div style="color:#d0e8ff;margin-bottom:6px;">Always 0.0000 — image vs itself.</div>
                    <div style="color:#5a8abf;">Original → Stego</div>
                    <div style="color:#d0e8ff;margin-bottom:6px;">LSB BER. Low = embed is subtle &amp; hard to detect.</div>
                    <div style="color:#5a8abf;">Stego → Original</div>
                    <div style="color:#d0e8ff;margin-bottom:6px;">Same as above (symmetric).</div>
                    <div style="color:#5a8abf;">Stego → Stego</div>
                    <div style="color:#d0e8ff;">Always 0.0000 — stego vs itself.</div>
                </div>""", unsafe_allow_html=True)
            dm_off = (det_matrix[0, 1] + det_matrix[1, 0]) / 2
            st.metric("Average Off-Diagonal BER (detectability score)", f"{dm_off:.4f}",
                      help="< 0.05 = excellent stealth · > 0.15 = detectable by LSB analysis")

            # ── NEW GRAPH 3: KEYPOINT HEATMAP ────────────────────────────
            st.markdown('<div class="section-header">🟩 Keypoint Distribution Heatmap — ORB & SIFT</div>',
                        unsafe_allow_html=True)
            st.caption(
                "Spatial heatmap of detected image features. Bright = high keypoint density. "
                "Hiding data in high-density regions increases robustness against steganalysis "
                "because local pixel entropy is already high in those areas.")

            gray_orig  = np.array(Image.fromarray(img_arr).convert('L'))
            gray_stego = np.array(Image.fromarray(encoded_arr.astype(np.uint8)).convert('L'))

            if CV2_AVAILABLE:
                st.markdown("#### 🔵 ORB Detector (fast binary features)")
                k1, k2 = st.columns(2)
                with k1:
                    hm, n = keypoint_heatmap_cv2(gray_orig,  'ORB')
                    st.pyplot(plot_keypoint_heatmap(hm, "ORB — Original", n))
                with k2:
                    hm, n = keypoint_heatmap_cv2(gray_stego, 'ORB')
                    st.pyplot(plot_keypoint_heatmap(hm, "ORB — Stego", n))

                st.markdown("#### 🟡 SIFT Detector (scale-invariant, more accurate)")
                k3, k4 = st.columns(2)
                with k3:
                    hm, n = keypoint_heatmap_cv2(gray_orig,  'SIFT')
                    st.pyplot(plot_keypoint_heatmap(hm, "SIFT — Original", n))
                with k4:
                    hm, n = keypoint_heatmap_cv2(gray_stego, 'SIFT')
                    st.pyplot(plot_keypoint_heatmap(hm, "SIFT — Stego", n))
            else:
                st.info("ℹ️ OpenCV not installed — using Harris corner detector (numpy fallback). "
                        "Run `pip install opencv-python-headless` to enable ORB & SIFT.")
                k1, k2 = st.columns(2)
                with k1:
                    hm, n = keypoint_heatmap_numpy(gray_orig)
                    st.pyplot(plot_keypoint_heatmap(hm, "Harris Corners — Original", n))
                with k2:
                    hm, n = keypoint_heatmap_numpy(gray_stego)
                    st.pyplot(plot_keypoint_heatmap(hm, "Harris Corners — Stego", n))

        else:
            st.error("Error: Message is too large for this image's resolution.")

# ══ DECODE TAB ═════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Extract hidden data from a Stego-Object")
    dec_file = st.file_uploader("Upload Stego PNG", type=["png"], key="decoder")
    if dec_file:
        decoded_msg = decode_message(np.array(Image.open(dec_file).convert("RGB")))
        if "⚠️" in decoded_msg:
            st.warning(decoded_msg)
        else:
            st.success("Message Recovered Successfully!")
            st.code(decoded_msg, language=None)