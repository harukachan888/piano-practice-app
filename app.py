import gc
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import fitz  # PyMuPDF
from flask import Flask, jsonify, render_template, request, send_file
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
REF_DIR = BASE_DIR / "references"
SHEETS_DIR = BASE_DIR / "sheets"
PART_AUDIO_CACHE_DIR = BASE_DIR / "_part_audio_cache"
REF_DIR.mkdir(exist_ok=True)
SHEETS_DIR.mkdir(exist_ok=True)
PART_AUDIO_CACHE_DIR.mkdir(exist_ok=True)

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
SHEET_EXTS = {".pdf", ".png", ".jpg", ".jpeg"}
MAX_ANALYZE_SEC = 180.0
TARGET_SR = 11025
N_FFT = 2048
HOP_LENGTH = 1024


def convert_to_mono_wav(input_path: str) -> str:
    """ffmpegでモノラル11025HzのWAVへ変換する"""
    if shutil.which("ffmpeg") is not None:
        fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            input_path,
            "-ac",
            "1",
            "-ar",
            str(TARGET_SR),
            "-t",
            str(MAX_ANALYZE_SEC),
            tmp_wav,
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode == 0 and os.path.exists(tmp_wav):
            return tmp_wav
    return input_path


def build_part_preview_audio(src_audio: Path, part: str) -> Path:
    """両手音源から右手（高音強調・低音抑制）・左手（低音強調・高音抑制）のお手本MP3を生成してキャッシュする"""
    if part not in {"right", "left"} or shutil.which("ffmpeg") is None:
        return src_audio

    stat = src_audio.stat()
    cache_key = f"{src_audio.stem}_{part}_v2_{int(stat.st_mtime)}_{stat.st_size}.mp3"
    out_path = PART_AUDIO_CACHE_DIR / cache_key
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    if part == "right":
        # 左手（低音域）を強くカットし、右手の旋律域を聞き取りやすくする
        af_filter = "highpass=f=380:poles=2,equalizer=f=220:width_type=o:width=1.5:g=-14,treble=g=9:f=900,volume=1.3"
    else:
        # 右手（高音域）を強くカットし、左手の伴奏域を聞き取りやすくする
        af_filter = "lowpass=f=240:poles=2,equalizer=f=600:width_type=o:width=1.5:g=-14,bass=g=9:f=130,volume=1.3"

    fd, tmp_out = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src_audio),
            "-af",
            af_filter,
            "-ac",
            "1",
            "-b:a",
            "128k",
            tmp_out,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and os.path.exists(tmp_out) and os.path.getsize(tmp_out) > 0:
            shutil.move(tmp_out, str(out_path))
            return out_path
    finally:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)

    return src_audio


def load_audio_mono(audio_path: str):
    converted = convert_to_mono_wav(audio_path)
    try:
        sr, data = wavfile.read(converted)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if np.issubdtype(data.dtype, np.integer):
            max_val = float(np.iinfo(data.dtype).max)
            y = data.astype(np.float32) / max(1.0, max_val)
        else:
            y = data.astype(np.float32)

        max_samples = int(MAX_ANALYZE_SEC * sr)
        if y.size > max_samples:
            y = y[:max_samples]
        return y, int(sr)
    finally:
        if converted != audio_path and os.path.exists(converted):
            os.remove(converted)


def compute_chroma_12(mag: np.ndarray, freqs: np.ndarray, part: str = "both") -> np.ndarray:
    """STFT振幅スペクトルから12音階（C〜B）のクロマ特徴量を作る"""
    chroma = np.zeros((12, mag.shape[1]), dtype=np.float32)
    valid = (freqs >= 65.41) & (freqs <= 4186.01)
    if not np.any(valid):
        return chroma
    f_valid = freqs[valid]
    m_valid = np.sqrt(np.maximum(mag[valid], 0.0))

    if part == "right":
        weights = np.where(f_valid >= 246.94, 1.0, 0.25).astype(np.float32)[:, None]
        m_valid = m_valid * weights
    elif part == "left":
        weights = np.where(f_valid <= 329.63, 1.0, 0.25).astype(np.float32)[:, None]
        m_valid = m_valid * weights

    midi = 69.0 + 12.0 * np.log2(f_valid / 440.0)
    pitch_class = np.mod(np.round(midi).astype(int), 12)
    for pc in range(12):
        mask = pitch_class == pc
        if np.any(mask):
            chroma[pc] = np.sum(m_valid[mask], axis=0)
    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    return chroma / norms


def compute_melody_contour(mag: np.ndarray, freqs: np.ndarray, rms: np.ndarray, part: str = "both", num_bins: int = 96):
    """カラオケ精密採点バー表示用の音高推移（MIDIノート番号配列）を生成"""
    if part == "right":
        low_f, high_f = 246.94, 2093.0
    elif part == "left":
        low_f, high_f = 65.41, 392.0
    else:
        low_f, high_f = 98.0, 1760.0

    valid = (freqs >= low_f) & (freqs <= high_f)
    if not np.any(valid) or mag.shape[1] == 0:
        return [None] * num_bins

    f_sub = freqs[valid]
    m_sub = mag[valid]
    peak_idx = np.argmax(m_sub, axis=0)
    peak_freqs = f_sub[peak_idx]
    midi_frames = np.round(69.0 + 12.0 * np.log2(np.maximum(peak_freqs, 1.0) / 440.0)).astype(int)

    rms_thresh = float(np.percentile(rms, 20)) if rms.size > 0 else 0.0
    n_frames = len(midi_frames)
    edges = np.linspace(0, n_frames, num_bins + 1).astype(int)
    contour = []
    for i in range(num_bins):
        s, e = edges[i], max(edges[i] + 1, edges[i + 1])
        seg_rms = rms[s:e]
        if seg_rms.size == 0 or float(np.mean(seg_rms)) <= max(1e-5, rms_thresh):
            contour.append(None)
        else:
            seg_midi = midi_frames[s:e]
            vals, counts = np.unique(seg_midi, return_counts=True)
            contour.append(int(vals[np.argmax(counts)]))
    return contour


def extract_features(audio_path: str, hop_length: int = HOP_LENGTH, part: str = "both"):
    y, sr = load_audio_mono(audio_path)
    if y.size == 0:
        raise ValueError("音声データが空でした")

    raw_duration_sec = float(y.size) / max(1, sr)
    abs_y = np.abs(y)
    peak = float(np.max(abs_y))
    active_duration_sec = 0.0

    if peak > 1e-6:
        y_norm = y / peak
        abs_norm = np.abs(y_norm)
        active = np.where(abs_norm > 0.025)[0]
        if active.size > 0:
            start = max(0, int(active[0]) - int(0.15 * sr))
            end = min(y_norm.size, int(active[-1]) + int(0.15 * sr))
            active_duration_sec = float(max(0, end - start)) / max(1, sr)
            if end > start:
                y = y_norm[start:end]
            else:
                y = y_norm
        else:
            y = y_norm

    duration_sec = float(y.size) / max(1, sr)
    noverlap = max(0, N_FFT - hop_length)
    freqs, _, zxx = stft(
        y, fs=sr, nperseg=N_FFT, noverlap=noverlap, boundary=None
    )
    mag = np.abs(zxx).astype(np.float32)
    chroma_norm = compute_chroma_12(mag, freqs, part=part)
    rms = np.sqrt(np.mean(mag ** 2, axis=0)).astype(np.float32)
    contour = compute_melody_contour(mag, freqs, rms, part=part, num_bins=96)

    del y, abs_y, zxx, mag
    gc.collect()
    return chroma_norm, rms, duration_sec, active_duration_sec, raw_duration_sec, contour, sr


def build_ref_json_from_audio(audio_path: Path, out_json_path: Path, part: str = "both"):
    chroma_norm, rms, duration_sec, active_duration_sec, raw_duration_sec, contour, sr = extract_features(
        str(audio_path), part=part
    )
    out_data = {
        "sr": sr,
        "hop_length": HOP_LENGTH,
        "duration_sec": round(duration_sec, 2),
        "active_duration_sec": round(active_duration_sec or duration_sec, 2),
        "raw_duration_sec": round(raw_duration_sec, 2),
        "num_frames": int(chroma_norm.shape[1]),
        "chroma": np.round(chroma_norm, 3).tolist(),
        "rms": np.round(rms, 3).tolist(),
        "contour": contour,
    }
    out_json_path.write_text(
        json.dumps(out_data, ensure_ascii=False), encoding="utf-8"
    )
    del chroma_norm, rms
    gc.collect()
    return out_data


def extract_sheet_tracks(pdf_path: Path):
    """
    楽譜PDFのベクター描画（五線・符頭）を解析して
    右手（高音部譜表）と左手（低音部譜表）の音符データを抽出する。
    """
    right_notes = []
    left_notes = []
    page_count = 0

    try:
        doc = fitz.open(str(pdf_path))
        page_count = len(doc)
        total_steps = 96

        for page_idx in range(page_count):
            page = doc[page_idx]
            drawings = page.get_drawings()
            h_lines = []
            note_heads = []

            for d in drawings:
                rect = d.get("rect")
                if not rect:
                    continue
                w = rect.width
                h = rect.height
                if w > 80 and h <= 2.5:
                    h_lines.append(round((rect.y0 + rect.y1) * 0.5, 1))
                elif 3.0 <= w <= 14.0 and 2.5 <= h <= 11.0 and 0.6 <= (w / max(0.1, h)) <= 2.4:
                    note_heads.append(((rect.x0 + rect.x1) * 0.5, (rect.y0 + rect.y1) * 0.5))

            if not h_lines:
                continue

            h_lines_sorted = sorted(set(h_lines))
            staves = []
            cur_group = [h_lines_sorted[0]]
            for y_val in h_lines_sorted[1:]:
                if y_val - cur_group[-1] <= 14.0:
                    cur_group.append(y_val)
                else:
                    if len(cur_group) >= 4:
                        staves.append((min(cur_group), max(cur_group)))
                    cur_group = [y_val]
            if len(cur_group) >= 4:
                staves.append((min(cur_group), max(cur_group)))

            if not staves:
                continue

            systems = []
            i = 0
            while i < len(staves):
                if i + 1 < len(staves) and (staves[i + 1][0] - staves[i][1]) < 95.0:
                    systems.append((staves[i], staves[i + 1]))
                    i += 2
                else:
                    systems.append((staves[i], None))
                    i += 1

            page_width = max(1.0, page.rect.width)
            for sys_idx, (top_staff, bot_staff) in enumerate(systems):
                top_mid = (top_staff[0] + top_staff[1]) * 0.5
                top_h = max(8.0, top_staff[1] - top_staff[0])
                bot_mid = ((bot_staff[0] + bot_staff[1]) * 0.5) if bot_staff else (top_staff[1] + 55.0)
                bot_h = max(8.0, (bot_staff[1] - bot_staff[0])) if bot_staff else top_h

                sys_y_min = top_staff[0] - 24.0
                sys_y_max = (bot_staff[1] + 24.0) if bot_staff else (top_staff[1] + 45.0)

                for nx, ny in note_heads:
                    if not (sys_y_min <= ny <= sys_y_max):
                        continue
                    x_norm = min(0.999, max(0.0, nx / page_width))
                    global_progress = (
                        (page_idx + (sys_idx + x_norm) / max(1, len(systems)))
                        / max(1, page_count)
                    )
                    slot = min(total_steps - 1, max(0, int(global_progress * total_steps)))

                    if bot_staff is None or abs(ny - top_mid) <= abs(ny - bot_mid):
                        rel = (top_mid - ny) / (top_h / 8.0)
                        midi = int(np.clip(round(71 + rel * 1.75), 55, 88))
                        right_notes.append((slot, midi))
                    else:
                        rel = (bot_mid - ny) / (bot_h / 8.0)
                        midi = int(np.clip(round(50 + rel * 1.75), 36, 65))
                        left_notes.append((slot, midi))

        doc.close()
    except Exception:
        pass

    def build_slot_array(pairs, fallback_base):
        arr = [None] * 96
        by_slot = {}
        for s, m in pairs:
            by_slot.setdefault(s, []).append(m)
        for s, vals in by_slot.items():
            arr[s] = max(vals) if fallback_base >= 65 else min(vals)
        return arr

    r_arr = build_slot_array(right_notes, 72)
    l_arr = build_slot_array(left_notes, 48)
    has_vector_notes = any(x is not None for x in r_arr) or any(x is not None for x in l_arr)

    return {
        "page_count": page_count,
        "has_vector_notes": has_vector_notes,
        "right_note_count": len(right_notes),
        "left_note_count": len(left_notes),
        "right_contour": r_arr,
        "left_contour": l_arr,
    }


def build_ref_dict_from_sheet_contour(contour, page_count: int = 1):
    """楽譜音符コンター（96スロット）から採点用のクロマ特徴量辞書を作る"""
    num_frames = 96
    chroma = np.zeros((12, num_frames), dtype=np.float32)
    active_slots = 0

    for i in range(num_frames):
        m = contour[i] if i < len(contour) else None
        if m is not None:
            pc = int(m) % 12
            chroma[pc, i] = 1.0
            active_slots += 1
        else:
            prev_m = next((contour[j] for j in range(i - 1, -1, -1) if contour[j] is not None), None)
            if prev_m is not None:
                chroma[int(prev_m) % 12, i] = 0.25

    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    chroma_norm = chroma / norms
    estimated_sec = max(15.0, float(max(1, page_count)) * 30.0)
    active_sec = max(5.0, estimated_sec * (active_slots / float(num_frames))) if active_slots > 0 else estimated_sec

    return {
        "sr": TARGET_SR,
        "hop_length": HOP_LENGTH,
        "duration_sec": round(estimated_sec, 2),
        "active_duration_sec": round(active_sec, 2),
        "raw_duration_sec": round(estimated_sec, 2),
        "num_frames": num_frames,
        "chroma": np.round(chroma_norm, 3).tolist(),
        "rms": [0.5] * num_frames,
        "contour": contour,
        "from_sheet_only": True,
    }


def make_song_id(stem: str) -> str:
    slug = re.sub(r"[^a-z0-9ぁ-んァ-ヶ一-龠]+", "_", stem.lower()).strip("_")[:24]
    return f"repo_{slug or 'song'}"


def detect_vol(text: str) -> str:
    m = re.search(r"(\[(?:Vol\.?\s*\d+|第?\s*\d+\s*巻)\])", text, re.IGNORECASE)
    return m.group(1) if m else ""


def strip_vol_prefix(text: str) -> str:
    return re.sub(r"^\[(?:Vol\.?\s*\d+|第?\s*\d+\s*巻)\]\s*", "", text, flags=re.IGNORECASE).strip()


def normalize_match_key(text: str) -> str:
    s = strip_vol_prefix(text).lower()
    s = s.replace("騎士", "騎手")
    return re.sub(r"[^a-z0-9ぁ-んァ-ヶ一-龠]+", "", s)


def discover_repo_sheets():
    """リポジトリ直下および sheets/ / references/ 内の楽譜ファイル（PDF/画像）を探す"""
    search_dirs = [SHEETS_DIR, BASE_DIR, REF_DIR]
    sheets = []
    seen = set()
    for folder in search_dirs:
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir(), key=lambda x: x.name.lower()):
            if not p.is_file() or p.suffix.lower() not in SHEET_EXTS:
                continue
            rel = str(p.relative_to(BASE_DIR))
            if rel in seen:
                continue
            seen.add(rel)
            stem = p.stem.strip()
            sheets.append({
                "stem": stem,
                "clean_stem": strip_vol_prefix(stem),
                "norm_key": normalize_match_key(stem),
                "song_id": make_song_id(stem),
                "filename": p.name,
                "path": p,
            })
    return sheets


def match_sheet_for_song(song_id: str, stem: str = ""):
    sheets = discover_repo_sheets()
    if not sheets:
        return None
    for s in sheets:
        if s["song_id"] == song_id:
            return s

    target_norm = normalize_match_key(stem)
    if target_norm:
        for s in sheets:
            if s["norm_key"] == target_norm:
                return s
        for s in sheets:
            if s["norm_key"] and (s["norm_key"] in target_norm or target_norm in s["norm_key"]):
                return s

    tokens = [
        t for t in re.findall(r"[a-z0-9]+|[ぁ-んァ-ヶ一-龠]{2,}", strip_vol_prefix(stem).lower())
        if t not in {"op", "no", "第", "章", "より"}
    ]
    if tokens:
        best = None
        best_score = 0
        for s in sheets:
            s_lower = s["clean_stem"].lower()
            score = sum(1 for tok in tokens if tok in s_lower)
            if score > best_score:
                best_score = score
                best = s
        if best and best_score >= 2:
            return best

    return None


def discover_repo_audio_songs():
    """リポジトリ直下および references/ 内の音声＋楽譜ファイルから曲一覧を返す（音源なし・楽譜のみも対応）"""
    search_dirs = [REF_DIR, BASE_DIR]
    seen_stems = set()
    songs = []

    for folder in search_dirs:
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir(), key=lambda x: x.name.lower()):
            if not p.is_file():
                continue
            if p.suffix.lower() not in AUDIO_EXTS:
                continue
            if folder == REF_DIR and re.search(r"_(right|left|both)$", p.stem.lower()):
                continue
            stem = p.stem.strip()
            key = normalize_match_key(stem) or stem.lower()
            if key in seen_stems:
                continue
            seen_stems.add(key)

            vol = detect_vol(stem) or "[Vol.3]"
            has_prefix = bool(
                re.match(r"^\[(?:Vol\.?\s*\d+|第?\s*\d+\s*巻)\]", stem, re.IGNORECASE)
            )
            title = stem if has_prefix else f"{vol} {stem}"
            song_id = make_song_id(stem)
            matched_sheet = match_sheet_for_song(song_id, stem)

            songs.append({
                "id": song_id,
                "title": title,
                "vol": vol,
                "audio_file": str(p.relative_to(BASE_DIR)),
                "has_audio": True,
                "sheet_file": matched_sheet["filename"] if matched_sheet else "",
            })

    for sh in discover_repo_sheets():
        key = sh["norm_key"] or sh["stem"].lower()
        if key in seen_stems:
            continue
        seen_stems.add(key)
        vol = detect_vol(sh["stem"]) or "[Vol.3]"
        has_prefix = bool(
            re.match(r"^\[(?:Vol\.?\s*\d+|第?\s*\d+\s*巻)\]", sh["stem"], re.IGNORECASE)
        )
        title = sh["stem"] if has_prefix else f"{vol} {sh['stem']}"
        songs.append({
            "id": sh["song_id"],
            "title": title,
            "vol": vol,
            "audio_file": "",
            "has_audio": False,
            "sheet_file": sh["filename"],
        })

    return songs


def find_audio_for_song_id(song_id: str, part: str = "both"):
    if not song_id:
        return None

    if part in {"right", "left"}:
        for ext in AUDIO_EXTS:
            p = REF_DIR / f"{song_id}_{part}{ext}"
            if p.exists():
                return p

    both_candidate = REF_DIR / f"{song_id}_both"
    for ext in AUDIO_EXTS:
        p = Path(f"{both_candidate}{ext}")
        if p.exists():
            return p

    for ext in AUDIO_EXTS:
        for p in REF_DIR.glob(f"{song_id}_*{ext}"):
            if p.is_file() and not re.search(r"_(right|left)$", p.stem.lower()):
                return p

    songs = discover_repo_audio_songs()
    for s in songs:
        if s["id"] == song_id and s.get("audio_file"):
            candidate = BASE_DIR / s["audio_file"]
            if candidate.exists():
                return candidate

    target_lower = song_id.lower()
    for s in songs:
        if s["id"].lower() == target_lower and s.get("audio_file"):
            candidate = BASE_DIR / s["audio_file"]
            if candidate.exists():
                return candidate

    return None


def guess_audio_mimetype(path: Path) -> str:
    ext = path.suffix.lower()
    mapping = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
    }
    if ext in mapping:
        return mapping[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def simple_alignment_similarity(ref_chroma: np.ndarray, user_chroma: np.ndarray, user_rms: np.ndarray):
    n_ref = max(1, ref_chroma.shape[1])
    n_usr = max(1, user_chroma.shape[1])
    steps = min(max(n_ref, n_usr), 800)

    ref_idx = np.clip(np.round(np.linspace(0, n_ref - 1, steps)).astype(int), 0, n_ref - 1)
    usr_idx = np.clip(np.round(np.linspace(0, n_usr - 1, steps)).astype(int), 0, n_usr - 1)

    r_sub = ref_chroma[:, ref_idx]
    u_sub = user_chroma[:, usr_idx]
    rms_sub = user_rms[np.clip(usr_idx, 0, max(0, len(user_rms) - 1))] if len(user_rms) > 0 else np.ones(steps)

    thresh = float(np.percentile(rms_sub, 25)) if rms_sub.size > 0 else 0.0
    active = rms_sub >= max(1e-6, thresh)
    dots = np.sum(r_sub * u_sub, axis=0)
    if np.any(active):
        avg_sim = float(np.mean(np.clip(dots[active], 0.0, 1.0)))
    else:
        avg_sim = float(np.mean(np.clip(dots, 0.0, 1.0)))

    r_energy = np.linalg.norm(ref_chroma, axis=0)
    u_energy = np.linalg.norm(user_chroma, axis=0)
    r_pos = float(np.argmax(r_energy)) / max(1, n_ref - 1) if r_energy.size > 0 else 0.5
    u_pos = float(np.argmax(u_energy)) / max(1, n_usr - 1) if u_energy.size > 0 else 0.5
    len_diff = abs(n_ref - n_usr) / max(1, max(n_ref, n_usr))
    rhythm_err = min(1.0, abs(r_pos - u_pos) * 0.6 + len_diff * 0.4)
    return avg_sim, rhythm_err


def evaluate_performance_from_data(ref_data: dict, user_audio_path: str, part: str, expected_total_sec: float = 0.0):
    ref_chroma = np.array(ref_data["chroma"], dtype=np.float32)
    ref_active_dur = max(1.0, float(ref_data.get("active_duration_sec") or ref_data["duration_sec"]))
    ref_raw_dur = max(ref_active_dur, float(ref_data.get("raw_duration_sec") or ref_active_dur))
    target_song_sec = max(expected_total_sec, ref_raw_dur * 0.92, ref_active_dur)
    hop_length = int(ref_data.get("hop_length", HOP_LENGTH))

    user_chroma, user_rms, user_duration, user_active_dur, user_raw_dur, user_contour, _ = extract_features(
        user_audio_path, hop_length=hop_length, part=part
    )

    effective_played_sec = user_active_dur if user_active_dur > 0 else user_duration
    length_ratio = min(1.0, effective_played_sec / max(1.0, target_song_sec * 0.88))

    if user_rms.size > 4:
        rms_peak = float(np.max(user_rms))
        active_frames = np.where(user_rms > max(1e-5, rms_peak * 0.08))[0]
        if active_frames.size > 0:
            active_span_ratio = float(active_frames[-1] - active_frames[0] + 1) / float(user_rms.size)
            sound_density = float(active_frames.size) / float(user_rms.size)
        else:
            active_span_ratio = 0.0
            sound_density = 0.0
    else:
        active_span_ratio = 0.0
        sound_density = 0.0

    completion_ratio = min(1.0, length_ratio * (0.75 + 0.25 * min(1.0, active_span_ratio * 1.15)))
    if sound_density < 0.12:
        completion_ratio *= 0.4
    completion_score = max(0, min(20, round(20 * completion_ratio)))

    coverage_factor = min(1.0, 0.45 + 0.55 * length_ratio)

    avg_sim, rhythm_err = simple_alignment_similarity(ref_chroma, user_chroma, user_rms)
    raw_pitch = 50 * ((avg_sim - 0.12) / (0.75 - 0.12))
    pitch_score = max(0, min(50, round(raw_pitch * coverage_factor)))

    raw_rhythm = 30 * (1.0 - rhythm_err * 1.4)
    rhythm_score = max(0, min(30, round(raw_rhythm * coverage_factor)))

    total_score = pitch_score + rhythm_score + completion_score

    if total_score >= 95 and completion_score >= 18:
        rank, stars = "SS", 5
    elif total_score >= 85:
        rank, stars = "S", 4
    elif total_score >= 70:
        rank, stars = "A", 3
    elif total_score >= 50:
        rank, stars = "B", 2
    else:
        rank, stars = "C", 1

    part_label = {"right": "みぎて", "left": "ひだりて", "both": "りょうて"}.get(
        part, "りょうて"
    )
    comments = [
        f"【{part_label}れんしゅう】"
        + (
            "おとが とっても きれいだったよ！"
            if pitch_score >= 35
            else "ちがう おとや ゆびづかいを ゆっくり かくにんしてみよう！"
        ),
        (
            "リズムが バッチリ そろっていたね！"
            if rhythm_score >= 20
            else "とちゅうで 止まったり 速くなったりしないように ひいてみよう！"
        ),
        (
            "さいごまで よく がんばったね！"
            if completion_score >= 18
            else f"とちゅうまで じょうずに ひけたよ！（えんそう時間 約{int(round(effective_played_sec))}びょう / 目安 {int(round(target_song_sec))}びょう）次は さいごまで ちょうせん！"
        ),
    ]

    del ref_chroma, user_chroma, user_rms
    gc.collect()

    return {
        "total_score": total_score,
        "rank": rank,
        "stars": stars,
        "scores": {
            "pitch_50": pitch_score,
            "rhythm_30": rhythm_score,
            "completion_20": completion_score,
        },
        "user_contour": user_contour,
        "comments": comments,
    }


def evaluate_performance(ref_json_path: Path, user_audio_path: str, part: str, expected_total_sec: float = 0.0):
    with open(ref_json_path, encoding="utf-8") as f:
        ref_data = json.load(f)
    try:
        return evaluate_performance_from_data(ref_data, user_audio_path, part, expected_total_sec=expected_total_sec)
    finally:
        del ref_data


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/songs", methods=["GET"])
def api_songs():
    return jsonify({
        "songs": discover_repo_audio_songs(),
        "sheets": [
            {
                "song_id": s["song_id"],
                "filename": s["filename"],
                "clean_stem": s["clean_stem"],
                "norm_key": s["norm_key"],
            }
            for s in discover_repo_sheets()
        ],
    })


@app.route("/api/sheet_file", methods=["GET"])
def api_sheet_file():
    """リポジトリ内の楽譜PDF/画像をブラウザ表示用に返す"""
    song_id = request.args.get("song_id", "")
    title = request.args.get("title", "")
    matched = match_sheet_for_song(song_id, title)
    if not matched or not matched["path"].exists():
        return jsonify({"error": "楽譜ファイルが見つかりません"}), 404
    guessed, _ = mimetypes.guess_type(str(matched["path"]))
    return send_file(
        matched["path"],
        mimetype=guessed or "application/pdf",
        as_attachment=False,
    )


@app.route("/api/sheet_analysis", methods=["GET"])
def api_sheet_analysis():
    """
    楽譜PDF（およびあればお手本音声）から、右手・左手・両手の音程ガイドバーデータ（96分割）を返す
    """
    song_id = request.args.get("song_id", "")
    title = request.args.get("title", "")
    part = request.args.get("part", "both")

    matched = match_sheet_for_song(song_id, title)
    sheet_info = {
        "has_sheet": False,
        "filename": "",
        "page_count": 0,
        "has_vector_notes": False,
        "right_note_count": 0,
        "left_note_count": 0,
        "right_contour": [None] * 96,
        "left_contour": [None] * 96,
    }

    if matched and matched["path"].exists():
        sheet_info["has_sheet"] = True
        sheet_info["filename"] = matched["filename"]
        if matched["path"].suffix.lower() == ".pdf":
            extracted = extract_sheet_tracks(matched["path"])
            sheet_info.update(extracted)

    audio_contour = [None] * 96
    duration_sec = 0.0
    ref_json = REF_DIR / f"{song_id}_{part}.json"
    if not ref_json.exists():
        src_audio = find_audio_for_song_id(song_id, part=part)
        if src_audio is not None:
            try:
                build_ref_json_from_audio(src_audio, ref_json, part=part)
            except Exception:
                pass

    if ref_json.exists():
        try:
            data = json.loads(ref_json.read_text(encoding="utf-8"))
            audio_contour = data.get("contour") or [None] * 96
            duration_sec = float(data.get("raw_duration_sec") or data.get("duration_sec") or 0.0)
        except Exception:
            pass

    if part == "right":
        guide_contour = sheet_info["right_contour"] if sheet_info["has_vector_notes"] else audio_contour
    elif part == "left":
        guide_contour = sheet_info["left_contour"] if sheet_info["has_vector_notes"] else audio_contour
    else:
        guide_contour = audio_contour if any(x is not None for x in audio_contour) else sheet_info["right_contour"]

    if duration_sec <= 0 and sheet_info["page_count"] > 0:
        duration_sec = float(sheet_info["page_count"]) * 30.0

    return jsonify({
        "song_id": song_id,
        "part": part,
        "duration_sec": duration_sec,
        "sheet": sheet_info,
        "guide_contour": guide_contour,
    })


@app.route("/api/ref_audio", methods=["GET"])
def api_ref_audio():
    """選択中の曲・パート（みぎて／ひだりて／りょうて）のお手本音声ファイルを再生用に返す"""
    song_id = request.args.get("song_id", "")
    part = request.args.get("part", "both")
    if part not in {"right", "left", "both"}:
        part = "both"

    audio_path = find_audio_for_song_id(song_id, part=part)
    if audio_path is None or not audio_path.exists():
        return jsonify({"error": "お手本音声なし（楽譜のみモード）"}), 404

    has_dedicated_part_file = re.search(r"_(right|left)$", audio_path.stem.lower()) is not None
    playable_path = audio_path if has_dedicated_part_file else build_part_preview_audio(audio_path, part)

    return send_file(
        playable_path,
        mimetype=guess_audio_mimetype(playable_path),
        conditional=True,
    )


@app.route("/api/score", methods=["POST"])
def api_score():
    if "audio" not in request.files:
        return jsonify({"error": "音声ファイルが送られていません"}), 400

    audio_file = request.files["audio"]
    song_id = request.form.get("song_id", "sample1")
    title = request.form.get("title", "")
    part = request.form.get("part", "both")
    try:
        expected_sec = float(request.form.get("expected_sec", "0") or 0)
    except ValueError:
        expected_sec = 0.0

    suffix = Path(audio_file.filename or "upload.wav").suffix or ".wav"
    fd, tmp_input = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        audio_file.save(tmp_input)

        ref_path = REF_DIR / f"{song_id}_{part}.json"
        if ref_path.exists():
            result = evaluate_performance(ref_path, tmp_input, part, expected_total_sec=expected_sec)
            return jsonify(result)

        src_audio = find_audio_for_song_id(song_id, part=part)
        if src_audio is not None:
            build_ref_json_from_audio(src_audio, ref_path, part=part)
            result = evaluate_performance(ref_path, tmp_input, part, expected_total_sec=expected_sec)
            return jsonify(result)

        alt_json = REF_DIR / f"{song_id}_both.json"
        if alt_json.exists():
            result = evaluate_performance(alt_json, tmp_input, part, expected_total_sec=expected_sec)
            return jsonify(result)

        matched_sheet = match_sheet_for_song(song_id, title)
        if matched_sheet and matched_sheet["path"].exists() and matched_sheet["path"].suffix.lower() == ".pdf":
            extracted = extract_sheet_tracks(matched_sheet["path"])
            if part == "right":
                contour = extracted["right_contour"]
            elif part == "left":
                contour = extracted["left_contour"]
            else:
                contour = [
                    r if r is not None else l
                    for r, l in zip(extracted["right_contour"], extracted["left_contour"])
                ]
            sheet_ref_data = build_ref_dict_from_sheet_contour(
                contour, page_count=max(1, extracted["page_count"])
            )
            result = evaluate_performance_from_data(
                sheet_ref_data, tmp_input, part, expected_total_sec=expected_sec
            )
            return jsonify(result)

        fallback = REF_DIR / "sample1_both.json"
        if fallback.exists():
            result = evaluate_performance(fallback, tmp_input, part, expected_total_sec=expected_sec)
            return jsonify(result)

        return jsonify({"error": "お手本データ・楽譜データが見つかりません"}), 404
    except Exception as e:
        return jsonify({"error": f"解析エラー: {str(e)}"}), 500
    finally:
        if os.path.exists(tmp_input):
            os.remove(tmp_input)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
