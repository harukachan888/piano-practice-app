import gc
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from flask import Flask, jsonify, render_template, request, send_file
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
REF_DIR = BASE_DIR / "references"
SHEETS_DIR = BASE_DIR / "sheets"
REF_DIR.mkdir(exist_ok=True)
SHEETS_DIR.mkdir(exist_ok=True)

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
SHEET_EXTS = {".pdf", ".png", ".jpg", ".jpeg"}
MAX_ANALYZE_SEC = 60.0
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


def compute_chroma_12(mag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """STFT振幅スペクトルから12音階（C〜B）のクロマ特徴量を作る"""
    chroma = np.zeros((12, mag.shape[1]), dtype=np.float32)
    valid = (freqs >= 65.41) & (freqs <= 4186.01)
    if not np.any(valid):
        return chroma
    f_valid = freqs[valid]
    m_valid = np.sqrt(np.maximum(mag[valid], 0.0))
    midi = 69.0 + 12.0 * np.log2(f_valid / 440.0)
    pitch_class = np.mod(np.round(midi).astype(int), 12)
    for pc in range(12):
        mask = pitch_class == pc
        if np.any(mask):
            chroma[pc] = np.sum(m_valid[mask], axis=0)
    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    return chroma / norms


def extract_features(audio_path: str, hop_length: int = HOP_LENGTH):
    y, sr = load_audio_mono(audio_path)
    if y.size == 0:
        raise ValueError("音声データが空でした")

    abs_y = np.abs(y)
    peak = float(np.max(abs_y))
    if peak > 1e-6:
        y = y / peak
        abs_y = np.abs(y)
        active = np.where(abs_y > 0.02)[0]
        if active.size > 0:
            start = max(0, int(active[0]) - int(0.2 * sr))
            end = min(y.size, int(active[-1]) + int(0.2 * sr))
            if end > start:
                y = y[start:end]

    duration_sec = float(y.size) / max(1, sr)
    noverlap = max(0, N_FFT - hop_length)
    freqs, _, zxx = stft(
        y, fs=sr, nperseg=N_FFT, noverlap=noverlap, boundary=None
    )
    mag = np.abs(zxx).astype(np.float32)
    chroma_norm = compute_chroma_12(mag, freqs)
    rms = np.sqrt(np.mean(mag ** 2, axis=0)).astype(np.float32)

    del y, abs_y, zxx, mag
    gc.collect()
    return chroma_norm, rms, duration_sec, sr


def build_ref_json_from_audio(audio_path: Path, out_json_path: Path):
    chroma_norm, rms, duration_sec, sr = extract_features(str(audio_path))
    out_data = {
        "sr": sr,
        "hop_length": HOP_LENGTH,
        "duration_sec": round(duration_sec, 2),
        "num_frames": int(chroma_norm.shape[1]),
        "chroma": np.round(chroma_norm, 3).tolist(),
        "rms": np.round(rms, 3).tolist(),
    }
    out_json_path.write_text(
        json.dumps(out_data, ensure_ascii=False), encoding="utf-8"
    )
    del chroma_norm, rms
    gc.collect()
    return out_data


def make_song_id(stem: str) -> str:
    slug = re.sub(r"[^a-z0-9ぁ-んァ-ヶ一-龠]+", "_", stem.lower()).strip("_")[:24]
    return f"repo_{slug or 'song'}"


def detect_vol(text: str) -> str:
    m = re.search(r"(\[(?:Vol\.?\s*\d+|第?\s*\d+\s*巻)\])", text, re.IGNORECASE)
    return m.group(1) if m else ""


def strip_vol_prefix(text: str) -> str:
    return re.sub(r"^\[(?:Vol\.?\s*\d+|第?\s*\d+\s*巻)\]\s*", "", text, flags=re.IGNORECASE).strip()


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
    clean_target = strip_vol_prefix(stem).lower()
    if clean_target:
        for s in sheets:
            if s["clean_stem"].lower() == clean_target:
                return s
    return None


def discover_repo_audio_songs():
    """リポジトリ直下および references/ 内の音声ファイルを曲一覧として返す"""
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
            key = stem.lower()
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
                "sheet_file": matched_sheet["filename"] if matched_sheet else "",
            })
    return songs


def find_audio_for_song_id(song_id: str, part: str = "both"):
    if not song_id:
        return None

    candidates = [
        REF_DIR / f"{song_id}_{part}",
        REF_DIR / f"{song_id}_both",
    ]
    for base_candidate in candidates:
        for ext in AUDIO_EXTS:
            p = Path(f"{base_candidate}{ext}")
            if p.exists():
                return p

    for ext in AUDIO_EXTS:
        for p in REF_DIR.glob(f"{song_id}_*{ext}"):
            if p.is_file():
                return p

    songs = discover_repo_audio_songs()
    for s in songs:
        if s["id"] == song_id:
            candidate = BASE_DIR / s["audio_file"]
            if candidate.exists():
                return candidate

    target_lower = song_id.lower()
    for s in songs:
        if s["id"].lower() == target_lower:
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


def evaluate_performance(ref_json_path: Path, user_audio_path: str, part: str):
    with open(ref_json_path, encoding="utf-8") as f:
        ref_data = json.load(f)

    ref_chroma = np.array(ref_data["chroma"], dtype=np.float32)
    ref_duration = max(1.0, float(ref_data["duration_sec"]))
    hop_length = int(ref_data.get("hop_length", HOP_LENGTH))
    del ref_data

    user_chroma, user_rms, user_duration, _ = extract_features(
        user_audio_path, hop_length=hop_length
    )

    completion_ratio = min(1.0, user_duration / max(0.1, ref_duration * 0.80))
    completion_score = round(20 * completion_ratio)

    avg_sim, rhythm_err = simple_alignment_similarity(ref_chroma, user_chroma, user_rms)
    pitch_score = max(0, min(50, round(50 * ((avg_sim - 0.12) / (0.75 - 0.12)))))
    rhythm_score = max(0, min(30, round(30 * (1.0 - rhythm_err * 1.4))))

    total_score = pitch_score + rhythm_score + completion_score

    # SS〜C の5段階評価
    if total_score >= 95:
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
            else (
                "とちゅうで 止まったり 速くなったりしないように ひいてみよう！"
            )
        ),
        (
            "さいごまで よく がんばったね！"
            if completion_score >= 16
            else "とちゅうまで じょうずに ひけたよ！次は さいごまで ちょうせん！"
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
        "comments": comments,
    }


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


@app.route("/api/ref_audio", methods=["GET"])
def api_ref_audio():
    """選択中の曲・パートのお手本音声ファイルを再生用に返す"""
    song_id = request.args.get("song_id", "")
    part = request.args.get("part", "both")
    audio_path = find_audio_for_song_id(song_id, part=part)
    if audio_path is None or not audio_path.exists():
        return jsonify({"error": "お手本音声が見つかりません"}), 404
    return send_file(
        audio_path,
        mimetype=guess_audio_mimetype(audio_path),
        conditional=True,
    )


@app.route("/api/score", methods=["POST"])
def api_score():
    if "audio" not in request.files:
        return jsonify({"error": "音声ファイルが送られていません"}), 400

    audio_file = request.files["audio"]
    song_id = request.form.get("song_id", "sample1")
    part = request.form.get("part", "both")

    ref_path = REF_DIR / f"{song_id}_{part}.json"
    if not ref_path.exists():
        alt_json = REF_DIR / f"{song_id}_both.json"
        if alt_json.exists():
            ref_path = alt_json
        else:
            src_audio = find_audio_for_song_id(song_id, part=part)
            if src_audio is not None:
                build_ref_json_from_audio(src_audio, ref_path)
            else:
                fallback = REF_DIR / "sample1_both.json"
                if fallback.exists():
                    ref_path = fallback
                else:
                    return (
                        jsonify({
                            "error": (
                                f"お手本データ ({ref_path.name})"
                                " が見つかりません。先に登録してください。"
                            )
                        }),
                        404,
                    )

    suffix = Path(audio_file.filename or "upload.wav").suffix or ".wav"
    fd, tmp_input = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        audio_file.save(tmp_input)
        result = evaluate_performance(ref_path, tmp_input, part)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"解析エラー: {str(e)}"}), 500
    finally:
        if os.path.exists(tmp_input):
            os.remove(tmp_input)


@app.route("/api/register_ref", methods=["POST"])
def api_register_ref():
    """Web画面からお手本音源をアップロードしてJSON登録＆再生用音声保存をするエンドポイント"""
    if "audio" not in request.files:
        return jsonify({"error": "音声ファイルが送られていません"}), 400

    audio_file = request.files["audio"]
    song_id = request.form.get("song_id", "sample1")
    part = request.form.get("part", "both")

    suffix = Path(audio_file.filename or "ref.wav").suffix.lower() or ".wav"
    if suffix not in AUDIO_EXTS:
        suffix = ".wav"

    fd, tmp_input = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        audio_file.save(tmp_input)
        for old_ext in AUDIO_EXTS:
            old_audio = REF_DIR / f"{song_id}_{part}{old_ext}"
            if old_audio.exists():
                old_audio.unlink()

        saved_audio = REF_DIR / f"{song_id}_{part}{suffix}"
        shutil.copy2(tmp_input, saved_audio)

        out_path = REF_DIR / f"{song_id}_{part}.json"
        out_data = build_ref_json_from_audio(Path(tmp_input), out_path)
        return jsonify({
            "message": f"お手本を登録しました: {out_path.name}",
            "duration_sec": round(float(out_data["duration_sec"]), 1),
        })
    except Exception as e:
        return jsonify({"error": f"登録エラー: {str(e)}"}), 500
    finally:
        if os.path.exists(tmp_input):
            os.remove(tmp_input)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
