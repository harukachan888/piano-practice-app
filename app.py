import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from flask import Flask, jsonify, render_template, request
import librosa
import numpy as np

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
REF_DIR = BASE_DIR / "references"
REF_DIR.mkdir(exist_ok=True)

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
MAX_ANALYZE_SEC = 90.0
DEFAULT_HOP_LENGTH = 1024


def convert_to_wav_if_needed(input_path: str) -> str:
    """ffmpegが使える場合、モノラル・16kHzの軽量WAVに変換する"""
    if shutil.which("ffmpeg") is None:
        return input_path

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
        "16000",
        "-t",
        str(MAX_ANALYZE_SEC),
        tmp_wav,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode == 0 and os.path.exists(tmp_wav):
        return tmp_wav
    return input_path


def extract_features(audio_path: str, hop_length: int = DEFAULT_HOP_LENGTH):
    converted_path = convert_to_wav_if_needed(audio_path)
    try:
        y, sr = librosa.load(
            converted_path,
            sr=16000,
            mono=True,
            duration=MAX_ANALYZE_SEC,
        )
        if y.size == 0:
            raise ValueError("音声データが空でした")

        y_trimmed, _ = librosa.effects.trim(y, top_db=30)
        if y_trimmed.size == 0:
            y_trimmed = y

        peak = float(np.max(np.abs(y_trimmed)))
        if peak > 0:
            y_trimmed = y_trimmed / peak

        chroma = librosa.feature.chroma_stft(
            y=y_trimmed, sr=sr, hop_length=hop_length, n_fft=2048
        ).astype(np.float32)
        norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
        chroma_norm = chroma / norms

        rms = librosa.feature.rms(
            y=y_trimmed, hop_length=hop_length, frame_length=2048
        )[0].astype(np.float32)
        duration_sec = float(librosa.get_duration(y=y_trimmed, sr=sr))

        del y, y_trimmed, chroma
        gc.collect()
        return chroma_norm, rms, duration_sec, sr
    finally:
        if converted_path != audio_path and os.path.exists(converted_path):
            os.remove(converted_path)


def build_ref_json_from_audio(audio_path: Path, out_json_path: Path):
    chroma_norm, rms, duration_sec, sr = extract_features(str(audio_path))
    out_data = {
        "sr": sr,
        "hop_length": DEFAULT_HOP_LENGTH,
        "duration_sec": round(duration_sec, 2),
        "num_frames": int(chroma_norm.shape[1]),
        "chroma": np.round(chroma_norm, 4).tolist(),
        "rms": np.round(rms, 4).tolist(),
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
            songs.append({
                "id": make_song_id(stem),
                "title": title,
                "vol": vol,
                "audio_file": str(p.relative_to(BASE_DIR)),
            })
    return songs


def find_audio_for_song_id(song_id: str):
    for s in discover_repo_audio_songs():
        if s["id"] == song_id:
            candidate = BASE_DIR / s["audio_file"]
            if candidate.exists():
                return candidate
    return None


def evaluate_performance(ref_json_path: Path, user_audio_path: str, part: str):
    with open(ref_json_path, encoding="utf-8") as f:
        ref_data = json.load(f)

    ref_chroma = np.array(ref_data["chroma"], dtype=np.float32)
    ref_duration = max(1.0, float(ref_data["duration_sec"]))
    hop_length = int(ref_data.get("hop_length", DEFAULT_HOP_LENGTH))
    del ref_data

    user_chroma, user_rms, user_duration, _ = extract_features(
        user_audio_path, hop_length=hop_length
    )

    completion_ratio = min(1.0, user_duration / max(0.1, ref_duration * 0.80))
    completion_score = round(20 * completion_ratio)

    _, wp = librosa.sequence.dtw(
        X=ref_chroma, Y=user_chroma, metric="cosine", backtrack=True
    )

    sims = []
    rms_threshold = float(np.percentile(user_rms, 20)) if len(user_rms) > 0 else 0.0
    for r_idx, u_idx in wp:
        if u_idx < len(user_rms) and user_rms[u_idx] > max(0.01, rms_threshold):
            r_vec = ref_chroma[:, r_idx]
            u_vec = user_chroma[:, u_idx]
            sim = float(np.dot(r_vec, u_vec))
            sims.append(max(0.0, min(1.0, sim)))

    avg_sim = float(np.mean(sims)) if sims else 0.0
    pitch_score = max(0, min(50, round(50 * ((avg_sim - 0.50) / (0.85 - 0.50)))))

    wp_arr = np.array(wp)
    ref_progress = wp_arr[:, 0] / max(1, ref_chroma.shape[1] - 1)
    user_progress = wp_arr[:, 1] / max(1, user_chroma.shape[1] - 1)
    warp_std = float(np.std(ref_progress - user_progress))
    rhythm_score = max(0, min(30, round(30 * (1.0 - warp_std * 3.0))))

    total_score = pitch_score + rhythm_score + completion_score

    if total_score >= 90:
        rank, stars = "S", 3
    elif total_score >= 75:
        rank, stars = "A", 2
    elif total_score >= 60:
        rank, stars = "B", 1
    else:
        rank, stars = "C", 0

    part_label = {"right": "みぎて", "left": "ひだりて", "both": "りょうて"}.get(
        part, "りょうて"
    )
    comments = [
        f"【{part_label}れんしゅう】"
        + (
            "おとが とっても きれいだったよ！"
            if pitch_score >= 38
            else "ちがう おとや ゆびづかいを ゆっくり かくにんしてみよう！"
        ),
        (
            "リズムが バッチリ そろっていたね！"
            if rhythm_score >= 22
            else (
                "とちゅうで 止まったり 速くなったりしないように ひいてみよう！"
            )
        ),
        (
            "さいごまで よく がんばったね！"
            if completion_score >= 18
            else "とちゅうまで じょうずに ひけたよ！次は さいごまで ちょうせん！"
        ),
    ]

    del ref_chroma, user_chroma, user_rms, wp, wp_arr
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
    return jsonify({"songs": discover_repo_audio_songs()})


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
            src_audio = find_audio_for_song_id(song_id)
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
    """Web画面からお手本音源をアップロードしてJSON登録するエンドポイント"""
    if "audio" not in request.files:
        return jsonify({"error": "音声ファイルが送られていません"}), 400

    audio_file = request.files["audio"]
    song_id = request.form.get("song_id", "sample1")
    part = request.form.get("part", "both")

    suffix = Path(audio_file.filename or "ref.wav").suffix or ".wav"
    fd, tmp_input = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        audio_file.save(tmp_input)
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
