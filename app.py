import json
import os
from pathlib import Path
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


def convert_to_wav_if_needed(input_path: str) -> str:
  """ffmpegが使える場合、どんな音声形式(.m4a/.webm/.mp3等)でも確実なWAVに変換する"""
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
      "22050",
      tmp_wav,
  ]
  result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
  if result.returncode == 0 and os.path.exists(tmp_wav):
    return tmp_wav
  return input_path


def extract_features(audio_path: str, hop_length: int = 512):
  converted_path = convert_to_wav_if_needed(audio_path)
  try:
    y, sr = librosa.load(converted_path, sr=22050, mono=True)
    y_trimmed, _ = librosa.effects.trim(y, top_db=30)
    peak = np.max(np.abs(y_trimmed))
    if peak > 0:
      y_trimmed = y_trimmed / peak

    chroma = librosa.feature.chroma_cqt(
        y=y_trimmed, sr=sr, hop_length=hop_length
    )
    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    chroma_norm = chroma / norms
    rms = librosa.feature.rms(y=y_trimmed, hop_length=hop_length)[0]
    duration_sec = float(librosa.get_duration(y=y_trimmed, sr=sr))
    return chroma_norm, rms, duration_sec, sr
  finally:
    if converted_path != audio_path and os.path.exists(converted_path):
      os.remove(converted_path)


def evaluate_performance(ref_json_path: Path, user_audio_path: str, part: str):
  with open(ref_json_path, encoding="utf-8") as f:
    ref_data = json.load(f)

  ref_chroma = np.array(ref_data["chroma"], dtype=np.float32)
  ref_duration = float(ref_data["duration_sec"])
  hop_length = int(ref_data.get("hop_length", 512))

  user_chroma, user_rms, user_duration, _ = extract_features(
      user_audio_path, hop_length=hop_length
  )

  # 1. 最後まで弾けたか (20点満点)
  completion_ratio = min(1.0, user_duration / max(0.1, ref_duration * 0.80))
  completion_score = round(20 * completion_ratio)

  # 2. DTWでテンポの揺れを吸収して位置合わせ
  _, wp = librosa.sequence.dtw(
      X=ref_chroma, Y=user_chroma, metric="cosine", backtrack=True
  )

  # 3. 音程の正確さ (50点満点)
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

  # 4. リズムの安定度 (30点満点)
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


@app.route("/api/score", methods=["POST"])
def api_score():
  if "audio" not in request.files:
    return jsonify({"error": "音声ファイルが送られていません"}), 400

  audio_file = request.files["audio"]
  song_id = request.form.get("song_id", "sample1")
  part = request.form.get("part", "both")  # right / left / both

  # お手本JSONを探す（なければ sample1_both.json をフォールバックとして使用）
  ref_path = REF_DIR / f"{song_id}_{part}.json"
  if not ref_path.exists():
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
    chroma_norm, rms, duration_sec, sr = extract_features(tmp_input)
    out_data = {
        "sr": sr,
        "hop_length": 512,
        "duration_sec": duration_sec,
        "num_frames": int(chroma_norm.shape[1]),
        "chroma": chroma_norm.tolist(),
        "rms": rms.tolist(),
    }
    out_path = REF_DIR / f"{song_id}_{part}.json"
    out_path.write_text(
        json.dumps(out_data, ensure_ascii=False), encoding="utf-8"
    )
    return jsonify({
        "message": f"お手本を登録しました: {out_path.name}",
        "duration_sec": round(duration_sec, 1),
    })
  except Exception as e:
    return jsonify({"error": f"登録エラー: {str(e)}"}), 500
  finally:
    if os.path.exists(tmp_input):
      os.remove(tmp_input)


if __name__ == "__main__":
  app.run(host="0.0.0.0", port=5000, debug=True)