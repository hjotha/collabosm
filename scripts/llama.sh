#!/usr/bin/env bash
# Install and launch the selected llama.cpp runtime.

llama_upstream_install() {
  local runtime="$1" tag="$LLAMA_UPSTREAM_TAG" asset archive staging
  local release="https://github.com/ggml-org/llama.cpp/releases/download/$tag"
  if [ ! -f "$runtime/.installed" ]; then
    staging=$(mktemp -d "${runtime}.XXXXXX") || return 1
    for asset in "llama-$tag-bin-ubuntu-cuda-12.8-x64.tar.gz" "cudart-llama-$tag-bin-ubuntu-cuda-12.8-x64.tar.gz"; do
      archive="$staging/$asset"
      if ! curl -fsSL --retry 2 --connect-timeout 20 -o "$archive" "$release/$asset" ||
         ! tar -xzf "$archive" -C "$staging"; then
        rm -rf -- "$staging"
        return 1
      fi
      rm -f -- "$archive"
    done
    touch "$staging/.installed" && mv -T "$staging" "$runtime" || return 1
  fi
}

# bootstrap.sh and serve.sh are separate processes. The release unpacks cudart
# and cuBLAS together, in a sibling of the directory containing llama-server.
llama_library_path() {
  local bin="$1" libs cudart lib
  libs=$(dirname -- "$bin") || return 1
  if [ -n "${LLAMA_UPSTREAM_TAG:-}" ]; then
    cudart=$(find "$2" -maxdepth 4 -name libcudart.so.12 -print -quit) || return 1
    if [ -z "$cudart" ]; then
      echo "[llama] missing libcudart.so.12 under $2" >&2
      return 1
    fi
    cudart=${cudart%/*}
    for lib in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
      [ -r "$cudart/$lib" ] || { echo "[llama] missing $cudart/$lib" >&2; return 1; }
    done
    libs="$libs:$cudart"
  fi
  export LD_LIBRARY_PATH="$libs:/usr/local/cuda/lib64:/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

# The optional MTP draft (--model-draft/-md) is a separate GGUF: it is not in the
# target's repo, so it gets its own URL/SHA and lives beside the target's shards.
llama_mtp_path() {
  local file="${LLAMA_MTP_FILE:-}"
  if [ -z "$file" ]; then
    file="${LLAMA_MTP_URL:-}"
    file="${file%%\?*}"
    file="${file##*/}"
  fi
  case "$file" in
    /*) printf '%s\n' "$file" ;;
    *) printf '%s\n' "$MODEL_DIR/$file" ;;
  esac
}

llama_mtp_download() {
  [ -n "${LLAMA_MTP_URL:-}" ] || return 0
  local dest part sha
  dest=$(llama_mtp_path)
  sha="${LLAMA_MTP_SHA256:-}"
  if [ -f "$dest" ]; then
    if [ -z "$sha" ]; then
      echo "[llama] MTP sidecar present (no sha256 to verify): $dest"
      return 0
    fi
    if printf '%s  %s\n' "$sha" "$dest" | sha256sum -c --status -; then
      echo "[llama] MTP sidecar verified: $dest"
      return 0
    fi
    echo "[llama] MTP sidecar sha256 mismatch; downloading again: $dest" >&2
  fi
  mkdir -p "$(dirname -- "$dest")" || return 1
  part="$dest.part"
  rm -f "$part"
  echo "[llama] downloading MTP sidecar -> $dest"
  if ! curl -fL --retry 3 --retry-delay 2 --connect-timeout 30 -o "$part" "$LLAMA_MTP_URL"; then
    rm -f "$part"
    return 1
  fi
  if [ -n "$sha" ] && ! printf '%s  %s\n' "$sha" "$part" | sha256sum -c --status -; then
    echo "[llama] ERROR: MTP sidecar sha256 mismatch after download" >&2
    rm -f "$part"
    return 1
  fi
  [ -n "$sha" ] || echo "[llama] WARNING: LLAMA_MTP_SHA256 is empty; sidecar not verified" >&2
  mv -f "$part" "$dest"
}

llama_install() {
  local base=/content/collabosm-llama bin runtime deps
  mkdir -p "$base/llama" "$base/slot-cache" "$MODEL_DIR" || return 1
  status "stage=runtime"
  runtime="$base/llama"
  if [ -n "${LLAMA_UPSTREAM_TAG:-}" ]; then
    runtime="$base/upstream-$LLAMA_UPSTREAM_TAG"
    llama_upstream_install "$runtime" || return 1
  fi
  bin=$(find "$runtime" -maxdepth 4 -type f -name llama-server -print -quit)
  if [ -z "$bin" ]; then
    [ -z "${LLAMA_UPSTREAM_TAG:-}" ] || return 1
    if [ ! -f /content/beellama.zip ] && ls /content/beellama.zip.part* >/dev/null 2>&1; then
      cat /content/beellama.zip.part* > /content/beellama.zip && rm -f /content/beellama.zip.part*
    fi
    if [ ! -f /content/beellama.zip ] && [ -n "${BEELLAMA_ZIP_URL:-}" ]; then
      curl -fL --retry 2 -o /content/beellama.zip "$BEELLAMA_ZIP_URL" || return 1
    fi
    if [ -f /content/beellama.zip ]; then
      if command -v unzip >/dev/null 2>&1; then
        unzip -q -o /content/beellama.zip -d "$base/llama" || return 1
      else
        python3 - "$base/llama" <<'PY' || return 1
import os, stat, sys, zipfile
dest = sys.argv[1]
with zipfile.ZipFile("/content/beellama.zip") as zf:
    for info in zf.infolist():
        target = os.path.join(dest, info.filename)
        if stat.S_ISLNK(info.external_attr >> 16):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if os.path.lexists(target):
                os.unlink(target)
            os.symlink(zf.read(info).decode(), target)
        else:
            zf.extract(info, dest)
PY
      fi
      bin=$(find "$base/llama" -maxdepth 4 -type f -name llama-server -print -quit)
      [ -n "$bin" ] && chmod +x "$bin" || return 1
    else
      echo "ERROR: /content/beellama.zip not found" >&2
      return 1
    fi
  fi
  llama_library_path "$bin" "$runtime" || return 1
  if ! deps=$(ldd "$bin" "$(dirname "$bin")/libggml-cuda.so" 2>&1) || [[ "$deps" == *"not found"* ]]; then
    printf '%s\n' "$deps" >&2
    return 1
  fi
  if [ -n "${LLAMA_MTP_URL:-}" ]; then
    # -md points at a local file, so this is needed even when the target streams
    # from HF straight to VRAM below.
    status "stage=weights"
    llama_mtp_download || return 1
  fi
  if [ "${LLAMA_EXL3_DIR:-0}" = "1" ]; then
    if [ "${LLAMA_STREAM_VRAM:-0}" = "1" ]; then
      echo "[llama] direct EXL3 HF->VRAM streaming enabled (--hf-stream-vram); skipping pre-download to disk"
      return 0
    fi
    local want="${MODEL_REPO}@${MODEL_REVISION}"
    if [ -f "$MODEL_DIR/config.json" ] && [ "$(cat "$MODEL_DIR/.collabosm-revision" 2>/dev/null)" = "$want" ]; then
      echo "[llama] EXL3 weights already present: $want in $MODEL_DIR"
      return 0
    fi
    status "stage=weights"
    mkdir -p "$MODEL_DIR" || return 1
    HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0} python3 - <<'SNAP' || return 1
import importlib.util, os
if importlib.util.find_spec("hf_transfer") is not None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id=os.environ["MODEL_REPO"],
    revision=os.environ.get("MODEL_REVISION") or None,
    local_dir=os.environ["MODEL_DIR"],
    max_workers=8,
    ignore_patterns=["*cal_trace*", "*vision_*"],
)
print("[llama] EXL3 snapshot at", p, flush=True)
SNAP
    [ -f "$MODEL_DIR/config.json" ] || { echo "ERROR: missing $MODEL_DIR/config.json after EXL3 download" >&2; return 1; }
    printf '%s\n' "$want" > "$MODEL_DIR/.collabosm-revision"
    return 0
  fi
  if [ "${LLAMA_STREAM_VRAM:-1}" = "1" ]; then
    echo "[llama] direct HF->VRAM streaming enabled (--hf-stream-vram); skipping pre-download to disk"
    return 0
  fi
  status "stage=weights"
  python - <<'PY' || return 1
import concurrent.futures, os, sys, urllib.request
from huggingface_hub import hf_hub_download, hf_hub_url

repo = os.environ["MODEL_REPO"]
rev = os.environ["MODEL_REVISION"]
files = [os.environ["LLAMA_FILE"]] + os.environ.get("LLAMA_EXTRA_FILES", "").split()
dest_dir = os.environ["MODEL_DIR"]

def parallel_download(fname) -> bool:
    dest = os.path.join(dest_dir, fname)
    os.makedirs(os.path.dirname(dest) or dest_dir, exist_ok=True)
    url = hf_hub_url(repo_id=repo, revision=rev, filename=fname)
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as r:
        final_url = r.geturl()
        size = int(r.headers.get("Content-Length", "0") or 0)
        accept_ranges = r.headers.get("Accept-Ranges", "").lower()
    if size <= 0 or "bytes" not in accept_ranges:
        return False
    if os.path.isfile(dest) and os.path.getsize(dest) == size:
        return True
    part = dest + ".part"
    with open(part, "wb") as fh:
        fh.truncate(size)
    workers = 8
    chunk = (size + workers - 1) // workers
    def fetch(idx: int):
        start = idx * chunk
        end = min(size - 1, start + chunk - 1)
        if start > end:
            return
        rreq = urllib.request.Request(final_url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(rreq, timeout=120) as resp:
            if resp.status != 206:
                raise RuntimeError(f"expected 206, got {resp.status}")
            with open(part, "r+b") as out:
                out.seek(start)
                while True:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(fetch, range(workers)))
    os.replace(part, dest)
    return True

if os.environ.get("LLAMA_UPSTREAM_TAG") or os.environ.get("LLAMA_SHARD"):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        downloads = [
            pool.submit(hf_hub_download, repo_id=repo, revision=rev, filename=fname, local_dir=dest_dir)
            for fname in files
        ]
        for download in downloads:
            print("[llama] cached", download.result(), flush=True)
    sys.exit(0)

for fname in files:
    try:
        if not parallel_download(fname):
            raise RuntimeError("range unsupported")
    except Exception as e:
        print(f"[llama] parallel download fallback ({e}), using hf_hub_download", flush=True)
        hf_hub_download(repo_id=repo, revision=rev, filename=fname, local_dir=dest_dir)
PY
}

llama_write_ini() {
  local ini=/content/collabosm-llama/t4-production.ini key value model_path
  # Keep hand-run serve.sh and older VM environments on the catalog's defaults.
  while IFS='=' read -r key value; do
    [[ -n "${!key:-}" ]] || printf -v "$key" '%s' "$value"
  done < "$(dirname -- "${BASH_SOURCE[0]}")/llama-defaults.env" || return 1
  model_path="$MODEL_DIR/$LLAMA_FILE"
  [ "${LLAMA_EXL3_DIR:-0}" = "1" ] && model_path="$MODEL_DIR"
  cat > "$ini" <<EOF
; CollabOSM beellama preset (local KV tiers, no remote-attn)
version = 1

[*]
load-mode = ${LLAMA_LOAD_MODE:-none}
lazy-mode = ${LLAMA_LAZY_MODE:-auto}
parallel = 1
device = CUDA0
flash-attn = on
fit = ${LLAMA_FIT:-off}
fit-target = ${LLAMA_FIT_TARGET:-1024}
ctx-checkpoints = 1
metrics = true
slots = true
cache-prompt = true
context-shift = false
gpu-layers = ${LLAMA_GPU_LAYERS:-99}
n-cpu-moe = ${LLAMA_N_CPU_MOE:-0}
moe-cache-mib = ${LLAMA_MOE_CACHE_MIB:-0}
vram-reserve-mib = ${LLAMA_VRAM_RESERVE_MIB:-1536}
cache-type-k = $LLAMA_KV_TYPE
cache-type-v = $LLAMA_KV_TYPE
spec-draft-type-k = ${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}
spec-draft-type-v = ${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}
cache-ram = ${LLAMA_CACHE_RAM:-8192}
slot-save-auto = true
slot-save-max-count = ${LLAMA_SLOT_SAVE_MAX_COUNT:-64}
slot-save-max-mb = ${LLAMA_SLOT_SAVE_MAX_MB:-81920}
slot-save-path = /content/collabosm-llama/slot-cache/
temp = 1.0
top-p = 0.95
top-k = 20
min-p = 0.05
reasoning-effort = $LLAMA_REASONING_EFFORT

kvarn-window-chunk = 4096
cuda-graph-recovery-headroom-mb = 18
ovf-packed-view = true
ovf-cont-kv = true
ovf-tail-local-cuda = true
ovf-qwht-cuda = true
vk-get-rows-q4-0-f16vec = false
slot-save-split-prefix = true
native-snapshot-auto-save = true
native-snapshot-auto-restore = true
adaptive-direct-pure-disk-restore = true

[$MODEL_ID]
model = $model_path
alias = ${LLAMA_ALIASES:-$MODEL_ID,qwen-3.8-27b,Qwen3.8-27B}
batch-size = $LLAMA_BATCH
ubatch-size = $LLAMA_UBATCH
load-on-startup = true
no-warmup = true
slot-save-auto = true
slot-save-block = 256
reasoning-effort = $LLAMA_REASONING_EFFORT

spec-type = ${LLAMA_SPEC_TYPE:-draft-mtp}
spec-dm-controller = off
spec-draft-p-min = $LLAMA_MTP_P_MIN
spec-draft-p-min-s = $LLAMA_MTP_P_MIN
spec-draft-p-min-m = $LLAMA_MTP_P_MIN

; Tier S
ctx-size-s = $TIER_S_CTX
mtp-s-max-tokens = $TIER_S_CTX
batch-size-s = $LLAMA_BATCH
ubatch-size-s = $LLAMA_UBATCH
cache-type-k-s = $LLAMA_KV_TYPE
cache-type-v-s = $LLAMA_KV_TYPE
spec-draft-type-k-s = ${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}
spec-draft-type-v-s = ${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}
spec-draft-n-max-s = $LLAMA_MTP_DRAFT

; Tier M
ctx-size-m = $TIER_M_CTX
mtp-m-max-tokens = $TIER_M_CTX
batch-size-m = $LLAMA_BATCH
ubatch-size-m = $LLAMA_UBATCH
cache-type-k-m = $LLAMA_KV_TYPE
cache-type-v-m = $LLAMA_KV_TYPE
spec-draft-type-k-m = ${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}
spec-draft-type-v-m = ${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}
spec-draft-n-max-m = $LLAMA_MTP_DRAFT

; Tier L
ctx-size-l = $LLAMA_CONTEXT
batch-size-l = $LLAMA_BATCH
ubatch-size-l = $LLAMA_UBATCH
cache-type-k-l = $LLAMA_KV_TYPE
cache-type-v-l = $LLAMA_KV_TYPE
spec-draft-type-k-l = ${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}
spec-draft-type-v-l = ${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}
spec-draft-n-max-l = $LLAMA_MTP_DRAFT_L

ctx-size-xl = 0
ctx-size-xxl = 0
ctx-size-xxxl = 0
EOF
}

llama_start() {
  local bin model_url model_path mtp_path=""
  local -a draft_args=()
  if [ -n "${LLAMA_UPSTREAM_TAG:-}" ] || [ -n "${LLAMA_SHARD:-}" ]; then
    llama_single_profile_start
    return
  fi
  bin=$(find /content/collabosm-llama/llama -maxdepth 4 -type f -name llama-server -print -quit)
  [ -n "$bin" ] || return 1
  if [ "${LLAMA_EXL3_DIR:-0}" = "1" ]; then
    model_path="$MODEL_DIR"
    if [ "${LLAMA_STREAM_VRAM:-0}" != "1" ] && [ ! -f "$MODEL_DIR/config.json" ]; then
      return 1
    fi
  else
    model_path="$MODEL_DIR/$LLAMA_FILE"
    if [ "${LLAMA_STREAM_VRAM:-1}" != "1" ] && [ ! -f "$model_path" ]; then
      return 1
    fi
  fi
  if [ -n "${LLAMA_MTP_URL:-}" ]; then
    mtp_path=$(llama_mtp_path)
    if [ ! -f "$mtp_path" ]; then
      echo "[llama] ERROR: MTP sidecar missing: $mtp_path" >&2
      return 1
    fi
    draft_args=(--model-draft "$mtp_path" --spec-draft-n-max "${LLAMA_MTP_DRAFT:-0}")
  fi
  llama_library_path "$bin" || return 1
  llama_write_ini || return 1
  LLAMA_PROC='collabosm-llama/llama.*/llama-server'
  local stream_args=()
  if [ "${LLAMA_EXL3_DIR:-0}" = "1" ]; then
    if [ "${LLAMA_STREAM_VRAM:-0}" = "1" ]; then
      stream_args=(
        --hf-repo "${MODEL_REPO}"
        --hf-stream-vram
        --hf-download-threads "${LLAMA_HF_THREADS:-16}"
        --hf-stream-chunk-mb "${LLAMA_HF_CHUNK_MB:-8}"
        --hf-stream-disk-mode "${LLAMA_HF_DISK_MODE:-background}"
      )
      if [ -n "${MODEL_REVISION:-}" ]; then
        stream_args+=(--hf-branch "${MODEL_REVISION}")
      fi
    fi
  else
    if [ "${LLAMA_STREAM_VRAM:-1}" = "1" ] && [ ! -f "$model_path" ]; then
      model_url="https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION:-main}/${LLAMA_FILE}"
      stream_args=(
        --model-url "$model_url"
        --hf-stream-vram
        --hf-download-threads "${LLAMA_HF_THREADS:-16}"
        --hf-stream-chunk-mb "${LLAMA_HF_CHUNK_MB:-8}"
        --hf-stream-disk-mode "${LLAMA_HF_DISK_MODE:-background}"
      )
    fi
  fi
  nohup "$bin" \
    --model "$model_path" \
    "${stream_args[@]}" \
    "${draft_args[@]}" \
    --alias "${LLAMA_ALIASES:-$MODEL_ID,qwen-3.8-27b,Qwen3.8-27B}" \
    --batch-size "$LLAMA_BATCH" \
    --ubatch-size "$LLAMA_UBATCH" \
    --load-mode "${LLAMA_LOAD_MODE:-none}" \
    --lazy-mode "${LLAMA_LAZY_MODE:-auto}" \
    --parallel 1 \
    --device CUDA0 \
    --flash-attn on \
    --fit off \
    --ctx-checkpoints 1 \
    --metrics \
    --slots \
    --cache-prompt \
    --no-context-shift \
    --gpu-layers "${LLAMA_GPU_LAYERS:-99}" \
    --cache-type-k "$LLAMA_KV_TYPE" \
    --cache-type-v "$LLAMA_KV_TYPE" \
    --spec-draft-type-k "${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}" \
    --spec-draft-type-v "${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}" \
    --cache-ram "${LLAMA_CACHE_RAM:-8192}" \
    --slot-save-auto \
    --slot-save-max-count "${LLAMA_SLOT_SAVE_MAX_COUNT:-64}" \
    --slot-save-max-mb "${LLAMA_SLOT_SAVE_MAX_MB:-81920}" \
    --slot-save-path /content/collabosm-llama/slot-cache/ \
    --slot-save-block 256 \
    --slot-save-split-prefix \
    --native-snapshot-auto-save \
    --native-snapshot-auto-restore \
    --adaptive-direct-pure-disk-restore \
    --temp 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.05 \
    --reasoning-effort "$LLAMA_REASONING_EFFORT" \
    --kvarn-window-chunk 4096 \
    --cuda-graph-recovery-headroom-mb 18 \
    --ovf-packed-view \
    --ovf-cont-kv \
    --ovf-tail-local-cuda \
    --ovf-qwht-cuda \
    --no-vk-get-rows-q4-0-f16vec \
    --no-warmup \
    --spec-type "${LLAMA_SPEC_TYPE:-draft-mtp}" \
    --spec-dm-controller off \
    --spec-draft-p-min "$LLAMA_MTP_P_MIN" \
    --spec-draft-p-min-s "$LLAMA_MTP_P_MIN" \
    --spec-draft-p-min-m "$LLAMA_MTP_P_MIN" \
    --ctx-size-s "$TIER_S_CTX" \
    --mtp-s-max-tokens "$TIER_S_CTX" \
    --batch-size-s "$LLAMA_BATCH" \
    --ubatch-size-s "$LLAMA_UBATCH" \
    --cache-type-k-s "$LLAMA_KV_TYPE" \
    --cache-type-v-s "$LLAMA_KV_TYPE" \
    --spec-draft-type-k-s "${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}" \
    --spec-draft-type-v-s "${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}" \
    --spec-draft-n-max-s "$LLAMA_MTP_DRAFT" \
    --ctx-size-m "$TIER_M_CTX" \
    --mtp-m-max-tokens "$TIER_M_CTX" \
    --batch-size-m "$LLAMA_BATCH" \
    --ubatch-size-m "$LLAMA_UBATCH" \
    --cache-type-k-m "$LLAMA_KV_TYPE" \
    --cache-type-v-m "$LLAMA_KV_TYPE" \
    --spec-draft-type-k-m "${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}" \
    --spec-draft-type-v-m "${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}" \
    --spec-draft-n-max-m "$LLAMA_MTP_DRAFT" \
    --ctx-size-l "$LLAMA_CONTEXT" \
    --batch-size-l "$LLAMA_BATCH" \
    --ubatch-size-l "$LLAMA_UBATCH" \
    --cache-type-k-l "$LLAMA_KV_TYPE" \
    --cache-type-v-l "$LLAMA_KV_TYPE" \
    --spec-draft-type-k-l "${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}" \
    --spec-draft-type-v-l "${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}" \
    --spec-draft-n-max-l "$LLAMA_MTP_DRAFT_L" \
    --ctx-size-xl 0 \
    --ctx-size-xxl 0 \
    --ctx-size-xxxl 0 \
    --host 127.0.0.1 \
    --port "$PORT" \
    --api-key-file "$KEY_FILE" > "$LOG" 2>&1 < /dev/null &
}

llama_single_profile_start() {
  local bin model_path="$MODEL_DIR/$LLAMA_FILE" runtime=/content/collabosm-llama/llama second
  local -a args=() launcher=()
  LLAMA_PROC='collabosm-llama/llama.*/llama-server'
  if [ -n "${LLAMA_UPSTREAM_TAG:-}" ]; then
    runtime="/content/collabosm-llama/upstream-$LLAMA_UPSTREAM_TAG"
    LLAMA_PROC='collabosm-llama/upstream-.*/llama-server'
  fi
  bin=$(find "$runtime" -maxdepth 4 -type f -name llama-server -print -quit)
  [ -n "$bin" ] || return 1
  if [ -n "${LLAMA_UPSTREAM_TAG:-}" ]; then
    [ -f "$model_path" ] || return 1
    if [ -n "${LLAMA_SHARD:-}" ]; then
      [ -f "$MODEL_DIR/$LLAMA_SHARD" ] || return 1
      args+=(--shard "$MODEL_DIR/$LLAMA_SHARD")
    fi
  else
    # BeeLlama numbers both parts locally. Older installs kept the second
    # under ngram/ and linked it, while streaming writes the numbered pair.
    [[ "$model_path" == *-00001-of-00002.gguf ]] || return 1
    second="${model_path%-00001-of-00002.gguf}-00002-of-00002.gguf"
    if [ ! -f "$second" ] && [ -f "$MODEL_DIR/$LLAMA_SHARD" ]; then
      ln -srT -- "$MODEL_DIR/$LLAMA_SHARD" "$second" || return 1
    fi
    if [ ! -f "$model_path" ] || [ ! -f "$second" ]; then
      [ "${LLAMA_STREAM_VRAM:-0}" = "1" ] || return 1
      launcher=(python3 "$(dirname -- "${BASH_SOURCE[0]}")/llama_split.py")
      args+=(--hf-stream-vram --hf-download-threads "${LLAMA_HF_THREADS:-16}"
        --hf-stream-chunk-mb "${LLAMA_HF_CHUNK_MB:-8}" --hf-stream-disk-mode "${LLAMA_HF_DISK_MODE:-background}")
    fi
    args+=(--kvarn-window-chunk 4096 --reasoning-preserve)
  fi
  if [ "${LLAMA_MTP_DRAFT:-0}" -gt 0 ]; then
    args+=(--spec-type draft-mtp --spec-draft-n-max "$LLAMA_MTP_DRAFT"
      --spec-draft-p-min "$LLAMA_MTP_P_MIN"
      --spec-draft-type-k "${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}"
      --spec-draft-type-v "${LLAMA_SPEC_KV_TYPE:-$LLAMA_KV_TYPE}")
  fi
  # Qwen4 thinking defaults. Pi can override them per request when thinking is off.
  if [ -n "${LLAMA_TEMPERATURE:-}" ]; then
    args+=(--temp "$LLAMA_TEMPERATURE" --top-p "$LLAMA_TOP_P" --top-k "$LLAMA_TOP_K"
      --min-p "$LLAMA_MIN_P" --presence-penalty "$LLAMA_PRESENCE_PENALTY"
      --repeat-penalty "$LLAMA_REPEAT_PENALTY")
  fi
  llama_library_path "$bin" "$runtime" || return 1
  nohup "${launcher[@]}" "$bin" --model "$model_path" "${args[@]}" --alias "$MODEL_ID" \
    --ctx-size "$LLAMA_CONTEXT" --parallel 1 --fit off --flash-attn on \
    --device CUDA0 --gpu-layers 99 --cache-type-k "$LLAMA_KV_TYPE" --cache-type-v "$LLAMA_KV_TYPE" \
    --batch-size "$LLAMA_BATCH" --ubatch-size "$LLAMA_UBATCH" --cache-ram 0 \
    --jinja --reasoning-effort "$LLAMA_REASONING_EFFORT" --no-context-shift --metrics \
    --host 127.0.0.1 --port "$PORT" --api-key-file "$KEY_FILE" > "$LOG" 2>&1 < /dev/null &
}
