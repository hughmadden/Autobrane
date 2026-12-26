# Flare Backend & Remote macOS Studio Integration

> **Full Overview, Diagrams & `TinyERC3` Live Demo Report:** See [`docs/FLARE_AUTOBRANE_TINYERC3_REPORT.md`](FLARE_AUTOBRANE_TINYERC3_REPORT.md) for a human-readable walkthrough of Autobrane's 3-tier observability and testing capabilities, NVIDIA Hyperflare zero-restart weight hot-reloading, the `TinyERC3` live demo, and end-to-end cluster setup.

Autobrane supports delegating inference, calibrated zero-token decisions, hot-loaded PEFT LoRA overlays, mechanistic interpretability probes, and live `ITAP`/`ITOK` activation taps to a remote or co-located **Flare** inference server (`flare_deepseek_v4` / `flare` backend family).

This enables a **0 B local VRAM** `autobrane-serve` sidecar deployment (even on CPU-only hosts) paired with either a local Linux desktop or a native **macOS Autobrane Studio** client streaming live taps over HTTP.

---

## 1. Lean Flare-Only Build (`autobrane-serve`)

When `autobrane-serve` is co-located with Flare and does not host local single-GPU checkpoints, disable local model engines for a fast, minimal build:

```bash
cmake -S . -B build-flare -G Ninja \
  -DENABLE_FLARE=ON \
  -DENABLE_MUSE=OFF \
  -DENABLE_NEMOCHONK=OFF \
  -DENABLE_QWEN4=OFF \
  -DENABLE_DEEPSEEK=OFF \
  -DENABLE_INKLING=OFF \
  -DENABLE_BRAID=OFF \
  -DENABLE_CASCADE=OFF \
  -DENABLE_SIDECAR=OFF
cmake --build build-flare --target autobrane-serve
```

When compiled with `ENABLE_FLARE=ON` and all local CUDA engines disabled (the lean build above), `autobrane-serve` automatically skips local CUDA initialization and guarantees **0 B local VRAM** even on a GPU host running Flare.

When running a **mixed build** (with local CUDA engines also enabled) on a co-located GPU host, launch with `CUDA_VISIBLE_DEVICES=""` (or `AUTOBRANE_DISABLE_LOCAL_GPU=1`) so `autobrane-serve` never initializes a local CUDA context on Flare's GPUs.

---

## 2. Configuration

Configure the Flare endpoint either via environment variables or inside `~/.config/autobrane/config.yaml`:

> **Admin loopback requirement:** Flare restricts `/admin/*` endpoints (`/admin/observatory/*`, `/admin/loras`, `/admin/steering`, `/admin/lexotomy`) to loopback clients (`127.0.0.1` / `::1`). Run `autobrane-serve` as a co-located sidecar on the Flare host (`flare_admin_url: http://127.0.0.1:8000`) or forward the admin port over an SSH tunnel (for example, `ssh -N -L 8000:127.0.0.1:8000 <flare-host>`).

### Environment Variables
- `AUTOBRANE_FLARE_URL`: Base URL for OpenAI-compatible inference (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), e.g. `http://127.0.0.1:8000`.
- `AUTOBRANE_FLARE_ADMIN_URL`: Optional separate admin/observatory base URL for `/admin/observatory/*`, `/admin/loras`, `/admin/steering`, `/admin/lexotomy` (defaults to `AUTOBRANE_FLARE_URL`; must reach Flare via loopback or an `ssh -L` tunnel).
- `FLARE_API_KEY` (or custom env var name set via `AUTOBRANE_FLARE_API_KEY_ENV` / `extra.flare_api_key_env`): Optional serving Bearer token sent on `/v1/*` requests (and used as a fallback on `/admin/*` when `FLARE_ADMIN_API_KEY` is unset). API keys are never written to `config.yaml`.
- `FLARE_ADMIN_API_KEY` (or custom env var name set via `AUTOBRANE_FLARE_ADMIN_API_KEY_ENV` / `extra.flare_admin_api_key_env`): Optional separate admin Bearer token for split `--api-key-file` / `--admin-api-key-file` Flare servers. Sent strictly on `/admin/*` requests against `flare_admin_url` and never leaked onto `/v1/*` requests.
- `AUTOBRANE_DISABLE_LOCAL_GPU=1` (or `CUDA_VISIBLE_DEVICES=""`): Force `0 B` local VRAM / skip local CUDA probing in mixed builds.

### Profile `config.yaml` Example
```yaml
models:
  - id: deepseek
    family: flare_deepseek_v4
    display_name: DeepSeek-V4.1
    model_id: deepseek-v4.1-flash
    extra:
      flare_url: http://127.0.0.1:8000
      flare_admin_url: http://127.0.0.1:8000
      flare_api_key_env: FLARE_API_KEY
      flare_admin_api_key_env: FLARE_ADMIN_API_KEY
      flare_lora_slot: "0"
```

Start `autobrane-serve` (using `CUDA_VISIBLE_DEVICES=""` on mixed builds to guarantee 0 B local VRAM):
```bash
CUDA_VISIBLE_DEVICES="" AUTOBRANE_FLARE_URL=http://127.0.0.1:8000 \
  ./build-flare/apps/serve/autobrane-serve --port 8010 --load deepseek
```

---

## 3. Supported Capabilities

`FlareBackend` implements the full `ModelBackend` + `LoraExtension` contract against Flare:

| Feature | Autobrane API | Flare Endpoint |
|---|---|---|
| Streaming generation (thinking + content + usage) | `/v1/chat/completions`, `/v1/completions` | `POST /v1/chat/completions`, `POST /v1/completions` (`stream: true`) |
| Zero-token calibrated decisions & Auto-Think | `/v1/decisions`, `/v1/auto_think` | `POST /admin/observatory/decisions` |
| Sequence NLL | `eval_nll` | `POST /admin/observatory/nll` |
| Residual extraction & Autobrane/Xenobrane packs | `/v1/autobrane/extract` | `POST /admin/observatory/extract` (framed FP32 binary) |
| Logit Lens & direct `lm_head` projection | `/v1/lens/logit` | `POST /admin/observatory/extract` + `POST /admin/observatory/project_logits` |
| Jacobian Lens (LayerSpectrum, TokenCausal, ConceptLogit, R/S-Lens) | `/v1/lens/jacobian` | `POST /admin/observatory/patched_forward` + CPU Jacobi / cuSOLVER SVD |
| Interchange patching & Causal Lens | `/v1/causal/*` | `POST /admin/observatory/patched_forward` |
| SelfIE / Patchscopes verbalization | `/v1/autobrane/decode_peak` | `POST /admin/observatory/patchscope` |
| Dynamic 4-stream steering & Sculpt Locks | `/v1/steering`, `/v1/autobrane/sculpt_locks` | `POST /admin/steering` |
| Sparse logit biasing (Lexotomy) | `/v1/lexotomy` | `POST /admin/lexotomy` |
| Branch steering (`sustained` / `impulse`) | `branch_steer` | `POST /admin/observatory/branch_steer` |
| Hot-loaded PEFT LoRA slots & live scale | `/v1/lora`, `/v1/lora/load`, `/v1/lora/scale`, `/v1/lora/unload` | `GET/POST /admin/loras`, `PATCH/DELETE /admin/loras/{name}` |
| Zero-tax live `ITAP`/`ITOK` oscilloscope stream | `GET /v1/taps/stream?fps=30` | `GET /admin/observatory/taps/stream` |
| Remote Autobrane pack & Xenobrane bundle fetch | `GET /v1/autobrane/pack?model=<id>`, `GET /v1/xenobrane/bundle?id=<id>` | Served directly from `autobrane-serve` data dir & cached locally by Studio |

### Zero-Tax Live Tap Relay
`FlareBackend` only connects to Flare's `/admin/observatory/taps/stream` while at least one Studio `/v1/taps/stream` subscriber (or local `AF_UNIX` listener during generation) is active. When the last viewer disconnects, `autobrane-serve` immediately closes the upstream stream so Flare disables `obs_tap_enable` and restores zero-overhead production serving.

### Overlay-Aware PMI Calibration Cache
Any successful LoRA load/scale/unload, steering update, sculpt-lock change, or lexotomy update automatically invalidates `PmiNullCache`, and `/v1/decisions` / `/v1/autobrane/last_run` tag responses with `active_lora` (`loaded`, `name`, `scale`).

---

## 4. Building & Running Autobrane Studio on macOS

### Prerequisites
```bash
brew install qt
```

### Build `.app` Bundle (and Optional `.dmg`)
```bash
./studio/bin/build-macos.sh          # builds studio/build/Autobrane.app
./studio/bin/build-macos.sh --dmg    # also bundles Qt frameworks & creates DMG
```

### Connect to a Remote Server

> **Security note:** `autobrane-serve` binds `127.0.0.1:8010` by default and does not enforce HTTP authentication, yet it proxies Flare's loopback `/admin/*` overlay/observatory controls and streams global `ITAP`/`ITOK` taps. On untrusted or shared networks, keep `autobrane-serve` bound to `127.0.0.1` and forward port `8010` over SSH:
>
> ```bash
> ssh -N -L 8010:127.0.0.1:8010 <flare-host>
> ./studio/build/Autobrane.app/Contents/MacOS/Autobrane --api-url http://127.0.0.1:8010
> ```
>
> On an isolated private LAN where you explicitly bind `--host 0.0.0.0`, connect directly with:
>
> ```bash
> ./studio/build/Autobrane.app/Contents/MacOS/Autobrane --api-url http://<host>:8010
> ```

On macOS (and on Linux whenever `--api-url` points to a non-loopback host), Studio automatically streams live `ITAP`/`ITOK` activation packets over HTTP from `GET /v1/taps/stream?fps=30` with automatic reconnect backoff (`1s -> 2s -> 5s`), uses native Cocoa open/save file dialogs, and scopes the workspace UI to the capabilities actually exposed by the server:
- **Model & Flight Studio scoping:** Only models compiled/configured on the connected server appear in the top bar and Flight Studio prompt selector. When a single model is served, Tab 1 opens directly on **Flight Studio** (prompt bar, `Run flight`, 3D/Map/Layers cortical stack, live Output deck, and `Sculpt & port pins`) while hiding multi-model-only views (`Build & atlas`, `Models` compare, `Diff A−B` / `Delta A−X`, `Side-by-side` cards) and rendering flights immediately from the locally cached per-model pack.
- **Remote Flare controls:** Local single-GPU controls (`Model setup`, `Runtime Configure`, `Unload`/`Free VRAM`, `Start unloaded`/`Auto-load`, `L1/L2` cache gauges, `Merge` LoRA mode, `Space` when no space pack is staged, `R-S lens` when no R/S pack is staged, and empty `Hermes watcher` panels) are hidden automatically so every visible button maps to a working Flare capability.
