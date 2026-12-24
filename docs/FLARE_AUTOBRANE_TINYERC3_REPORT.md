# Glass-Box AI Lab: `Autobrane` Observability & Mechanistic Testing + Zero-Restart Hot-Reload of Weights on NVIDIA Hyperflare — Demoed Live on `TinyERC3`

**Date:** 2026-12-24 AEDT (`2026-12-23 UTC`)  
**Published HTML Report:** [turquoisebay.ai/share/flare-autobrane-spark/](https://turquoisebay.ai/share/flare-autobrane-spark/)  
**Stack Verified:** `MLTQ/Autobrane` (3-Tier Observability & Testing Suite + Native macOS/Linux Studio, **`0 B` Sidecar GPU VRAM**) · `NVIDIA Hyperflare` (**Zero-Restart Hot-Loaded LoRA/Steering/Lexotomy + On-Demand Observatory Taps**, Vision ALWAYS ON) · `JordiHugging/TinyERC3` (`65.3 MiB` Late-Layer LoRA Live Demo Subject)  
**Public Open-Source Branches:** [`hughmadden/Autobrane` (`flare-integration`)](https://github.com/hughmadden/Autobrane/tree/flare-integration) · [`hughmadden/hyperflare-inference` (`autobrane-overlays-20261223`)](https://github.com/hughmadden/hyperflare-inference/tree/autobrane-overlays-20261223) · [`hughmadden/hyperflare-recipes` (`autobrane-overlays-20261223`)](https://github.com/hughmadden/hyperflare-recipes/tree/autobrane-overlays-20261223)

> **How to Read This Report:** Written for anyone who can spin up a local LLM engine and roughly understands how Transformers work (layers, attention, hidden states, LoRAs). Every section starts with **plain-English intuition and diagrams** focused on **observability, mechanistic testing, and live weight hot-reloading** — with expandable **Delve deeper** boxes whenever you want to dive into the underlying ML math, metrics, or kernel details.

---

## 1. Headline: Observe, Test, and Hot-Swap a Live Frontier Model — Demoed on `TinyERC3`

Evaluating fine-tunes and debugging frontier models normally means working blindfolded and in slow motion: you rebuild or restart an entire multi-GPU server just to load a LoRA, then eyeball text completions and hope nothing broke underneath.

This project fuses **three open-source pieces** into a live **observability, mechanistic testing, and zero-restart weight hot-reloading lab** running **`DeepSeek-V4.1-Flash-1214` (Vision ALWAYS ON)**:

1. **[`MLTQ/Autobrane`](https://github.com/MLTQ/Autobrane) + Our `0 B` VRAM Remote Backend & Native macOS Studio Port (Observability & Testing):** Turns a multi-GPU cluster into a glass-box microscope and automated testing suite controlled from a native macOS/Linux desktop app. Watch live 3D thought trajectories across 10,000 concepts, `Alt+Click` any activation peak to ask the model what it means (**SelfIE**), run **zero-output-token calibrated rubric tests** (**Decision Lab** with Raw vs. PMI debiasing), measure difficulty calibration (**Auto-Think**), test whether unnamed **`ξ` circuits** are truly causal (**Knockout Verification**), fork counterfactual branches (**Activation-Guided Loom**), and prove layer-by-layer causality (**Logit Lens**, **Logit Race**, **Causal Swap**, **Jacobian Lens**, and **Thought Chain**).
2. **NVIDIA Hyperflare (`Flare`) + Our Zero-Restart Hot-Reload & On-Demand Observatory Mods (Live Weight Swapping):** Extends NVIDIA's compiled Rust/CUDA engine with **export-once fixed-address GPU LoRA bays** (`K=4` slots across all 40 layers and 8 projections), letting you push a new LoRA across all GPUs **mid-generation in `402 ms` with `0` dropped tokens**, scrub adapter strength (`scale 0.0 ↔ 0.5 ↔ 1.0`) in **`0.6 ms`**, apply live 4-stream steering and token biases, keep Stock/LoRA KV caches `100%` isolated even across GPU slot moves and cluster reboots, and automatically shut off GPU activation taps in **`< 1 s`** when Studio closes.
3. **[`JordiHugging/TinyERC3`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3) (`tiny-erc3-goldilocks-dpo`) — Our Live Demo Subject:** A surgical **`65.3 MiB`** LoRA modifying only **8 late layers (`30..37` of 40)** to fix both premature under-thinking and 15,000-token over-thinking spirals. Instead of guessing what `TinyERC3` changed from a handful of chats, we hot-reload it live onto a running cluster and put it directly under Autobrane's testing instruments — watching `scale = 0.0` match Stock bit-for-bit (`26/26` tokens) while `scale = 0.5 / 1.0` visibly reshapes late-layer consolidation (`L29 → L34 → Final`).

### Observability, Testing & Hot-Reload Capabilities at a Glance (Hardware-Verified)

| Pillar | What You Can See, Test, or Swap Live | Verified Result (`DeepSeek-V4.1-Flash-1214`, Vision ON) |
|---|---|---|
| **1. Zero-Restart Hot-Reload of Weights** | Push a `.safetensors` LoRA (PEFT or native `blocks.<L>`) across all GPUs mid-chat without restarting, dial `scale` smoothly (`0.0 ↔ 0.5 ↔ 1.0`), cleanly drain/unload, and keep every variant's KV cache strictly isolated — even across slot shuffles and reboots. | **`402.1 ms`** live 4-GPU `TinyERC3` push (**`0` dropped tokens**) · **`0.6 ms`** live scale scrub · **`2.1 ms`** safe drain/delete · **`26/26`** exact Stock parity at `scale=0.0` · **`0/0/0/0`** cross-alias KV leaks · **`99.9976%`** NVMe reload across `slot 0 → 1` reboot |
| **2. Real-Time Glass-Box Observability (Tier 1)** | Stream 8 depth layers (`L4, L9, L14, L19, L24, L29, L34, Final`) onto a live 3D/2D 10,000-concept map at `30 fps`, track Out-of-Brane (`OOB`) scratchpad energy, and `Alt+Click` peaks for plain-English **SelfIE** decodes. | **`0 B` local GPU VRAM** for `autobrane-serve` sidecar · `8/8` finite tap layers · SelfIE **`190.8 ms`** · `~1.3 MB/s` over SSH · **`< 1 s`** automatic tap shutoff when Studio closes |
| **3. Quantitative Testing & Calibration Suite (Tier 2)** | Run **zero-output-token** rubric classification (`Raw` vs. null-context `PMI` debiasing, auto-invalidated on any LoRA/steering swap), probe difficulty calibration (**Auto-Think**), discover & knockout-test unnamed **`ξ` circuits**, and fork counterfactual timelines in the **Loom**. | **`output_tokens = 0`**, `valid_mass = 1.00`, PMI `< 10 ms` (auto-recalibrates on overlay change) · Auto-Think `0.25/low` vs `0.76/high` (`9.5 ms`) · `ξ` Knockout **`4.15×`** causal ratio · Loom fork/prune/3D-export PASS |
| **4. Formal Causal Proof Lenses (Tier 3)** | Test *why* the model chose an answer (or why `TinyERC3` shifted it): track layer-by-layer token emergence (**Logit Lens**), audit exact residual margins (**Logit Race**), transplant subspaces (**Causal Swap** `FULL \| 256D \| OOB`), and map sensitivity (**Jacobian** + **Thought Chain**). | Logit Lens `21` layers (**`550.6 ms`**) · Logit Race **`0.0043`** exactness error · Causal Swap **`FULL 1.13` \| `256D 1.04` \| `OOB 0.87`** *(non-additive)* · Jacobian `LayerSpectrum` `σ = 3.65` · Thought Chain `5` nodes / `5` edges |
| **5. Live Intervention & Production Safety** | Pin 19-layer **Sculpt Locks**, steer with **Affect Lab** contrast directions, or override individual tokens via **Lexotomy** — while preserving Vision, tool calling, quality, and zero idle serving tax. | Sculpt **`79.1 ms`** · Affect **`SNR = 9.16`** · Lexotomy instant causal shift & clean clear · **`24/24`** Autobrane+Overlays PASS · **`56/56`** Vision+Tools PASS · **`24/24`** Quality PASS (`0` CJK/loops, `0` GPU errors) |

### Diagram 1 — The Live Observability, Testing & Weight Hot-Reload Loop

```mermaid
flowchart LR
    subgraph HotReload["1. HOT-RELOAD WEIGHTS LIVE (No Restart)"]
        H1["Push TinyERC3 (65.3 MiB, L30..37)\n402 ms across all GPUs (0 dropped streams)\nScrub scale 0.0 <-> 0.5 <-> 1.0 (0.6 ms)\nSlot-independent KV isolation (0 leaks)"]
    end

    subgraph Observe["2. OBSERVE IN REAL TIME (Tier 1)"]
        O1["3D / 2D 256D Cortical Flight (30 fps)\n8 depth layers (L4..Final) + OOB meter\nAlt+Click peak -> SelfIE decode (191 ms)"]
    end

    subgraph Test["3. TEST & PROVE CAUSALITY (Tiers 2 & 3)"]
        T1["Testing Suite (0-VRAM Sidecar)\nZero-Token PMI Decisions (auto-invalidated)\nAuto-Think Router | xi Knockout (4.15x)\nCausal Swap (FULL/256D/OOB) | Logit Race | Loom"]
    end

    subgraph Steer["4. INTERVENE & RE-TEST"]
        S1["19-Layer Sculpt Locks | Affect Lab (SNR 9.16)\nLexotomy Token Bias | Branch Steer\nClose Studio -> < 1 s auto-shutoff (0 idle tax)"]
    end

    H1 --> O1 --> T1 --> S1 --> H1
```

> **Verification Status:**  
> All `24/24` observatory/hot-reload tests, `56/56` Vision+Tools checks, `24/24` quality checks, native macOS Apple Silicon Qt `6.12.1` Studio build & unit tests (`25 passed, 0 failed, 1 skipped`, `48f573e930`+), and all **8 live macOS Retina Studio screenshots (`Section 3.1`)** are hardware-verified on **`4× NVIDIA DGX Spark (GB10, SM121 TP4)`** and embedded below.

---

## 2. Human-Readable Overview & Diagrams of All Three Projects

### 2.0 The Big Picture: How Observability, Hot-Reloading & `TinyERC3` Fit Together

Think of this stack like a **live MRI scanner and wind-tunnel lab bolted cleanly onto a running frontier model**:

- **`MLTQ/Autobrane`** is the **glass-box observatory and testing suite**: it turns raw internal hidden states into live 3D concept flights, plain-English thought translations, zero-token rubric tests, counterfactual branch trees, and formal causal proofs — controlled from a native **macOS or Linux desktop app** without taking extra GPU memory away from the model.
- **NVIDIA Hyperflare (`Flare`) + Our Hot-Reload & Observatory Mods** is the **multi-GPU serving engine underneath**: upgraded so you can snap LoRAs in and out mid-conversation, dial their strength smoothly, steer concepts or bias tokens live, keep every variant's cached memory strictly separated, and turn internal activation taps on only when you're watching.
- **`JordiHugging/TinyERC3`** is our **live demo subject**: a tiny `65.3 MiB` late-layer LoRA (`L30..37`) that calibrates reasoning depth. Hot-reloading `TinyERC3` while Autobrane is connected lets you test a real-world fine-tune mechanistically — proving exact Stock parity at `scale = 0.0`, measuring exact late-layer divergence at `0.5` and `1.0`, and checking whether it shifts decision bias or difficulty estimation.

#### Diagram 2 — How the Three Projects Work Together

```mermaid
flowchart LR
    subgraph User["Your Desktop (macOS / Linux Studio App)"]
        Studio["Autobrane Studio\nWatch 3D concept flight | Decode peaks (SelfIE)\nRun zero-token tests & causal proofs\nHot-swap LoRAs & steer live"]
    end

    subgraph Obs["Observatory & Testing Layer (0 Extra GPU VRAM)"]
        AB["Autobrane Analysis & Testing Engine\n10,000-concept 256D atlas | PMI decision calibrator\nLiving Concept Library (xi) | Counterfactual Loom\nCausal Swap | Logit Lens & Race | Jacobian"]
    end

    subgraph Serve["Live Multi-GPU Frontier Model (Vision ALWAYS ON)"]
        FL["Hyperflare + Hot-Reload & On-Demand Taps\nDeepSeek-V4.1-Flash-1214 (40 Layers)\nHot-swappable LoRA bays | Live steering & Lexotomy\nIsolated per-variant KV cache | 8-depth activation taps"]
        LORA["Hot-Reloaded LoRA: TinyERC3\n65.3 MiB surgical patch (Layers 30..37)\nLoaded live in 0.4 s | Dialed 0.0 <-> 1.0 in 0.6 ms"]
    end

    Studio <--> AB
    AB <--> FL
    LORA -. "Hot-swapped live\n(zero restart, 0 drops)" .-> FL
```

---

### Quick Interpretability, Testing & Hot-Reload Decoder Ring

If you roughly know how Transformers pass vectors from layer to layer, here is every concept and ML metric used across Autobrane and our hot-reload system, translated into plain English:

| Term / Metric | Plain-English Meaning | What to Look For When Testing |
|---|---|---|
| **Residual Stream / Hidden State (`h`)** | The model's `5,120`-number "working notebook" vector passed from Layer 0 to Layer 39 as each token is computed. Every attention and MoE block reads from and writes notes onto this stream. | Tapping `h` at 8 depths (`L4..Final`) lets you watch an answer crystallize from early grammar into final meaning. |
| **256D Concept Brane vs. Out-of-Brane (`OOB` / `h⊥`)** | Autobrane projects that `5,120`-dim notebook onto a **256D map of 10,000 human concepts** ("in-brane"). Whatever energy doesn't fit onto those 10k English labels is **Out-of-Brane (`OOB` / `h⊥`)** — raw math scratchpad, syntax, or unnamed circuits. | `mean_oob` (`0.0–1.0`; `~0.84` typical during deep reasoning) climbs during internal calculations and drops as the model lands on verbal prose. |
| **SelfIE / Patchscopes** | *"Point at a glowing spot on the map and ask the model what it means."* Injects that exact hidden vector into a short verbalization prompt so the model explains its own thought in English. | `Alt+Click` any peak on the 2D/3D map → plain-English explanation returns in **`~191 ms`**. |
| **Living Concepts (`ξ`) & Knockout Ratio** | Unnamed, recurring directions discovered inside `OOB` (`h⊥`). **Knockout Verification** erases a discovered `ξ` direction and compares how much the output shifts against erasing matched random directions. | **`causal_ratio > 2.0`** (**`4.15×`** verified here) proves `ξ` is a real functional circuit, not noise. |
| **Zero-Token Decision, `valid_mass` & PMI Debiasing** | Classifies or grades a prompt in **1 forward pass (`output_tokens = 0`)** by reading next-token probabilities. **PMI debiasing** subtracts the model's blind guess on `"N/A"` so common labels don't unfairly win. | **`valid_mass ≈ 1.00`** confirms clean rubric adherence; Raw vs. PMI exposes prior bias instantly and **auto-invalidates** whenever you hot-swap a LoRA. |
| **Causal Swap (`FULL` \| `256D` \| `OOB`)** | Correlation isn't proof. Swaps activations from Prompt A (*"capital of France"*) into Prompt B (*"capital of Japan"*) at every `(layer, token)` to test whether the answer actually flips (`1.0` = full transfer). | `FULL Δh` (`1.13`) is gold-standard activation patching. Toggling `256D BRANE` (`1.04`) vs `OOB h⊥` (`0.87`) probes subspaces, though values are **non-additive** due to layer nonlinearity/redundancy. |
| **Logit Lens & Logit Race (`exactness_error`)** | **Logit Lens** asks *"if we stopped at Layer L, what word would win?"* **Logit Race** tracks the exact additive margin between Winner vs. Runner-Up #1 and #2 layer by layer. | **`exactness_error`** (**`0.0043`** verified) confirms the linear residual ledger accounts for >99.5% of the final margin. |
| **Jacobian Lens (`σ`, `ConceptLogit`, `TokenCausal`)** | Perturbation sensitivity testing: nudges internal layers with finite differences (`±5%` norm) to measure how strongly changes amplify into downstream states or logits. | `LayerSpectrum` (`σ = 3.65`) = top singular amplification; `ConceptLogit` = unit-normalized concept-to-logit sensitivity; `TokenCausal` = fast 1-vector random token-perturbation proxy over the last `min(T, 20)` tokens. |
| **Hot-Reload LoRA (`r`, `α`, `scale`), `0-ULP` & Slot-Independent KV** | A LoRA adds a thin low-rank patch (`A × B`, rank `r=32`) beside frozen base weights. **`scale`** is a live volume knob (`0.0` = bit-exact `0-ULP` Stock parity, `1.0` = full LoRA). Hashing content instead of slot ID keeps KV caches `100%` isolated and reboot-proof. | At `scale=0.0`, outputs match Stock **`26/26`** tokens; cross-alias KV leaks are **`0/0/0/0`**; moving `TinyERC3` `slot 0 → 1` across a reboot still hits **`99.9976%`** NVMe cache. |

---

### 2.1 Project 1: `MLTQ/Autobrane` — Observability & Mechanistic Testing Workbench (+ Our `0 B` VRAM Port)

#### What Upstream `MLTQ/Autobrane` Gives You (Plain English)

[`MLTQ/Autobrane`](https://github.com/MLTQ/Autobrane) is a 100% native **C++20 / CUDA + Qt6 Quick** interpretability and testing studio — zero Python, zero training pipelines — originally built for Linux single-workstation local engines. It organizes both **live observability** and **rigorous mechanistic testing** into **three clean tiers**:

- **Tier 1 — Live Observability & Interactive Controls:**
  - *Observe:* Watch the model's hidden state fly across a 10,000-concept 3D terrain (`Flat Brane` or `3D Planet`) across 8 depths (`L4..Final`), monitor real-time `OOB` scratchpad energy, and `Alt+Click` any peak for **SelfIE** plain-English verbalization.
  - *Intervene:* Load/scale/unload LoRAs live, pin 256D **Sculpt Locks** (excite or directionally ablate concepts across 19+ layers), extract and slide **Affect Lab** contrast vectors, or apply sparse **Lexotomy** word biases.
- **Tier 2 — Quantitative Testing, Routing & Counterfactual Branching:**
  - *Zero-Token Rubric Testing (`Decision Lab`):* Evaluate classification/rubric suites in 1 forward pass (`output_tokens = 0`) with side-by-side **Raw vs. Null-Context PMI** debiasing and `valid_mass` confidence checks.
  - *Effort Calibration Testing (`Auto-Think`):* Probe how difficult the model judges any prompt in `~9.5 ms` and see its continuous thinking-token budget curve.
  - *Circuit Discovery & Knockout Testing (`Living Concept Library ξ`):* Decompose traces to harvest unnamed `OOB` concepts (`ξ`), then automatically run **Knockout Verification** against matched-norm random directions to prove whether a concept is causally real.
  - *Counterfactual A/B Branching (`Activation-Guided Loom`):* Inspect a 5-lane Activation Ribbon (`Emitted`, `Rivals`, `Vetoed`, `Latent ξ`, `OOB Split`), fork counterfactual rescues/knockouts at any token, and fly any branch straight in 3D Autobrane.
- **Tier 3 — Formal Causal Proof Lenses (`Lens Lab`):**
  - Feed **one shared prompt** through the entire causal test suite: **Logit Lens** (+ orbitable 3D J-Volume), **Logit Race** (exact 2D margin walk split into Brane vs. `OOB` vs. `ξ`), **Causal Swap** (contrastive `(layer × token)` patching with `FULL | 256D BRANE | OOB` subspace isolation), **Jacobian Lens** (`LayerSpectrum`, `TokenCausal`, `ConceptLogit`), and **Thought Chain** (multi-layer knockout graph overlaid onto 3D Flight).

#### What Our Integration Unlocks (`hughmadden/Autobrane`, branch `flare-integration`)

Upstream Autobrane was originally limited to single-GPU Linux workstations. Our integration brings the entire 3-tier observatory to multi-GPU frontier clusters and everyday desktops:

1. **Multi-GPU Frontier Scale at `0 B` Extra GPU Memory:** Connects Autobrane's entire observability and testing suite directly to a multi-GPU Flare cluster without stealing GPU VRAM from the model.
2. **Remote Desktop Experience on macOS & Linux:** Run native **Autobrane Studio** right from your Mac or Linux laptop with native file dialogs and smooth `30 fps` live 3D flight — while heavy tensor probes stay fast on the inference host (see Section 4.1 for how the deployment architecture handles bandwidth).
3. **Automatic Zero-Drag Shutoff:** Live activation streaming only runs while a Studio viewer is connected; close the app and GPU activation taps shut off automatically within **`< 1 second`**.
4. **Trustworthy A/B Testing Across Hot-Swapped LoRAs:** Whenever you hot-load `TinyERC3`, adjust its scale, or toggle a steering/Lexotomy control, Autobrane automatically refreshes its null-context PMI calibration baseline and stamps the active adapter and scale onto every decision and trace so A/B comparisons never cross-contaminate.

#### Diagram 3 — Inside Autobrane's 3-Tier Observability & Testing Workbench

```mermaid
flowchart LR
    subgraph T1["Tier 1: Live Observability & Controls"]
        F1["3D / 2D 256D Cortical Flight\n8 depth layers (L4..Final)\nThinking vs Answer phase trails + OOB meter"]
        F2["SelfIE (Alt+Click Peak)\nDecode any 256D coordinate\nback into plain English (~191 ms)"]
        F3["Live Intervention Deck\nHot LoRA Deck | Sculpt Locks\nAffect Lab | Lexotomy | Branch Steer"]
    end

    subgraph T2["Tier 2: Quantitative Testing & Branching"]
        D1["Decision Lab (0 Output Tokens)\nRaw vs Null-Context PMI debiasing\nvalid_mass + Auto-Think effort test"]
        D2["Living Concept Library (xi)\nHarvest non-lexical OOB circuits\n+ Knockout causal test (4.15x)"]
        D3["Activation-Guided Loom\nCounterfactual fork DAG + 5-lane Ribbon\n(Emitted / Rivals / Vetoed / xi / OOB)"]
    end

    subgraph T3["Tier 3: Formal Causal Proof Lenses"]
        L1["Logit Lens & 3D J-Volume\nTest which layer locks onto\nthe winning token (L0..39)"]
        L2["Causal Swap & Logit Race\nPatch FULL vs 256D BRANE vs OOB\nExact layer-by-layer margin ledger"]
        L3["Jacobian Lens & Thought Chain\nLayerSpectrum / TokenCausal / ConceptLogit\nVerified causal arcs on 3D terrain"]
    end

    T1 --> T2 --> T3
```

#### Plain-English Guide to Every Observability View & Testing Instrument

| Tier | View / Testing Tool | Plain-English Analogy | Go Deeper: Key ML Metric to Watch |
|---|---|---|---|
| **1** | **3D / 2D 256D Cortical Flight** | Live GPS flight path across a 10,000-concept atlas across 8 depths (`L4..Final`). | Phase color flips (thinking → final answer) and layer divergence between early (`L4–L24`) and late (`L29–Final`) taps. |
| **1** | **Out-of-Brane (`OOB` / `h⊥`) Meter** | *"Thinking off the map"* gauge — hidden-state energy outside the 10k English concept atlas. | `mean_oob` (`0.0–1.0`; `~0.84` typical on deep reasoning scratchpads; drops as the model summarizes in prose). |
| **1** | **SelfIE (`Alt+Click` any peak)** | Pointing at a glowing brain region and asking *"what are you thinking right here?"* | Verbalizes that exact interpolated vector in **`~191 ms`** (e.g., `"Social media platform"`). |
| **1** | **Runtime LoRA Deck** | Hot-swappable specialist cartridge bay (`TinyERC3`) with a live volume knob (`scale 0.0 ↔ 1.0`). | **`402 ms`** live 4-GPU push (`0` drops), **`0.6 ms`** scale scrub, `active_lora` stamped on every test trace. |
| **1** | **Affect Lab & Sculpt Locks** | Emotional / conceptual equalizer sliders and map pins that steer or ablate concepts live. | Affect contrast **`SNR`** (**`9.16`** verified — in-sample Cohen's *d*; validate on held-out prompts); Sculpt supports `sustained` steering (`850 ms`) or single-token `impulse` (`341 ms`). |
| **1** | **Lexotomy** | Direct word booster / silencer (up to `1,024` tokens) right before sampling. | Sparse additive logit bias (`logit_bias`) on the owning vocab shard; instant reversible causal test. |
| **2** | **Decision Lab (Raw vs. PMI)** | Zero-token rubric grader & bias detector: scores choices in 1 pass with **`0` output tokens**. | **`valid_mass`** (target `~1.00`) + **Raw vs. PMI shift** (`< 10 ms`; auto-invalidates on any LoRA/steering change). |
| **2** | **Auto-Think Router Probe** | Zero-shot self-prompted *"how hard is this problem?"* difficulty router built on the Decision API. | Practical token-budgeting trick (`~9.5 ms`): easy → `0.25 (low / 210 tok)` vs hard proof → `0.76 (high / 2,614 tok)`. |
| **2** | **Living Concept Library (`ξ`)** | Mines unnamed internal circuits (`ξ`) in `OOB` space and stress-tests whether they matter. | **Knockout `causal_ratio`** (**`4.15×`** verified — erasing `ξ` shifts outputs `4.15×` more than matched random controls). |
| **2** | **Activation-Guided Loom** | Multiverse *"what-if"* tree editor with a 5-lane Activation Ribbon (`Emitted`, `Rivals`, `Vetoed`, `ξ`, `OOB`). | Fork counterfactual rescues/knockouts at any token (with branch `PPL` health) and export any lineage straight into 3D Flight. |
| **3** | **Logit Lens & 3D J-Volume** | Time-lapse X-ray projecting every layer (`L0..39`) straight through `lm_head`. | Shows the exact layer where the winning token climbs to Rank 1 (`21` layers computed in **`551 ms`**; read the 2D heatmap for exact numbers). |
| **3** | **Logit Race** | Exact play-by-play scoreboard tracking Winner vs. Runner-Up #1 and #2 layer by layer. | **`exactness_error`** (**`0.0043`** verified — linear residual ledger matches exact final margin to >99.5%), split Brane / `OOB` / `ξ`. |
| **3** | **Causal Swap (`FULL \| 256D \| OOB`)** | Surgical brain transplant from Prompt A into Prompt B across every `(layer × token)` cell. | **Recovery ratio** (**`FULL = 1.13`**, **`256D = 1.04`**, **`OOB = 0.87`**, non-additive) proves which `(layer, token)` causes the output flip. |
| **3** | **Jacobian Lens & Thought Chain** | Finite-difference sensitivity probe + multi-layer knockout cause-and-effect graph. | `LayerSpectrum` (`σ = 3.65`), unit-normalized `ConceptLogit`, `TokenCausal` (1-vector proxy over `min(T, 20)` tokens); Thought Chain `5` nodes / `5` causal edges. |

#### Honest Signal Check: Established ML vs. Experimental vs. Visual Eye Candy

Mechanistic interpretability tools mix rock-solid linear algebra with sci-fi visualisations, so it helps to be completely candid about **which Autobrane outputs are established ML science** versus **caveated experimental probes** versus **visual eye candy**:

| Category | Autobrane Tools & Metrics | Why (Verified Directly From Code & Geometry) |
|---|---|---|
| **Established, Useful ML Science** *(Trust for real LoRA & model evaluation)* | • **Decision Lab** (`logsumexp` likelihoods, `valid_mass`, Null-Context **PMI** debiasing)<br>• **Causal Swap (`FULL Δh`)** (Activation Patching / Interchange Intervention)<br>• **Logit Race** (Direct Logit Attribution + `exactness_error`) & **Logit Lens (2D)**<br>• **Knockout `causal_ratio` + Held-Out AUROC vs. Shuffled Control**<br>• **Xenobrane Geometry** (`CKA`, `MNN@25`, `eRank`, held-out Procrustes) & **Loom Branch `PPL`/`NLL`**<br>• **Runtime LoRA `scale` (`0-ULP`)** & **Lexotomy (`logit_bias`)** | Directly implement standard published ML evaluation and mechinterp methods (Zhao et al. 2021; Elhage et al. 2021; Meng et al. 2022; Kornblith et al. 2019; Huh et al. 2024). Comparing knockouts against matched-norm random orthogonal vectors (`causal_ratio`) and checking `valid_mass` provide genuine falsification. |
| **Real Math, Big Caveats** *(Use carefully — don't over-interpret)* | • **Out-of-Brane (`OOB`) Energy:** Exact math, but `~80–95%` on real text — mainly a warning that a 256D encyclopedic atlas misses most of a 5,120D transformer's working state.<br>• **Causal Swap `256D` vs. `OOB` Split:** Nonlinearly redundant (`1.04` and `0.87` do not sum to `1.13` — not additive percentages).<br>• **Affect Lab `SNR`:** Literally **in-sample Cohen's *d*** on a CAA difference-in-means vector; small prompt sets in 5,120D inflate in-sample scores, so always verify on held-out prompts.<br>• **SelfIE / Patchscopes:** Real paper, but prone to plausible-sounding confabulation on interpolated points — use for hypotheses, never proof.<br>• **Auto-Think Router:** Zero-shot self-prompted difficulty rubric via Decision API — a practical token-saving trick, not a probe of internal "effort circuits".<br>• **Jacobian `LayerSpectrum` (`σ`) & `ConceptLogit`:** Uses coarse **`±5%`-norm** BF16 finite differences (`(f(h+εv)-f(h-εv))/2ε`) rather than infinitesimal gradients.<br>• **Living Concepts (`ξ`) & Thought Chain:** Online spherical clustering on NNLS remainders + causal knockouts — often surfaces ordinary syntax (function words, plural nouns) rather than exotic concepts. | Mathematically real underneath, but easy to misread without understanding high-dimensional geometry, in-sample overfitting, nonlinear redundancy, or finite-difference noise. |
| **Mostly Visual Eye Candy / Crude Proxies** *(Great for demos; don't base ML claims on them)* | • **3D "Cortical Stack" / 3D Planet & 2D Contour Flight Map:** Autobrane's own measurements show the 2D/3D spherical projection preserves only **`3.53%`** of exact 15-nearest neighbors (**96.5% projection artifact**), *after* discarding `~80–95%` `OOB` energy.<br>• **2D-Map Sculpt Pinning:** Clicking a 3.5%-fidelity 2D map and lifting `2D → 256D → 5,120D` is mostly steering-by-vibes (prefer full-5,120D **Affect Lab** vectors or **Swap-diff** pins).<br>• **3D J-Volume & 3D UMAP Vocabulary Space:** Spinning 3D renders of data that is clearer in a 2D heatmap.<br>• **Jacobian `TokenCausal`:** Perturbs each token along **one single fixed random sign vector** (not a full Jacobian norm), and its `causal_dim` field is simply the prompt window length `min(prompt_tokens, 20)`. | Helpful for intuitive visual exploration and interactive demos, not quantitative ML proof. |

> **Plain-English Jargon Translator:** Autobrane uses vivid custom names for familiar linear algebra and ML techniques: **"Plato's Key (`W_PK`)"** = PCA + Orthogonal Procrustes / ridge projection matrix · **"256D Brane"** = 256-dimensional concept subspace · **"Lexotomy"** = standard OpenAI `logit_bias` · **"Affect Lab `SNR`"** = in-sample Cohen's *d* on a CAA difference-in-means steering vector · **"Living `ξ` atoms"** = online spherical clusters on NNLS residual remainders.  
> **Best practical toolkit for evaluating a LoRA like `TinyERC3`:** combine **Hot-Reload `LIVE SCALE` (`0.0×` vs `0.5×` vs `1.0×`)** + **Console / Loom** side-by-side outputs + **Decision Lab (Raw vs. PMI + `valid_mass`)** + **Causal Swap (`FULL Δh`)** + **Logit Lens 2D / Logit Race**.

<details>
<summary><b>Delve deeper: How Autobrane's math works (256D Ridge Maps, PMI debiasing, Logit Race & Jacobian JVP)</b></summary>

- **Depth-Indexed 256D Projection (`W_PK`) & Sculpt Lifting (`W_PK+`):** Prebaked Xenobrane/Autobrane packs align 10,000 Human Knowledge concepts into a shared 256D consensus space via 2-pass Leave-One-Family-Out (LOFO) + Generalized Procrustes alignment. At runtime, each tap layer projects `h ∈ R^5120` onto 256D via ridge map `W_PK`, measures exact orthogonal energy `h⊥ = h − P_brane(h)` (`OOB`), and lifts clicked map pins back into `R^5120` via pseudoinverse `W_PK+`.
- **Null-Context PMI Debiasing:** Given prompt `x` and candidate option labels `y_k`, Autobrane pools surface-variant log-probabilities via LogSumExp (`ℓ(y_k | x)`) and subtracts the cached null-context log-probability `ℓ(y_k | "N/A")`, yielding calibrated Pointwise Mutual Information scores alongside full-vocabulary `valid_mass` so out-of-distribution prompts are immediately flagged.
- **Telescoping Logit Race Ledger:** Because the final residual state equals the exact sum of layer deltas `h_final = h_0 + Σ Δh_l`, projecting each `Δh_l` onto unembedding differences `(u_win − u_r1)` and `(u_win − u_r2)` yields an additive layer-by-layer margin walk (`exactness_error = 0.0043`) cleanly partitioned into 256D Brane, `h⊥` OOB, and `ξ` contributions.
- **3-Mode Jacobian Lens via Patched Forwards:** Using Flare's `/admin/observatory/patched_forward` endpoint + central finite differences (`ε ≥ 0.05 · ||h||`) + CPU Jacobi / cuSOLVER SVD, Autobrane computes `LayerSpectrum` (singular-value expansion `σ`), `TokenCausal` (a fast 1-vector fixed-Rademacher token-to-token perturbation proxy over the last `min(T, 20)` tokens), and unit-L2-normalized `ConceptLogit` sensitivities.

</details>

---

### 2.2 Project 2: NVIDIA Hyperflare (`Flare`) — Upstream Engine vs. Our Live Hot-Reload of Weights & Observatory Mods

#### What Upstream NVIDIA Hyperflare Gives You (Plain English)

Upstream [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) + [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) uses a two-phase compiled design:
1. **Ignition (Build Once Offline):** Compiles quantized weights, Vision tower, autotuned CUDA kernels, and static CUDA graphs into one self-contained runtime core.
2. **Helios & Selene (Zero-Python Rust Runtime):** Serves that compiled core with paged GPU/RAM/NVMe prefix caching, speculative decoding, and static `--model-alias` bindings (such as pairing Stock with an optional static steering sidecar like WARMIND).

**Why upstream couldn't hot-reload LoRAs or host Autobrane:** Because static CUDA graphs hard-code GPU memory pointers at export time, upstream Flare treated weights and steering as **frozen at export**. Loading a new LoRA meant re-exporting a massive compiled core or restarting the cluster — and there were no live steering/Lexotomy tables, no activation taps, and no causal patching probes.

#### How Our Hot-Reload of Weights & Observatory Mods Work (`autobrane-overlays-20261223`)

Rather than giving up Flare's compiled speed, we added **four live capabilities** so you **build once and hot-swap forever**:

1. **Export-Once Hot-Swap LoRA Bays (All 40 Layers, All 8 Projections):**
   - During the one-time export, Flare reserves `4` reusable GPU LoRA bays spanning every layer (`0..39`) and all 8 dense, attention, and shared-expert projections.
   - Because the bay layout is already wired into the compiled engine, pushing a new LoRA (standard HuggingFace PEFT or native checkpoints) simply drops the weights straight into a bay across all GPUs while live chats keep streaming — **`402.1 ms` across all 4 GPUs with `0` dropped tokens**.
   - **Bit-Exact Idle Parity (`0-ULP`):** Whenever no LoRA is active (or `scale` is turned down to `0.0`), the LoRA path exits immediately, preserving exact Stock outputs (`26/26` tokens matched).
2. **Instant Live Strength Scrubbing, Unloading & Steering:**
   - Dial any loaded LoRA's strength smoothly (`0.0 ↔ 0.5 ↔ 1.0`) in **`0.6 ms`** for instant A/B testing without reloading weights, or cleanly unload and wipe a bay in **`2.1 ms`** while letting in-flight conversations finish safely.
   - Live steering and Lexotomy controls also update on the fly — applying up to 16 directional ablation pins, per-layer 4-stream concept steering, or up to `1,024` token-logit boosts/bans with zero restart.
3. **Reboot-Proof, Slot-Independent Memory Isolation:**
   - Naive LoRA engines either mix up cached conversation prefixes across adapters or wipe your entire cache if an adapter moves to a different GPU slot.
   - Flare hashes each adapter's **cryptographic weight fingerprint + live `scale`** rather than its slot number. Result: four simultaneous model variants (`Stock`, `Uncensored`, `TinyERC3`, `TinyERC3-Uncensored`) have **`0/0/0/0` cross-alias cache leaks**; reusing an old slot for a different adapter leaks **`0` stale tokens**; and moving `TinyERC3` from **`slot 0 → slot 1`** (live or across a full cluster reboot!) still reuses **`3,972/3,972`** live KV tokens and **`84,051/84,053` (`99.9976%`, `96.5 ms`)** NVMe cached tokens.
4. **On-Demand Activation Taps & Zero-Duplication Causal Probes:**
   - Wires `8` evenly spaced layer sensors (`L4, L9, L14, L19, L24, L29, L34, Final`) plus causal patching, zero-token decision, SelfIE, and branch-steering probes directly onto the already-loaded model weights (zero duplicate weight copies).
   - While no Studio client is connected, GPU taps stay completely off; closing Studio turns them back off automatically in **`< 1 second`**.

*(Full implementation details — fixed-address buffer layouts, zero-extra-collective TP sharding, RoPE linearity, REST endpoints, and exact CLI flags — are documented in Section 4 below.)*

#### Diagram 4 — Upstream Static Flare vs. Our Hot-Reloading & Observatory Flare

```mermaid
flowchart TD
    subgraph Upstream["Upstream NVIDIA Hyperflare (Static Compiled Engine)"]
        U1["Build Once Offline\nPack weights + autotune + static execution graphs"] --> U2["Frozen Compiled Core\nStatic weights & fixed model aliases"]
        U2 --> U3["Production Serving\n(Loading a new LoRA requires re-export or restart;\nno internal activation taps or causal probes)"]
    end

    subgraph Ours["Our Mods (Export Once, Hot-Swap & Observe Live)"]
        O1["Build Once With Reusable Bays & Sensors\n4 hot-swap LoRA bays (Layers 0..39, all 8 projections)\nLive steering & token-bias tables + 8-depth sensors"] --> O2["Live Multi-GPU Engine (Vision ALWAYS ON)"]
        O3["Live Controls (Zero Restart)\nPush LoRA (402 ms, 0 drops) | Scrub scale (0.6 ms)\nUnload safely (2.1 ms) | Pin steering & Lexotomy"] --> O2
        O2 --> O4["Zero-Tax Idle Safety\nScale 0.0 -> bit-exact Stock parity (26/26)\nStudio closed -> taps auto-off in < 1 s"]
        O2 --> O5["Slot-Independent Cache Isolation\nFingerprint by adapter content + live scale\n0 cross-alias leaks | Slot 0->1 reboot: 99.9976% hit"]
    end
```

---

### 2.3 Project 3: Demonstrated Live on `JordiHugging/TinyERC3` (`tiny-erc3-goldilocks-dpo`)

#### What `TinyERC3` Does (Plain English)

Frontier reasoning models on hard multi-turn coding, repository debugging, and Olympiad math tend to fail at two opposite extremes:
- **Premature Rush ("Under-Thinking"):** The model exits thinking too early, misses a subtle invariant or edge case, and outputs a confident-sounding buggy patch.
- **Runaway Spiral ("Over-Thinking"):** The model second-guesses itself across `10,000–15,000+` tokens of circular checks until it hits limits or loses clarity.

[`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3) (`tiny-erc3-goldilocks-dpo`) solves *both* extremes with surgical restraint:
- **Only 8 Late Layers (`30..37` of 40):** Early layers (`0..29`) handle vision, syntax, code parsing, and world knowledge — `TinyERC3` leaves them **100% untouched**. It attaches a compact rank-32 LoRA exclusively to the late decision-consolidation layers `30..37`, weighing just **`65.26 MiB`** (~17.1M parameters, or **`~0.0031%`** of the base model).
- **"Goldilocks" Training (Anti-Rush + Anti-Spiral):** For each tough problem, the model was trained on three of its own attempts at the exact same prompt — a rushed wrong attempt, a bloated spiral, and a concise passing "Goldilocks" trace — calibrating *when* it commits to finishing its thought.

#### Live Demo: 6 Concrete Observability & Hot-Reload Tests Run on `TinyERC3`

Instead of taking a LoRA's model card on faith, here is the exact 6-step testing demo we ran live on `TinyERC3` without restarting the server once:

| Demo Test | What We Do Live | What Autobrane + Flare Proves on `TinyERC3` |
|---|---|---|
| **1. Zero-Drop Live Push** | Stream a 256-token Stock generation while hot-reloading `TinyERC3` live onto the cluster. | All 4 GPUs load `65.3 MiB` in **`402.1 ms`** while the active stream emits **`256/256` tokens (`0` drops)**. |
| **2. `scale = 0.0` Bit-Exact Control Test** | Scrub `TinyERC3` `scale` to `0.0` (`0.6 ms`) and run greedy `T=0.0` + `patched_forward` (`T=18`). | Exact **`26/26` token identity** with Stock and matched baseline logits (`0.205` vs `0.203`) — proving the hot-reload plumbing itself adds zero numerical drift. |
| **3. Live `scale` Sweep (`0.0 → 0.5 → 1.0`) & Causal Logit Shift** | Scrub `scale` to `0.5` (`0.63 ms`) and `1.0` (`0.59 ms`) on identical reasoning/math prompts. | `patched_forward` measures a **`1.31` max logit shift** at `scale=1.0`, reasoning traces diverge cleanly from Stock, and Autobrane stamps `active_lora` (`TinyERC3`, `scale=0.5/1.0`) on every trace. |
| **4. Late-Layer Trajectory & Auto-Think Inspection** | Watch 3D Flight (`L4..Final`) + run **Decision Lab** (Raw vs. PMI) & **Auto-Think** before and after toggling `TinyERC3`. | Early layers (`L4..L24`) remain invariant while `L29 → L34 → Final` shifts; toggling `TinyERC3` automatically refreshes the cached PMI baseline (`8.95 → 0.0 → 4.22 ms` recalibration) so decision tests stay unbiased. |
| **5. 4-Way Alias & Slot-Shuffle Cache Test** | Run the exact same `3,972`-token prompt across `Stock`, `Uncensored`, `TinyERC3`, and `TinyERC3-Uncensored`, then unload, move `TinyERC3` to **`slot 1`**, and push a different adapter into **`slot 0`**. | **`0/0/0/0`** cross-alias cache leaks · **`3,972/3,972`** live reuse when `TinyERC3` moves `slot 0 → 1` · **`84,051/84,053` (`99.9976%`, `96.5 ms`)** NVMe reload across a full cold reboot (`slot 0 → 1`) · **`0`** stale tokens when a new adapter recycles the old slot. |
| **6. Causal Subspace & Counterfactual Tests** | Run **Causal Swap** (`FULL \| 256D \| OOB`), **Logit Race**, **`ξ` Knockout**, and **Loom Fork** through the live observatory. | Proves subspace recovery (`1.13 / 1.04 / 0.87`), `0.0043` Logit Race exactness, `4.15×` `ξ` knockout causality, and clean Loom counterfactual branching on the live cluster. |

<details>
<summary><b>Delve deeper: TinyERC3 exact adapter specs & Stage-3 Focal Same-Prompt Triplet DPO</b></summary>

- **Exact Checkpoint Specs (`adapter_config.json`, SHA-256 `87eeb0dc443bb76d...`):**
  - `r = 32`, `lora_alpha = 64.0`, intrinsic `lora_scale = 2.0`, file size `68,428,088 B` (`65.26 MiB`), `step = 53`.
  - `adapter_layers = [30, 31, 32, 33, 34, 35, 36, 37]` (8 of 40 layers).
  - `target_modules = ["wq_a", "wkv", "wq_b", "wo_b", "shared_experts.w2"]` (5 projections: attention latent projections, query expansion, output projection, and dense shared-expert down-projection).
- **Stage-3 Focal Same-Prompt Triplet DPO:** Contrasts a concise passing on-policy trajectory (`y_goldilocks`) against same-prompt negative trajectories representing both failure regimes — premature cut-offs (`y_rush` with anti-rush loss masking) and runaway loops (`y_spiral` with anti-spiral loss masking) — using focal weighting focused on hard multi-turn repo debugging, coding, and Olympiad math boundaries.

</details>

#### Diagram 5 — Live `TinyERC3` Demo: Late-Layer `L30..37` Calibration Under Autobrane's Microscope

```mermaid
flowchart LR
    subgraph Train["Stage-3 Focal Same-Prompt Triplet DPO ('Goldilocks DPO')"]
        RUSH["Rejected: Premature Rush\n(Stops thinking too early -> buggy patch)"]
        GOLD["Chosen: 'Goldilocks' Trajectory\n(Concise, verified, passing solution)"]
        SPIRAL["Rejected: Runaway Spiral\n(15k+ tokens of circular self-doubt)"]
        RUSH -. "Anti-Rush Loss" .-> GOLD
        SPIRAL -. "Anti-Spiral Loss" .-> GOLD
    end

    subgraph Model["DeepSeek-V4.1-Flash-1214 (40 Layers, Vision ALWAYS ON)"]
        EARLY["Layers 0..29 (Untouched)\nBase Vision, Syntax, Facts & World Model\n0% LoRA compute"]
        LATE["Layers 30..37 (TinyERC3 Hot-Reloaded)\nr=32, alpha=64, 5 projections (65.3 MiB)\nwq_a | wkv | wq_b | wo_b | shared_w2\nLive scale knob: 0.0 <-> 0.5 <-> 1.0 (0.6 ms)"]
        OUT["Layers 38..39 + lm_head\nCalibrated end-of-thinking transition\n& Final Answer"]
        EARLY --> LATE --> OUT
    end

    subgraph Observe["Autobrane Live Testing on TinyERC3"]
        OBS["1. Scale=0.0 control (26/26 exact Stock)\n2. Scale=1.0 causal logit shift (1.31)\n3. Watch L29 -> L34 -> Final flight diverge\n4. Auto-invalidated PMI | Auto-Think | Swap"]
    end

    GOLD --> LATE
    LATE --> OBS
    OUT --> OBS
```

---

## 3. Visual Tour (Screenshots), What You Can Test & Do, & Your First 5 Minutes Demo on `TinyERC3`

### 3.1 Visual Tour of Native macOS Autobrane Studio

All 8 screenshots below were captured live on **macOS 15.7.3 (Apple Silicon, Qt `6.12.1`)** connected over a loopback SSH tunnel (`--api-url http://127.0.0.1:8010`) to a running `DeepSeek-V4.1-Flash-1214` (Vision ALWAYS ON) Flare cluster with `0 B` sidecar VRAM, live `TinyERC3` hot-reloading, and the locally cached 10,000-concept 256D DeepSeek Autobrane pack (`GET /v1/autobrane/pack`).

| # | Screenshot | Studio Panel / Mode | What It Shows Live |
|---:|---|---|---|
| **1** | `assets/screenshots/flare/01_studio_3d_flight.png` | **Flight Studio & 3D Cortical Stack (`TinyERC3`)** | Live `TinyERC3` train-puzzle generation (`97.0 t/s`, `1.5 s`) rendered across 8 depth layers (`L4..Final`, `256D` pack, `OOB 95.3%`) with thinking + answer output below. |
| **2** | `assets/screenshots/flare/02_studio_2d_map_selfie.png` | **2D Contour Atlas + SelfIE** | Live 2D concept map view with a numbered **SelfIE** probe decoded by Flare (`144 ms`) into plain English alongside top cosine concepts (`Heron's formula`, `Square root`, `Logarithm`). |
| **3** | `assets/screenshots/flare/03_studio_lora_tinyerc3.png` | **Runtime LoRA Deck (`TinyERC3`)** | Hot-reloaded `TinyERC3` (`r=32`, `L30..37`, `32 MB` runtime bay) with `LIVE SCALE` chips (`0.0× Base` / `0.5×` / `1.0× Graft` / `1.5×`), top-right `LoRA TinyERC3 · 1.00×` badge, live perplexity histogram, and `TinyERC3` train-puzzle reasoning. |
| **4** | `assets/screenshots/flare/04_studio_decision_lab_pmi.png` | **Decision Lab (PMI) & Auto-Think Router** | Top: zero-output-token rubric (`0 OUT TOK`, `956 ms`, `ACTIVE: PMI DEBIASED`, `VALID MASS 100.0%`, `rigor` lifted `75.3% → 99.9%` after PMI). Bottom: 5-tier **Auto-Think** router (`182 ms`, `0 tok`, `0.606 MEDIUM → 1224 tok`) with transfer curve — both stamped `LoRA TinyERC3 · 1.00×`. |
| **5** | `assets/screenshots/flare/05_studio_causal_swap.png` | **Causal Swap (`FULL \| 256D \| OOB`)** | Contrastive `(layer × token)` patching heatmap (`"boot" → "euro"` vs `"dragon" → "Dragon"`) plus `L18 pos 5` cell inspector showing patched `" euro"` surging to `56.8%` (`" Euro"` `24.5%`) over baseline `" yuan"` (`15.1%`) with risen 256D concepts. |
| **6** | `assets/screenshots/flare/06_studio_logit_jacobian.png` | **Logit Lens, Logit Race & Jacobian Lens** | Top: 40-layer Logit Lens heatmap (`boot → 意大利 → Italy → 欧元 → Euro 50.9%`, `730.4 ms`). Bottom-left: exact 2D **Logit Race** (`EXACT ERR 0.0059`, `256D BRANE` vs `OOB h⊥` margin walk). Bottom-right: **Jacobian Lens** singular spectrum (`RankMe 6.17`, `σ1 = 226.48`, output vectors `euro/Euro/boot/European`). |
| **7** | `assets/screenshots/flare/07_studio_loom_concepts.png` | **Loom DAG & Living Concept Library (`ξ`)** | Top: 4-node live branching **Loom DAG** (`ROOT` → `INJECT n1` + `ROLLOUT n2/n3`) + 5-lane Stratified Activation Ribbon (`OOB`, `L1 RIVALS`, `L0 EMITTED`). Bottom: 3D stack + **Living Concept Library (`ξ`)** showing causal-verified `xi_0001` (`Causal 4.15×`). |
| **8** | `assets/screenshots/flare/08_studio_sculpt_lexotomy.png` | **Sculpt Locks & Affect Lab 3-Way Probe** | Top: live 3D Sculpt orbs (`+1.2 Type Theory & Curry-Howard`, `-1.0 Spectroscopy`) anchored over the 256D cortical surface. Bottom: live extracted `Poetic` contrast vector (`SNR 13.71`, `697 ms`) shifting a thunderstorm prompt cleanly across `-1.0 / 0.0 / +1.0`. |

---

#### Screenshot 1 — Live 3D 256D Cortical Flight (`TinyERC3` on Flight Studio)
![Live 3D 256D Cortical Flight on Flight Studio running TinyERC3](assets/screenshots/flare/01_studio_3d_flight.png)

#### Screenshot 2 — 2D Contour Atlas & Live SelfIE Verbalization
![2D Contour Atlas with live 144 ms SelfIE peak verbalization](assets/screenshots/flare/02_studio_2d_map_selfie.png)

#### Screenshot 3 — Hot-Reloaded `TinyERC3` LoRA Deck & Live Scale Scrubbing
![Hot-reloaded TinyERC3 Runtime LoRA deck with LIVE SCALE slider and live completion](assets/screenshots/flare/03_studio_lora_tinyerc3.png)

#### Screenshot 4 — Decision Lab (0 Output Tokens, Raw vs. PMI) & Auto-Think Router
![Decision Lab zero-token Raw vs PMI debiasing and 5-tier Auto-Think Router with TinyERC3 active](assets/screenshots/flare/04_studio_decision_lab_pmi.png)

#### Screenshot 5 — Causal Swap (`FULL Δh` | `256D BRANE` | `OOB h⊥`)
![Causal Swap contrastive activation-patching heatmap and L18 pos 5 cell inspector](assets/screenshots/flare/05_studio_causal_swap.png)

#### Screenshot 6 — Logit Lens, Logit Race & Jacobian Lens
![Logit Lens 40-layer heatmap, exact 2D Logit Race margin walk, and Jacobian Lens singular spectrum](assets/screenshots/flare/06_studio_logit_jacobian.png)

#### Screenshot 7 — Activation-Guided Loom & Living Concept Library (`ξ`)
![4-node Activation-Guided Loom branching DAG with 5-lane ribbon and Living Concept Library xi_0001 Causal 4.15x](assets/screenshots/flare/07_studio_loom_concepts.png)

#### Screenshot 8 — Sculpt Locks & Affect Lab Live 3-Way Intervention
![Active 3D Sculpt Locks and Affect Lab Poetic SNR 13.71 live 3-way steering probe](assets/screenshots/flare/08_studio_sculpt_lexotomy.png)

---

### 3.2 Practical Observability, Testing & Hot-Reload Workflows

| What You Want to Test or Investigate | Hands-On Workflow on Autobrane + Hot-Reload + `TinyERC3` |
|---|---|
| **Audit a Brand-New LoRA Before Deploying** | Hot-reload the `.safetensors` adapter in `0.4 s` without restarting. Run `scale = 0.0` (Stock control) vs `0.5` vs `1.0` through **3D Flight**, **Decision Lab PMI**, **Auto-Think**, and **Logit Race** to confirm it fixes target layers without distorting early layers or Vision. |
| **Run Fast Zero-Token Evaluation & Rubric Suites** | Use `/v1/decisions` (`output_tokens = 0`) with null-context **PMI debiasing** and `valid_mass` guardrails to score thousands of prompts cleanly, and `/v1/auto_think/probe` (`~9.5 ms`) to test difficulty calibration. |
| **Root-Cause Hallucinations, Refusals, or Loops** | Run one failing prompt through **Lens Lab** to get **Logit Lens**, **Logit Race**, **Thought Chain**, and **Causal Swap** (`FULL` vs `256D` vs `OOB`) — identifying the exact `(layer, token)` and concept subspace where the model went off the rails. |
| **Prototype Behavioral Fixes Live Before Training** | Test an **Affect Lab** contrast vector, a **256D Sculpt Lock**, or a **Lexotomy** word bias live — and branch counterfactual "what-ifs" in the **Activation-Guided Loom** before spending GPU hours training a new checkpoint. |
| **Discover & Prove Unnamed Reasoning Circuits (`ξ`)** | Run **Living Concept Library** decompose/harvest on complex math or debugging traces to surface recurring `OOB` circuits (`ξ`), then verify them causally with **Knockout Verification** (`causal_ratio`). |
| **A/B Serve 6 Live Variants From One Cluster** | Hot-load `TinyERC3` beside Stock & optional WARMIND steering to expose all 6 aliases (`Stock / Uncensored / Auto` + `Ultra / Ultra-Uncensored / Ultra-Auto`) with cryptographic `0`-leak KV cache isolation across GPU and NVMe. |

---

### 3.3 Your First 5 Minutes: Live `TinyERC3` Observability & Hot-Reload Demo

Once your SSH tunnel is open (`ssh -N -L 8010:127.0.0.1:8010 <flare-host>`) and `Autobrane.app` is launched with `--api-url http://127.0.0.1:8010`:

#### Minute 1 — Baseline Brain Scan on Stock (`3D Flight` + `SelfIE`)
1. Open the **`DeepSeek-V4.1`** tab and confirm the status bar shows **Connected** (`40` layers, `H=5120`, `0 B` sidecar VRAM).
2. Send a reasoning puzzle: *"A train travels 180 km at 60 km/h and returns along the same route at 90 km/h. What is its average speed?"*
3. **What to look for (intuitive):** The 3D cortical trajectory animates live at `30 fps`, shifting color when internal thinking ends and the final answer begins. Switch to **2D Map** and **`Alt+Click`** any glowing peak — in `~190 ms`, **SelfIE** tells you in plain English what concept fired there.
4. **Level up (ML metric):** Watch the **`OOB` gauge** climb during arithmetic scratchpad steps (`~0.80+`) and settle downward as the model writes prose.

#### Minute 2 — Hot-Reload `TinyERC3` Mid-Flight (`0.4 s`) & Compare `0.0× Base` vs `0.5×` vs `1.0× Graft`
1. In **Telemetry → LoRA adapter**, click **`Adapters`**, click **`Apply`** beside `TinyERC3` in **`SERVER ADAPTERS`** (or enter the server-side `TinyERC3` folder and click **Load**). Flare shards and uploads `65.3 MiB` across all GPUs in **`~0.4 s`** with zero restart and zero dropped streams.
2. Use the **`LIVE SCALE`** chips right inside the LoRA card — **`0.0× Base`** (bit-exact Stock control), **`0.5×`**, and **`1.0× Graft`** (full `TinyERC3`, ~`0.6 ms` per scrub) — and re-run the exact same math or coding prompt in **Flight Studio**, **Autobrane**, or **Telemetry**.
3. **What to look for (intuitive):** Early taps (`L4..L24`) remain virtually identical while late layers (`L29 → L34 → Final`) and thinking convergence tighten cleanly under `1.0× TinyERC3` — curbing both premature cut-offs and runaway thinking loops.
4. **Level up (ML metric):** Check the top-right **`LoRA TinyERC3 · 1.00×`** badge (and `active_lora` metadata stamped on every trace) — and confirm `0.0× Base` matches Stock greedy output bit-for-bit (`26/26` tokens).

#### Minute 3 — Zero-Token Rubric & Effort Testing (`Decisions` Tab)
1. Open **Decisions → Batch calibrator**, run a rubric (or enter *"Which domain best describes a mutex deadlock inside a Rust async executor?"* with choices `["Programming", "Cooking", "History", "Music"]`), and click **`Score batch (0 tok)`**.
2. **What to look for (intuitive):** Instant calibrated scores with **`0` generated output tokens**. Toggle **`PMI DEBIAS`** on/off to see how subtracting the `"N/A"` prior removes label bias — and notice that flipping `TinyERC3` between **`0.0× Base`** and **`1.0× Graft`** automatically invalidates and refreshes the PMI baseline!
3. **Level up (ML metric):** Check **`VALID MASS 100.0%`**. Then switch to **`Auto-think router`** and compare `"What is 2 + 2?"` (`effort ≈ 0.25 / low / ~210 tok`) against a lock-free ring buffer or prime-partition proof (`0.606 MEDIUM / 1224 tok` up to `0.76 HIGH / ~2,600 tok`).

#### Minute 4 — Causal Proof Suite (`Lens lab` Tab: `0.0×` vs `1.0× TinyERC3`)
1. Open **Lens lab** and run a factual contrast pair (`"The country shaped like a boot uses the currency called the"` vs `"The country shaped like a dragon uses the currency called the"`).
2. **What to look for (intuitive):** In **Logit lens**, watch `" Euro"` climb from early layers (`意大利` → `Italy` → `欧元`) to `#1` (`50.9%`) at `Final`. In **Logit race**, watch the exact 2D margin walk pull away from runner-up tokens layer by layer — and re-run with `TinyERC3` at **`0.0×`** vs **`1.0×`** to inspect late-layer margin shifts directly.
3. **Level up (ML metric):** Run **Swap** and flip **`FULL Δh` → `256D BRANE` → `OOB h⊥`** (`1.13 / 1.04 / 0.87` recovery), then click any bright cell (e.g. `L18 pos 5`) to see patched `" euro"` (`56.8%`) override baseline `" yuan"` (`15.1%`) alongside risen/fallen 256D concepts.

#### Minute 5 — Live Intervention, Counterfactual Loom Fork & `< 1 s` Zero-Tax Teardown
1. Open **Lexotomy**, boost a playful word (e.g., `" banana"`), generate a short completion to prove instant causal takeover, then click **Clear**.
2. Open **Activation-Guided Loom**, inspect the 5-lane Activation Ribbon on a generated sentence, **Fork** a counterfactual branch, and click **Move to Autobrane** to fly that alternate timeline in 3D.
3. Close Autobrane Studio. Within **`< 1 second`**, Flare's `TapHub` drops `tap_subscribers` back to `0`, turns GPU tap writes off, and returns your cluster silently to zero-overhead serving.

---

## 4. Implementation Architecture, Complete Install & Setup Guide + All GitHub Links

### 4.1 Implementation & Deployment Architecture (Why `autobrane-serve` Co-Locates on Loopback)

Before installing, here is how the engineering pieces fit together under the hood — specifically why the `autobrane-serve` sidecar runs on the inference head node rather than directly on your laptop:

- **Bandwidth & Chattiness:** Mechanistic tests move large intermediate tensors before reducing them into compact UI outputs — a 20-layer **Logit Lens** reads `~662 MB` of vocabulary logits, a **Causal Swap** executes `~320` sequential patched forward passes, and raw unthrottled live taps emit `8–32 MB/s`.
- **Zero-VRAM Loopback Co-Location:** Compiling `autobrane-serve` with **all 7 local single-GPU model engines OFF** (`-DENABLE_FLARE=ON` → **`0 B` local GPU VRAM**, `0` CUDA contexts, `~150 MB` host RAM) and co-locating it on **loopback (`127.0.0.1`) right beside Flare Rank 0** keeps every heavy probe on loopback (`> 50 GB/s`, `< 0.05 ms`). Your Mac or Linux desktop only receives compact `10–500 KB` JSON test results and a clean `30 fps` framed HTTP tap stream (`GET /v1/taps/stream?fps=30`, `~1.3 MB/s`, `500 ms` idle keepalives) over a single encrypted SSH tunnel.
- **macOS & Cross-Platform Client Plumbing:** Native **Autobrane Studio** uses Cocoa `QFileDialog` (`#ifdef Q_OS_MACOS`), Darwin-portable POSIX `fcntl` non-blocking sockets, automatic HTTP pack/bundle download and caching (`GET /v1/autobrane/pack`, `GET /v1/xenobrane/bundle`), automatic HTTP tap streaming over `ssh -L` `127.0.0.1` tunnels, capability-scoped UI tabs/controls (Flight Studio + active model workspace, hiding unsupported models and local-only single-GPU controls when connected to a remote Flare server), and `./studio/bin/build-macos.sh` to package `Autobrane.app` and `.dmg` bundles.

#### Technical Deployment Diagram (Ports, Loopback Boundary & Control Plane)

```mermaid
flowchart LR
    subgraph Client["Desktop Workstation (macOS Apple Silicon / Linux)"]
        Studio["Autobrane Studio (Qt6 Quick)\nNative Cocoa QFileDialog | HTTP Tap Stream"]
    end

    subgraph Cluster["Multi-GPU Flare Cluster (Vision ALWAYS ON)"]
        subgraph Head["Rank 0 Host (Loopback Boundary)"]
            AB["autobrane-serve (-DENABLE_FLARE=ON)\n0 B Local GPU VRAM | ~150 MB RAM\nFlareBackend | PmiNullCache | Tap Relay"]
            GW["Optional Multi-Pair Auto Gateway (:8001)\nFail-Closed Dynamic Alias Discovery"]
            FL0["Flare Rank 0 (:8000 OpenAI | 127.0.0.1:8002 Admin)\nOverlayManager | Observatory TapHub\nContent-Addressed Prefix Cache"]
        end
        FLN["Flare Ranks 1..N-1 (Interconnect)\nFixed-Address LoRA Bays (K=4, r<=64, L0..39)\nDynamic 4-Stream Steering | Lexotomy | 8-Depth Taps"]
        LORA["LoRA Weights Directory\nTinyERC3 (PEFT or native blocks.L)"]
    end

    Studio -- "SSH Tunnel (:8010)\nJSON (10-500 KB) + 30 fps ITAP/ITOK (~1.3 MB/s)" --> AB
    AB -- "127.0.0.1:8000 OpenAI SSE" --> FL0
    AB -- "127.0.0.1:8002 /admin/{loras,steering,lexotomy,observatory/*}" --> FL0
    GW -- "127.0.0.1:8000" --> FL0
    LORA -. "POST /admin/loras (402 ms push)" .-> FL0
    FL0 <-- "Async Multi-Rank GPU Upload\nZero Extra TP Collectives" --> FLN
```

<details>
<summary><b>Delve deeper: Flare hot-reload kernel, TP sharding, RoPE linearity, MXFP8 scale_mma & prefix-hash internals</b></summary>

- **Fixed-Address Buffers & Zero Extra TP Collectives:** `--lora-slots 4 --lora-max-rank 64 --lora-layers 0-39` pre-allocates `1.07 GiB/rank` (TP4) of persistent fixed-address GPU buffers across all 8 projections (`wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`, `shared_experts.{w1,w2,w3}`). Each projection matches its base linear's TP layout — replicated on `wq_a`/`wkv`, column-sharded on `wq_b`/`shared_w1`/`shared_w3`, head-group-local on `wo_a`, and row-sharded on `wo_b`/`shared_w2` so LoRA partial sums fold into the existing attention/FFN AllReduce (with full replicated copies maintained on `row_shard_attention` layers).
- **Idle Guard & Exact Fused Math:** `lora_global_active[0]` skips LoRA kernels cleanly (`0-ULP` idle parity). On `fused_rope=True` `wq_b`, RoPE linearity rotates the 64-dim RoPE slice of each head of `Δ_qb` using exact `layer_angles` before adding to `query`, with authoritative `scale_mma` MXFP8 decoding and physical 6D shape disambiguation (`shape[3] == 4`) across TP2/TP4/TP8.
- **Live Admin Control Plane (Loopback-Only):** `POST /admin/loras` (PEFT + native `blocks.<L>` parser, async multi-rank upload, atomic alias publishing), `PATCH /admin/loras/{name}` (`0.6 ms` scale scrub), `DELETE /admin/loras/{name}` (RAII lease drain + GPU slot zeroing), `POST /admin/steering` (up to 16 directional ablation unit vectors + per-layer 4-stream plain and CoordRMS-matched additive vectors with BOS-sink guard skipping `rms > 10.0`), `POST /admin/lexotomy` (up to `1,024` sparse vocab-shard logit biases), and `/admin/observatory/*` (`extract`, `project_logits`, `patched_forward`, `decisions`, `patchscope`, `branch_steer`, `taps/stream`).
- **Content-Addressed Prefix Hash (`helios/src/cache/hash.rs`):** `PrefixHistory::with_core_parameters_salt_and_overlay` mixes `(Blake2b effective_digest of adapter tensors + rank + PEFT scale, lora_scale, dynamic_steering_digest)` while canonicalizing `lora_slot → -1.0` whenever an active digest is present or `lora_scale == 0.0`.
- **Fail-Closed Multi-Pair Gateway:** `warmind_alias_gateway.py` auto-discovers live `/admin/loras` aliases, exposes paired triplets (`Stock / Uncensored / Auto` + `Ultra / Ultra-Uncensored / Ultra-Auto`), strips client spoof headers, and isolates refusal-escalation retries strictly inside each pair.

</details>

---

### 4.2 Complete Repository, Branch & Model Links

| Component | Repository / Artifact | Branch / Revision | Role |
|---|---|---|---|
| **Autobrane + macOS Studio (Our Public Fork)** | [`github.com/hughmadden/Autobrane`](https://github.com/hughmadden/Autobrane/tree/flare-integration) | `flare-integration` (`48f573e930`+) | `0 B` VRAM `-DENABLE_FLARE=ON` `FlareBackend`, remote `/v1/taps/stream` & `/v1/autobrane/pack`, overlay-aware PMI cache, capability-scoped native macOS Qt6 Studio |
| **Hyperflare Runtime (Our Public Fork)** | [`github.com/hughmadden/hyperflare-inference`](https://github.com/hughmadden/hyperflare-inference/tree/autobrane-overlays-20261223) | `autobrane-overlays-20261223` (`b15a940a57`) | Helios `OverlayManager`, `/admin/{loras,steering,lexotomy,observatory/*}`, `TapHub`, slot-independent content-addressed KV cache |
| **Hyperflare Recipes (Our Public Fork)** | [`github.com/hughmadden/hyperflare-recipes`](https://github.com/hughmadden/hyperflare-recipes/tree/autobrane-overlays-20261223) | `autobrane-overlays-20261223` (`d27715c203`) | Ignition export-once LoRA bays (`K=4, r≤64, L0..39`, 8 proj), dynamic 4-stream steering, Lexotomy, observatory probe graphs |
| **Upstream Autobrane** | [`github.com/MLTQ/Autobrane`](https://github.com/MLTQ/Autobrane) | `v0.1.0` | Upstream C++20/CUDA/cuSOLVER observatory, Qt6 Studio, & prebaked 10K · 256D Xenobrane/Autobrane release assets |
| **Upstream NVIDIA Hyperflare** | [`github.com/NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) | Upstream main | Base Ignition + Helios + Selene zero-Python Rust/CUDA inference engine |
| **Upstream Hyperflare Recipes** | [`github.com/local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) | Upstream main | Base `DeepSeek-V4.1-Flash-1214` recipes & FlashInfer `b12x` integration |
| **Base Frontier Model** | [`huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Snapshot `1589ebaad3` | 40-layer hybrid MoE + MLA + native Vision tower (`1M` context, `H=5120`, `V=129280`) |
| **Demo Hot-Reloaded LoRA** | [`huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3) | `tiny-erc3-goldilocks-dpo` (`43acfdccb245`) | `65.26 MiB` late-layer Goldilocks DPO LoRA (`L30..37`, `r=32`, `alpha=64`, 5 projections) |
| **Prebaked 10K · 256D Brane Packs** | [`github.com/MLTQ/Autobrane/releases/tag/v0.1.0`](https://github.com/MLTQ/Autobrane/releases/tag/v0.1.0) | `v0.1.0` | `frontier_xenobrane_10k_256d.xbrn2` (`353 MB`) + `deepseek-frontier_xenobrane_10k_256d-autobrane.bin` (`51 MB`) |

---

### 4.3 Prerequisites & Target Hardware Notes

- **Verified Reference Cluster (SM121 TP4):** `4× NVIDIA DGX Spark (GB10, 128 GiB unified memory each)` over `200 GbE` switched RoCEv2, CUDA `13.4`, NVIDIA driver `615.65+`, Rust `1.85+`, Python `3.12` + PyTorch + FlashInfer (`b12x`), CMake `≥ 3.28`, Ninja, `libcurl`, `openssl`, `sqlite3`, `zlib`, `yaml-cpp`.
- **Important Host Hygiene:**
  - Keep **Vision ALWAYS ON** (`--image-concurrency 4`; never pass `--language-model-only`).
  - Keep `vm.nr_hugepages = 0` on GB10 unified-memory hosts (hugepages are unnecessary and counterproductive on UMA).
  - Keep Flare's `--admin-bind` (`127.0.0.1:8002`) and `autobrane-serve` (`127.0.0.1:8010`) bound to loopback and connect Studio via `ssh -N -L` on any shared network.

---

### 4.4 Step 1 — Clone & Build Flare (`hyperflare-inference`) + Recipes (`hyperflare-recipes`)

On your inference host (or inside your Flare CUDA container image with PyTorch, Triton, FlashInfer `b12x`, and Rust installed):

```bash
mkdir -p ~/flare-autobrane && cd ~/flare-autobrane

# 1. Clone our public Flare runtime & recipe branches
git clone -b autobrane-overlays-20261223 https://github.com/hughmadden/hyperflare-inference.git
git clone -b autobrane-overlays-20261223 https://github.com/hughmadden/hyperflare-recipes.git

# 2. Build the zero-Python Helios / Flare binary
cd hyperflare-inference
cargo build --release --manifest-path helios/Cargo.toml \
  --no-default-features --features runtime-core,frontend
# Resulting binary: target/release/flare (or helios/target/release/flare depending on workspace config)

# 3. Verify Rust unit tests for content-addressed overlay hashing, overlays & observatory
cargo test --manifest-path helios/Cargo.toml --no-default-features --features runtime-core,frontend \
  cache::hash

# 4. Verify Python recipe unit tests (runs on CPU via TRITON_INTERPRET=1)
cd ../hyperflare-recipes
TRITON_INTERPRET=1 python3 -m pytest tests/
```

---

### 4.5 Step 2 — Export an Export-Once Core (Vision ON + Hot-Reload Bays + Observatory)

Download the base checkpoint (`deepseek-ai/DeepSeek-V4.1-Flash-1214`), optional WARMIND steering sidecar (`warmind-1214-steering.safetensors`), and optional GlobalKVTap checkpoint, then run the multi-rank export once.

**On Rank 0** (example for `4× GB10` TP4; omit `--steering-sidecar` or `--global-kv-tap-checkpoint` if exporting plain Stock):

```bash
export PYTHONPATH="$PWD/hyperflare-recipes:$PWD/hyperflare-inference:$PYTHONPATH"

python3 -m hyperflare_recipes.cli export /path/to/DeepSeek-V4.1-Flash-1214 \
  --config /path/to/flare-config.toml \
  --ranks 4 \
  --rendezvous <rank0-fabric-ip>:29635 \
  --gpus 0 \
  --image-concurrency 4 \
  --repo-id deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --max-concurrency 32 \
  --prefill-chunk-size 8192 \
  --mtp-draft-tokens 7 \
  --speculative-token-capacity 256 \
  --speculative-graph-budget 80 \
  --steering-sidecar /path/to/warmind-1214-steering.safetensors \
  --expert-scale-compression csf \
  --mla-compute-mode bf16 \
  --draft-head-quantization nvfp4 \
  --markov-head-quantization fp8 \
  --global-kv-tap-checkpoint /path/to/global-kv-tap \
  --copy-drafting \
  --packed-prefill \
  --row-shard-prefill \
  --row-shard-attention \
  --vocabulary-parallel-sampling \
  --lora-slots 4 \
  --lora-max-rank 64 \
  --lora-layers 0-39 \
  --dynamic-overlays \
  --observatory \
  --verbose
```

**On Ranks 1..3** (start in parallel right after Rank 0 opens rendezvous):

```bash
python3 -m hyperflare_recipes.cli join <rank0-fabric-ip>:29635 \
  --config /path/to/flare-config.toml \
  --rank <1|2|3> \
  --ranks 4 \
  --gpu 0
```

> **What those four new flags enable:**  
> `--lora-slots 4 --lora-max-rank 64 --lora-layers 0-39` pre-allocates 4 fixed-address GPU LoRA bays across all 40 layers and 8 projections (`1.07 GiB/rank` on TP4). `--dynamic-overlays` adds live 4-stream steering and 1,024-entry Lexotomy tables. `--observatory` adds the 8-depth demand-driven `ITAP` tap ring and zero-weight-duplication causal probe graphs.

---

### 4.6 Step 3 — Start the Flare Cluster (+ Optional 6-Model Multi-Pair Gateway)

**On Rank 0:**

```bash
mkdir -p /path/to/loras /path/to/kv-disk

flare run /path/to/exported-core/model.safetensors \
  --rank 0 \
  --rendezvous <rank0-fabric-ip>:29805 \
  --host 0.0.0.0 \
  --port 8000 \
  --admin-bind 127.0.0.1:8002 \
  --no-advertise \
  --lora-dir /path/to/loras \
  --model-alias "DeepSeek-V4.1-Flash-1214=steering_scale=0.0" \
  --model-alias "DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0" \
  --config /path/to/flare-config.toml \
  --publisher-keys /path/to/development-publisher.json \
  --trust-store /path/to/trust.toml \
  --gpus 0 \
  --roce-switch-only \
  --verify-weights \
  --memory-limit=-10GiB \
  --max-concurrency 32 \
  --scheduler-policy balanced \
  --kv-cache-limit memory \
  --kv-cache-extend off \
  --lossless-kv-compression off \
  --mtp-draft-tokens 7 \
  --mtp-adaptive-verification \
  --prefix-cache-memory 0 \
  --prefix-cache-disk /path/to/kv-disk \
  --prefix-cache-disk-limit 192G \
  --prefix-cache-max-age 168h \
  --prefix-cache-drain-on-shutdown=120s \
  --embedding-table-storage disk \
  --embedding-table-resident-scales \
  --embedding-table-cache-size 8GiB \
  --embedding-table-workers 2 \
  --offline
```

**On Ranks 1..3:**

```bash
flare run \
  --rank <1|2|3> \
  --rendezvous <rank0-fabric-ip>:29805 \
  --config /path/to/flare-config.toml \
  --publisher-keys /path/to/development-publisher.json \
  --trust-store /path/to/trust.toml \
  --gpus 0 \
  --roce-switch-only \
  --verify-weights \
  --memory-limit=-10GiB \
  --max-concurrency 32 \
  --scheduler-policy balanced \
  --kv-cache-limit memory \
  --kv-cache-extend off \
  --lossless-kv-compression off \
  --mtp-draft-tokens 7 \
  --mtp-adaptive-verification \
  --prefix-cache-memory 0 \
  --prefix-cache-disk /path/to/kv-disk \
  --prefix-cache-disk-limit 192G \
  --prefix-cache-max-age 168h \
  --prefix-cache-drain-on-shutdown=120s \
  --embedding-table-storage disk \
  --embedding-table-resident-scales \
  --embedding-table-cache-size 8GiB \
  --embedding-table-workers 2 \
  --offline
```

Wait for health and verify Vision + Observatory are live:

```bash
until curl -fsS http://127.0.0.1:8000/health >/dev/null; do sleep 2; done
curl -fsS http://127.0.0.1:8002/admin/observatory/info | jq .
```

*(Optional)* Start the fail-closed multi-pair Auto gateway on loopback `:8001` so live LoRA pushes automatically expose `-Ultra-Auto` alongside `-Auto`:

```bash
python3 warmind_alias_gateway.py \
  --host 127.0.0.1 --port 8001 \
  --upstream-url http://127.0.0.1:8000 \
  --stock-alias DeepSeek-V4.1-Flash-1214 \
  --warmind-alias DeepSeek-V4.1-Flash-1214-Uncensored \
  --auto-alias DeepSeek-V4.1-Flash-1214-Auto
```

---

### 4.7 Step 4 — Build & Launch the `0 B` VRAM Co-Located `autobrane-serve` Sidecar

Run this **on the Flare Rank 0 host** so heavy observatory RPCs stay on loopback (`127.0.0.1`):

```bash
git clone -b flare-integration https://github.com/hughmadden/Autobrane.git
cd Autobrane

# 1. Lean Flare-only CMake build (disables all 7 local GPU engines -> guaranteed 0 B local VRAM)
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
cmake --build build-flare --target autobrane-serve -j"$(nproc)"

# 2. Fetch the prebaked 10K · 256D Xenobrane & DeepSeek-V4.1 Autobrane packs (SHA-256 verified)
./scripts/fetch-prebaked-branes.sh --models deepseek
```

Create `~/.config/autobrane/config.yaml`:

```yaml
host: "127.0.0.1"          # Keep loopback-bound and tunnel via SSH from your desktop!
port: 8010
start_unloaded: false
auto_load: true
auto_think: true
startup_model: "deepseek"
display_vram_guard_gb: 0.0
os_ram_guard_gb: 4.0
data_dir: "/path/to/autobrane-data"
state_dir: "/path/to/autobrane-state"
probe_dir: "/path/to/autobrane-data/probes"
xenobrane_dir: "/path/to/autobrane-data/xenobrane"
lora_dir: "/path/to/loras"
tap_socket: "/tmp/autobrane-flare-taps.sock"

models:
  - id: "deepseek"
    family: "flare_deepseek_v4"
    display_name: "DeepSeek-V4.1"
    model_id: "DeepSeek-V4.1-Flash-1214"
    model_dir: "/path/to/autobrane-state/models/deepseek"
    autobrane_pack_path: "/path/to/autobrane-data/xenobrane/autobrane_packs/deepseek-frontier_xenobrane_10k_256d-autobrane.bin"
    steering_dir: "/path/to/autobrane-state/steering/deepseek"
    max_ctx: 1048576
    enable_spec: true
    enable_vision: true
    auto_think: true
    provider_aliases: ["deepseek", "flare", "flare_deepseek_v4", "DeepSeek-V4.1-Flash-1214"]
    extra:
      flare_url: "http://127.0.0.1:8000"
      flare_admin_url: "http://127.0.0.1:8002"
      flare_lora_slot: "0"
```

Launch `autobrane-serve` with `CUDA_VISIBLE_DEVICES=""` and `AUTOBRANE_DISABLE_LOCAL_GPU=1` (and omit `--gpus` if containerized):

```bash
CUDA_VISIBLE_DEVICES="" AUTOBRANE_DISABLE_LOCAL_GPU=1 \
  ./build-flare/apps/serve/autobrane-serve \
    --config ~/.config/autobrane/config.yaml \
    --port 8010 --load deepseek --no-hermes

# Verify health & 0 B VRAM
curl -fsS http://127.0.0.1:8010/health
```

---

### 4.8 Step 5 — Download & Hot-Reload `TinyERC3` (Zero Restart!)

Download the `65.26 MiB` `TinyERC3` adapter into Flare's `--lora-dir` directory:

```bash
hf download JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3 \
  --local-dir /path/to/loras/TinyERC3
```

Load, live-scrub `scale`, or cleanly unload `TinyERC3` either **from the Autobrane Studio LoRA Deck** or via Flare's loopback `/admin/loras` REST API while live traffic continues uninterrupted:

```bash
# 1. Hot-reload TinyERC3 across all TP ranks (~402 ms on TP4, 0 dropped streams)
curl -fsS -X POST http://127.0.0.1:8002/admin/loras \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "tinyerc3",
    "path": "/path/to/loras/TinyERC3",
    "slot": 0,
    "scale": 1.0,
    "alias": "DeepSeek-V4.1-Flash-1214-Ultra",
    "uncensored_alias": "DeepSeek-V4.1-Flash-1214-Ultra-Uncensored"
  }' | jq .

# 2. Live-scrub adapter scale (0.0 = bit-exact Stock, 0.5 = half, 1.0 = full; ~0.6 ms)
curl -fsS -X PATCH http://127.0.0.1:8002/admin/loras/tinyerc3 \
  -H 'Content-Type: application/json' \
  -d '{"scale": 0.5}' | jq .

# 3. Cleanly drain active requests, zero GPU slot buffers, and retire aliases (~2.1 ms)
curl -fsS -X DELETE http://127.0.0.1:8002/admin/loras/tinyerc3 | jq .
```

---

### 4.9 Step 6 — Build & Launch Native macOS (or Linux) Autobrane Studio

#### On macOS (Apple Silicon / Intel)

```bash
git clone -b flare-integration https://github.com/hughmadden/Autobrane.git
cd Autobrane
brew install qt   # Installs Qt6 (qmake6, Quick, QuickControls2, Widgets, Network, Svg, Test)

# Build native Autobrane.app (add --dmg to also bundle Qt frameworks into a distributable DMG)
./studio/bin/build-macos.sh --clean

# Optional: run Studio unit tests
QMAKE="$(command -v qmake6 || echo "$(brew --prefix qt)/bin/qmake6")"
mkdir -p studio/tests/build && cd studio/tests/build
"$QMAKE" ../autobrane_studio_tests.pro CONFIG+=release && make -j"$(sysctl -n hw.ncpu)"
./autobrane_studio_tests
```

> *Verified on Apple Silicon (`macOS 15.7.3`, `arm64`) with Homebrew **Qt `6.12.1`**: `./studio/bin/build-macos.sh --clean` builds `Autobrane.app` cleanly (0 `Q_OS_MAC` warnings) and `./studio/bin/test` passes **`25 passed, 0 failed, 1 skipped`** (Linux-only 43 KiB `AF_UNIX SOCK_DGRAM` test skipped on Darwin; `0` QML warnings). End-to-end live verification over SSH (`http://127.0.0.1:8010`) confirmed automatic 53.4 MB `GET /v1/autobrane/pack` caching, live `TinyERC3` hot-reload/scale scrubbing, all 8 Retina Studio captures in Section 3.1, and `< 2 s` `tap_subscribers: 0` teardown on close (`flare-integration` `48f573e930`+).*

#### Connect Securely Over SSH Tunnel & Launch Studio

```bash
# Terminal 1 (keep running — forwards local port 8010 to the Flare Rank 0 sidecar)
ssh -N -L 8010:127.0.0.1:8010 <flare-rank0-host>

# Terminal 2 (launch native macOS Autobrane Studio)
./studio/build/Autobrane.app/Contents/MacOS/Autobrane --api-url http://127.0.0.1:8010
```

*(On Linux desktops, build with `cd studio && ./bin/build` and launch `./studio/build/autobrane --api-url http://127.0.0.1:8010` over the same `ssh -N -L` tunnel.)*

---

### 4.10 Hardware Verification Receipts (Observability & Hot-Reload Primary)

#### A. Autobrane Tiers 1–3, Testing Suite & Hot-Reload Verification (`24/24` PASS, `0` GPU Errors)

| Subsystem | Verified Check | Measured Hardware Result |
|---|---|---|
| **Hot-Reload** | Live 4-GPU `TinyERC3` `POST /admin/loras` mid-decode | **`402.11 ms`**, **`0` dropped tokens** (`256/256` emitted) |
| **Hot-Reload** | Live scale `PATCH` (`1.0 / 0.5 / 0.0`) & `DELETE` | **`0.59–0.63 ms`** `PATCH`, **`2.09 ms`** `DELETE` (`404` tombstone) |
| **Hot-Reload** | `scale=0.0` Stock parity & `T=18` `wq_b` causal shift | **`26/26`** exact tokens; `patched_forward` parity `0.205` vs `0.203`; **`1.31`** max logit shift at `scale=1.0` |
| **Hot-Reload** | 4-alias KV isolation & slot `0→1` reuse / slot recycle | **`0/0/0/0`** cross-alias; **`3,972/3,972`** live slot `0→1` reuse; **`84,051/84,053` (`96.5 ms`)** NVMe cold-restart reuse; **`0`** stale recycle |
| **Tier 1** | Sidecar VRAM & live 8-tap `ITAP`/`ITOK` stream | **`0 B`** local VRAM; `8/8` finite tap slots; **`< 1 s`** idle teardown (`subs 1 → 0`) |
| **Tier 1** | Xenobrane 256D + 10k Autobrane pack / SelfIE / Affect | `mean_oob = 0.8405`; SelfIE **`190.8 ms`** (`"Social media platform"`); Affect **`SNR = 9.16`** (`702.7 ms`) |
| **Tier 1** | 19-layer Sculpt Locks + `branch_steer` + Lexotomy + LoRA | Sculpt **`79.1 ms`**; sustained `849.8 ms` / impulse `341.3 ms`; Lexotomy `" banana"` cleared; LoRA `280.3 / 2.2 / 2.5 ms` |
| **Tier 2** | Zero-output-token Decisions (Raw & PMI) + Auto-Think | **`output_tokens = 0`**, `valid_mass = 1.00`, PMI `8.95 → 0.0 → 4.22 ms` auto-invalidation; Auto-Think `0.25/low` vs `0.76/high` (`9.5 ms`) |
| **Tier 2** | Living Concept Library (`ξ`) + Activation-Guided Loom | `decompose` `13` pts, `harvest` `4` new, `knockout_verify` **`causal_ratio = 4.15`**; Loom `analyze`/`fork`/`to_autobrane`/`prune` PASS |
| **Tier 3** | Logit Lens + Jacobian 3 Modes + Swap + Race + Chain | Logit Lens `21` layers `" Paris"` (`550.6 ms`); Jacobian `LayerSpectrum` `σ = 3.65`, `TokenCausal` `6`-tok window proxy, unit-normalized `ConceptLogit`; Swap **`FULL = 1.13`, `256D = 1.04`, `OOB = 0.87`** *(non-additive)*; Logit Race **`err = 0.0043`**; Thought Chain `5` nodes / `5` edges |

#### B. Serving Sanity Check & Engineering History *(Collapsible Appendix)*

<details>
<summary><b>Delve deeper: Verified zero-overhead engine sanity check (Vision, Quality, KV capacity, speed & development phases)</b></summary>

*Confirming that compiling hot-reload + full 3-tier observability into Flare preserves Vision accuracy, quality, long-context capacity, and cluster speed (`4× NVIDIA DGX Spark GB10 TP4`, Vision ALWAYS ON, `ENABLE_KV_DISK=1`, `reasoning_mode="thinking"`, `reasoning_effort="high"`, `T=0.0`):*

- **Quality & Release Gates:** **`5/5`** strict release gates PASS (**`56/56`** Vision + Tools, `20/20` spoof rejection, DSpark `τ = 2.434 / 2.307`, `315,052`-token cold non-blocking prefill `478.4 ms` max pause); **`24/24`** paired Quality PASS (`8/8` Code, `8/8` Prose, `8/8` steering with `4/4` causal divergence, `0` CJK / `0` loops / `0` refusals).
- **Live KV Capacity:** **`17,927,680` tokens** (`140,060` pages = `59` whole `300k` / `55` whole `300k+16k` sessions allocated) in GPU UMA + **`192 GiB`** persistent NVMe (`293k` Stock cold-restart reload **`153.37 ms`** / `99.9993%`; `84k` `TinyERC3` `slot 0 → 1` reload **`96.52 ms`** / `99.9976%`; `0` CRC errors) + **`0 B`** Autobrane sidecar VRAM.
- **Zero Prefill Tax (`Stock` vs Active `TinyERC3`):** Cold Code `~30k/242k/293k` `10.19k / 11.09k / 11.18k` Stock vs `10.10k / 10.94k / 11.11k tok/s` `TinyERC3` (`~0.0%` tax); Cold Prose `~24k/190k/304k` `10.21k / 11.12k / 11.09k` vs `10.32k / 10.86k / 11.07k tok/s`.
- **Warm Agentic `~300k + 10k` Delta (`C=1` / `C=4` shared `~300k` prefix, `0` CJK):** Code Stock `1,136 ms` TTFT · `C=1 84.1` · `C=4 168.1 agg / 45.9 med` vs `TinyERC3` `1,307 ms` · `C=1 75.8` · `C=4 171.1 agg / 47.4 med tok/s`; Prose Stock `1,261 ms` · `C=1 75.1` · `C=4 151.2 agg / 39.6 med` vs `TinyERC3` `1,254 ms` · `C=1 66.0` · `C=4 168.1 agg / 42.8 med tok/s`. Short (`~80`-tok) Code `C=1/C=8` `90.7 / 271.5 wall (38.0 med)` Stock vs `91.2 / 299.2 (39.4 med)` `TinyERC3`; Prose `65.8 / 238.8 (30.6 med)` vs `61.5 / 223.9 (28.4 med)`.
- **Synthetic External Reference (`Local Inference Lab v0.9.2`, warm Stock):** Prefill `8k/64k/128k` `9.8k/11.2k/11.0k` srv; Decode `C=1` `67.8/68.5/73.3`, `C=8` `225.6/231.6/235.5`; `cc1` `106.7 med / 113.1 max` (`-4.7%` vs `112.0` non-overlay baseline due to idle graph-launch overhead, targeted next via CUDA 13.2+ Graph Conditional `IF` nodes).
- **Development Phases & Independent Audits:** Built across 4 independently audited phases (Phase 1 Hot-Reload Overlays → Phase 2 Observatory & `TapHub` → Phase 3 `FlareBackend` & macOS Studio → Phase 4 Hardware Qualification & Hardening: `wq_b` MXFP8 `scale_mma`, 1D RoPE geometry, native `blocks.<L>` loader, `32 MiB` Sculpt Locks body limit, slot-independent `PrefixHistory` canonicalization, `500 ms` tap keepalive, TP2 shape disambiguation, unit-normalized `ConceptLogit`, Darwin POSIX `fcntl` sockets, HTTP pack caching, and Apple Silicon Qt `6.12.1` verification + 8 live Retina captures). Next milestones: CUDA 13.2+ Conditional `IF` graph nodes and 4-independent-prefix `300k` `C=4`.

</details>

---

## 5. Attributions & Credits

This work builds directly on open-source contributions across the ML, inference-systems, and mechanistic-interpretability communities:

- **Mechanistic Interpretability Observatory & Studio:** **MLTQ** — [`MLTQ/Autobrane`](https://github.com/MLTQ/Autobrane) (`v0.1.0`, MIT License), including Xenobrane 256D Procrustes alignment, prebaked 10K · 256D Human Knowledge concept packs, Decision Lab, Auto-Think Router, Living Concept Library (`ξ`), Activation-Guided Loom, Causal Lens Suite, and Qt6 Quick Studio.
- **Demo Late-Layer Reasoning LoRA (`TinyERC3`):** **JordiHugging / ExamReflex** — [`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3) (`tiny-erc3-goldilocks-dpo`, Stage-3 Focal Same-Prompt Triplet DPO).
- **Base Frontier Model:** **DeepSeek AI** — [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
- **Inference Engine:** **NVIDIA Hyperflare Team** — [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (Ignition AOT compiler, Helios zero-Python Rust runtime, and Selene paged prefix cache).
- **Model Recipes & Benchmark Harness:** **Local Inference Lab** — [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) and the `LIL v0.9.2` benchmark suite.
- **Low-Precision CUDA Kernels:** **FlashInfer & `b12x` Contributors** — MXFP8, NVFP4, MLA, and MoE kernel infrastructure.
- **4-Stream Refusal-Escalation Steering:** **WARMIND Steering Sidecar Contributors** — multi-stream Sinkhorn mHC steering methodology and reference vectors.
- **Unified Hot-Reload, Runtime Observatory, `FlareBackend` & macOS Studio Integration:** Open-sourced on [`hughmadden/Autobrane`](https://github.com/hughmadden/Autobrane/tree/flare-integration), [`hughmadden/hyperflare-inference`](https://github.com/hughmadden/hyperflare-inference/tree/autobrane-overlays-20261223), and [`hughmadden/hyperflare-recipes`](https://github.com/hughmadden/hyperflare-recipes/tree/autobrane-overlays-20261223).
