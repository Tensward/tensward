# Inkling-2-Mini on a 16 GB GPU or a CPU

A recipe for running [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines fully on **one 16 GB GPU** (tested on a T4) or on **a CPU only**, using a 2-bit GGUF and stock llama.cpp.

- Model files: [Tensward/Inkling-2-Mini-2bit-GGUF](https://huggingface.co/Tensward/Inkling-2-Mini-2bit-GGUF)
  - `Inkling-2-Mini-R2C-Q2K-AllQ40-UnImat.gguf` (12.09 GB): for 16 GB GPUs
  - `Inkling-2-Mini-R2D-Q2K-Q20W-UnImat.gguf` (10.75 GB): for smaller GPUs and CPU
- Draft model (optional): `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` from [maternion/Inkling-2-Mini-DFlash2-GGUF](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF), a GGUF of [incoai's DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
- Engine: stock [llama.cpp](https://github.com/ggml-org/llama.cpp), b12849 or later. No patches are needed to run the files. (Our measured builds were near b12849 and also carried two open upstream PRs, #33130 and #33256, which only change the CPU-GPU offload path, not the full-GPU or CPU-only runs here.)

## Quick start

```bash
# 16 GB GPU: OpenAI-compatible API on 127.0.0.1:8080
MODEL_PATH=/models/Inkling-2-Mini-R2C-Q2K-AllQ40-UnImat.gguf bash scripts/serve_gpu_16gb.sh

# CPU only, with the draft model
MODEL_PATH=/models/Inkling-2-Mini-R2D-Q2K-Q20W-UnImat.gguf \
DRAFT_PATH=/models/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf \
bash scripts/serve_cpu_draft.sh
```

Both scripts expect `llama-server` on your `PATH` (or set `LLAMA_BIN_DIR`). Build llama.cpp with its default OpenMP: without it, our CPU runs with the draft model were half as fast.

## How it fits

The 8-bit file is 27.8 GB and does not fit on a 16 GB card. These files put the expert gate and up projections in Q2_K and keep the rest wider:

| Tensors | R2C | R2D |
|---|---|---|
| Expert gate and up projections | Q2_K | Q2_K |
| Expert down projections | Q4_0, all 24 layers | Q4_0 in layers 7-11 and 13-17; Q2_0 in the other 14 |
| Attention | Q8_0 | Q8_0 |
| Token embeddings / output | BF16 / Q6_K | BF16 / Q6_K |

The expert down projections are 1,152 wide, which is not a multiple of 256, so they cannot be Q2_K. Both files were quantized from [ggml-org's BF16 GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) with [Unsloth's importance matrix](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF). R2D's Q2_0 tensors used a weighted scale search in `llama-quantize` (our patch, not yet published); the file format is the standard Q2_0, so it runs on stock llama.cpp.

## Measured

**Answers.** 30 hard Python tasks with hidden unit tests and 24 hard tool-call tasks (multi-call, strict schema, abstention), written for this test, 3 seeds each, on one A100 40 GB (temperature 0.6, top_p 0.95, `--reasoning-effort low --reasoning-budget 1536`):

| File | Size | Hard Python (of 90) | Hard tool calls (of 72) | KLD vs Q8_0, coding / prose |
|---|---|---|---|---|
| Q8_0 (reference) | 27.82 GB | 60 | 62 | 0 / 0 |
| **R2C** | 12.09 GB | **58** | **62** | 0.044 / 0.057 |
| **R2D** | 10.75 GB | **58** | 60 | 0.069 / 0.100 |
| IQ4_NL (4-bit, for scale) | 17.63 GB | 65 | 64 | 0.009 / 0.008 |
| Unsloth UD-Q2_K_XL | 9.14 GB | 52 | 59 | 0.046 / 0.074 |
| ISTA GSQ-RCO Q2_K_XL | 9.79 GB | 58 | 61 | 0.060 / 0.080 |

On these tasks we could not tell R2C and R2D apart from 8-bit: the three seeds reuse the same tasks, so a difference of a few runs is within noise (the 4-bit file even scored above 8-bit). The scores come from copies made with the same recipe on our evaluation machines; we re-measured KL divergence on the published files themselves and it was within 1.3% of the values above.

**One NVIDIA T4 16 GB, fully on the card:**

| File | Prompt, 4,096 tokens | Reply (llama-bench) | Server reply: no draft → DFlash2 Q4 draft, 4 ahead |
|---|---|---|---|
| R2C | 528 tok/s | 33.2 tok/s | 30.5 → 35.9 tok/s |
| R2D | 454 tok/s | 30.9 tok/s | 30.7 → 35.4 tok/s |

The draft column is one server run of 8 prompts of 256 tokens with the DFlash2 Q4_K_M draft from the same repository.

**CPU only** (Xeon Sapphire Rapids, 11 cores, 22 threads): R2D replies at 14.5 tok/s and reads prompts at about 55 tok/s. With the DFlash2 Q8_0 draft (8 ahead), replies ran at 14.9-18.9 tok/s against about 14.1 without it in the same runs, depending on the prompt mix: the most on maths and JSON (up to about 27 tok/s), little on prose. Decode is fastest with `-t` set to the physical cores; prompts gain about 5% from `-tb` set to all threads.

All speeds were measured with one request at a time (`-np 1`) and `--reasoning-effort none`.

## Notes

- Do not pass `--reasoning-budget 0`: in our runs the model then looped on an empty thought. Use `--reasoning-effort` with a non-zero budget.
- A 32k context should fit on a 16 GB card with `-ctk q8_0 -ctv q8_0` (measured only with another file of similar size); the GPU script uses 16k by default.
- The files hold the text model only; the vision projector was not tested with them.
- On CPU with a draft model, prefer these files over IQ1/IQ2-heavy quants: in our runs the draft made those files slower (IQ4_NL still gained).

## Tested and not tested

- Tested: the quality numbers above (A100, `--reasoning-effort low --reasoning-budget 1536`, no draft); the speeds above (T4 and CPU, `--reasoning-effort none`, `-np 1`); KL divergence of the published files.
- Not run as-is: the two scripts in this folder. They combine the measured speed settings with the reasoning setting of the quality runs; with `--reasoning-effort low`, replies carry some thinking text, so tokens per second stay similar but answers take longer.

## Credits

Model: Thinking Machines (Apache-2.0). BF16 GGUF: ggml-org. Importance matrix: Unsloth. Draft model: incoai, GGUF by maternion. Engine: the ggml / llama.cpp authors. Quantization and measurements: Tensward. Full details are on the [model card](https://huggingface.co/Tensward/Inkling-2-Mini-2bit-GGUF).
