# Qwen4-35B-A3B on one 24 GB GPU

A recipe for running [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B parameters, 3B active) entirely on **one 24 GB GPU**, using a 4-bit GGUF sized for the card and the model's own MTP draft head in 4-bit. Measured on an NVIDIA L4 and an RTX 4090.

- Model files: [Tensward/Qwen4-35B-A3B-Forge-GGUF](https://huggingface.co/Tensward/Qwen4-35B-A3B-Forge-GGUF) (two quantisations and the draft head)
- Engine: llama.cpp `b12980` with one small patch. The L4 build reported that version; the RTX 4090 build's version was not recorded.

## Quick start

```bash
bash scripts/build_llama_24gb.sh ./llama_build_24gb     # downloads the b12980 source (sha256-checked), applies the patch, builds for sm_89
export MODEL_DIR=/models/Qwen4-35B-A3B-Forge-GGUF       # the folder downloaded from the Hugging Face repo
```

Then start one of:

| Script | Card | For | Measured |
|---|---|---|---|
| `scripts/serve_4090_1user.sh` | RTX 4090 | one user, fastest | 206 tok/s |
| `scripts/serve_4090_many_users.sh` | RTX 4090 | many users at once | 14 streams, each above 50 tok/s |
| `scripts/serve_4090_mixed.sh` | RTX 4090 | mostly one to four users, bursts of more | 199 tok/s for one user, 117 each for four |
| `scripts/serve_l4_1user.sh` | L4 | one user, fastest | 83 tok/s |
| `scripts/serve_quality.sh` | any 24 GB | the file closest to the source | 58 tok/s on an L4 |

Each serves an OpenAI-compatible API on `127.0.0.1:8080`. Set `THREADS` to your physical core count. For an RTX 30-series card build with `CUDA_ARCH=86`.

Optional, and how the L4 was set for our runs: `echo never | sudo tee /sys/kernel/mm/transparent_hugepage/defrag`. It stops the kernel from pausing the server to compact memory for huge pages. It changes the whole machine and lasts until the next reboot.

## Network access

llama-server has no login of its own: anyone who can reach the port can use the model. The scripts listen on this machine only. To serve other machines, give a key file:

```bash
HOST=0.0.0.0 API_KEY_FILE=/etc/llama/keys.txt bash scripts/serve_quality.sh
```

The key file holds one key per line; keep it readable by the server's user only (`chmod 600`). Without `API_KEY_FILE` the scripts refuse a network address unless `ALLOW_OPEN=1` is set, which is for a port already protected by a firewall or a reverse proxy.

## How it fits

- **Everything on the GPU.** A stock 4-bit file with all experts (`UD-Q4_K_XL`, 23.0 GiB) does not fit the 22.0 GiB an L4 has free, so some experts go to the CPU and speed drops to 45 tok/s. The two files here are 19.4 and 18.1 GiB on the GPU.
- **The n-gram table stays on disk.** Shard 2 of each file holds only the 10.7 GiB n-gram embedding table. With `-lm none` llama.cpp reads the rows it needs; after our full L4 test run 265 MiB of it were in RAM.
- **Full-precision KV cache.** The model has ten full-attention layers, so a 64k f16 KV cache costs about 1.25 GiB. Only `serve_4090_mixed.sh` uses a q8_0 cache, which is how the draft head was run next to 16 slots.
- **The draft head.** The MTP head proposes the next tokens and the model checks them. The draft threshold must be 0 (`--spec-draft-p-min 0`): at 0.5 the L4 ran at 67.7 tok/s against 78.4, and the RTX 4090 at 126, below the 143 of no draft head. Sampling on the GPU (`--backend-sampling`) together with `--cache-ram 0` added a further 6% on the L4. On the RTX 4090 two draft tokens were fastest; on the L4 one and two were about equal (78.4 and 79.0, one run each, without GPU sampling). The 4-bit head is 1.01 GiB against 1.87 GiB for Q8_0.

## The patch

`02_spec_max_concurrency.patch` adds one environment variable, `LLAMA_SPEC_MAX_CONCURRENCY=N`. It switches the draft head off while more than N requests are being processed and back on when the load drops. It is off unless the variable is set; the scripts that use the draft head set it. On the L4 with four users at once, the total was 122.2 tok/s with the variable set to 2 and 89.6 with it set to 0 (one run).

## Measured on an RTX 4090

Hardware: one NVIDIA RTX 4090 24 GB (23.5 GiB free), driver 610.57.04, on a rented host: a 64-core CPU with the container limited to about 15 cores, and the server started under `taskset -c 0-31`. Speed file, llama.cpp with the same patch. Requests at temperature 0, 256 output tokens each. The three `serve_4090_*` scripts carry the flags of these runs; the scripts themselves were not started on an RTX 4090 from this kit's build. No stock file was run on this card, so the comparison here is the Speed file with and without the draft head.

One user (ten coding prompts):

| Setup | One user | First token | 13.3k-token prompt: first token / then decode |
|---|---|---|---|
| No draft head (four slots and one slot) | 151.1-151.6 tok/s | 161-164 ms | 1.56-1.62 s / 143.6-145.6 tok/s |
| Draft head, one token, four slots | 194.5 | 177 ms | 1.82 s / 192.0 |
| `serve_4090_1user.sh` (draft head, two tokens, one slot) | 206.0 ± 0.6 | 180-185 ms | 1.77 s / 205.3 ± 0.4 |

The last row is three runs; the first row is two setups with one run each, the second is one run. Two draft tokens add 36% over no draft head. Three and four tokens were slower (189.3 and 174.7 tok/s).

Many users at once (`serve_4090_many_users.sh`: no draft head, 16 slots; a different coding prompt per stream):

| Streams at once | Each stream: mean / slowest | All streams, wall clock | Rounds |
|---|---|---|---|
| 1 | 150.1 tok/s | 125.3 tok/s | 1 |
| 4 | 101.4 / 101.4 | 341.6 | 1 |
| 8 | 74.8 / 71.3 | 475.9 | 1 |
| 12 | 59.7 / 57.5 | 554.2 | 1 |
| 14 | 56.5 / 51.2 | 594.5 | 3 |
| 15 | 53.8 / 49.3 | 609.3 | 3 |
| 16 | 53.8 / 48.8 | 639.0 | 3 |

"Each stream" is the decode rate after the first token. "Wall clock" is all output tokens divided by the time from sending the requests to the last token, so it includes reading the prompts. A round is one batch of requests sent together; the three rounds ran one after another on the same server. Fourteen streams each stayed above 50 tok/s over three rounds; at fifteen the slowest stream was 49.3.

`serve_4090_mixed.sh` (draft head, one token, 16 slots, q8_0 KV cache where the table above used f16; one round per level): 199.1 tok/s for one user; 116.9 each for four (352.9 wall clock); 79.5 each for eight (452.7); 61.6 each for twelve (512.9). Against the table above, each stream decodes faster up to twelve streams, but the first token comes later, so on these 256-token answers the wall-clock total was lower from eight streams up.

## Compared with the DFlash2 draft model

[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) is a separate draft model of about 395M parameters for Qwen4-35B-A3B by RadixArk, built for SGLang. A community [GGUF conversion](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) runs it in llama.cpp with `--spec-type draft-dflash2`. Its Q8_0 file is 411 MiB; the 4-bit MTP head here is 1.01 GiB.

Same RTX 4090 and same Speed file as the target. The flags are the same apart from the draft ones and the differences noted below. Draft threshold 0 for both, as the conversion's card also advises. One user, ten coding prompts, one slot with a 32k context unless marked:

| Draft tokens | MTP head, 4-bit | DFlash2 Q8_0 |
|---|---|---|
| none | 151.6 tok/s | 151.6 tok/s |
| 1 | 194.5 (80% accepted) * | 165.6 (63%) |
| 2 | 206.0 ± 0.6 (61%; three runs, mean ± standard deviation) | 182.7 and 183.3 (50%; draft sampling on the GPU and on the CPU, one run each) |
| 3 | 189.3 (44%) * | 181.7 (38%) |
| 4 | 174.7 (33%) * | 180.0 (30%) |
| 5 | 160.4 (27%) * | 175.4 (25%) |
| 6 | 148.4 (23%) * | not run |
| 7 | not run | 165.4 (18%); the same at 10, 12 and 15 |

\* four slots with a 64k context. The MTP head at two tokens gave 205.7 ± 0.6 in that setup, so the slot count moves the result little.

- **Best of each:** the MTP head at two tokens (206.0) is 12% ahead of DFlash2 at two tokens (183.3). After a 13.3k-token prompt the two-token rates were 205.3 against 190.3-193.0 tok/s; DFlash2 did better there with three or four tokens (196.7-199.3).
- **Longer drafts:** from four tokens up DFlash2 is the faster of the two in this table. Its card recommends four; here four gave 180.0, two gave 183.3.
- **One prompt went the other way.** In the many-user test's one-stream level (a single prompt, 16 slots, two draft tokens), DFlash2 decoded at 214.9 tok/s with an f16 KV cache and the MTP head at 209.6 with q8_0.
- **Memory:** DFlash2 left 3,653 MiB of GPU memory free after load, the MTP head 3,183 MiB.

Sixteen slots, one draft token, one round per level. The MTP head ran with a q8_0 KV cache (f16 was not tried with it at 16 slots); DFlash2 and no draft head ran with f16. Batch size was 2048 for no draft head and 1024 for the two draft runs. DFlash2's draft sampling was on the CPU here; for one user that made no difference (182.7 on the GPU, 183.3 on the CPU):

| Streams at once | No draft head: each / wall clock | MTP head: each / wall clock | DFlash2: each / wall clock |
|---|---|---|---|
| 4 | 101.4 / 341.6 | 116.9 / 352.9 | 102.9 / 317.2 |
| 8 | 74.8 / 475.9 | 79.5 / 452.7 | 72.0 / 410.6 |
| 12 | 59.7 / 554.2 | 61.6 / 512.9 | 57.8 / 492.2 |

"Each" is the mean decode rate per stream after the first token; "wall clock" is all output tokens over the whole round. A second MTP run gave 112.9 / 348.5 at four streams. With two draft tokens DFlash2 gave 104.5 and 74.5 per stream at four and eight streams. Above twelve streams the MTP run switches its draft head off; a DFlash2 run with the same limit gave 542.9 and 569.1 wall clock at 14 and 16 streams, against 538.6 and 559.4.

What this does not show: DFlash2 was trained for SGLang with RadixArk's own target file, and the conversion's card pairs it with a stock `Q4_K_M` file on an Intel Arc Pro B70, where it reports a larger gain on code at four tokens than we measured. Here the target is our 4.01 bpw Speed file, on one card, with one set of prompts. Runs other than those marked are single. With either draft model, none of the ten answers at temperature 0 matched the no-draft answers.

## Measured on an L4

Hardware: GCP `g2-standard-16`, one NVIDIA L4 24 GB (22.03 GiB free), 8 cores / 16 vCPUs, 64 GB RAM. 64k context, four slots. The rows marked 6 Dec ran on the build this kit makes (`b12980` plus the patch), from a clean machine; that build gave the same ten answers as the 4 Dec build in each setup tested on both days.

| Setup | One user | Four users, wall clock | 13.3k-token prompt: prefill / then decode | Run |
|---|---|---|---|---|
| Stock `UD-Q4_K_XL`, all experts on the CPU (`--cpu-moe`) | 27.7 tok/s | 38.7 tok/s | 87.8 s / 26.7 tok/s | 4 Dec |
| Stock `UD-Q4_K_XL`, nine layers of experts on the CPU | 45.2 | 80.9 | 21.3 s / 42.9 | 4 Dec |
| Stock `UD-IQ4_XS`, all on the GPU | 58.8-60.6 | 125.3-127.5 | 5.5 s / 56.0 | 4 Dec |
| Speed file, no draft head | 58.8-59.8 | 128.6-128.8 | 5.6 s / 55.9 | 6 Dec, two runs |
| `serve_quality.sh` (Balanced, no draft head) | 57.9 | 125.4 | 5.6 s / 55.1 | 6 Dec |
| Speed + draft head, threshold 0.5 (the earlier line) | 67.7 ± 0.1 | 122.2 | 6.1 s / 64.4 | 6 Dec, three runs |
| `serve_l4_1user.sh` (Speed + draft head, threshold 0, GPU sampling) | 83.0 ± 0.1 | 130.0 | 6.2 s / 78.8 | 6 Dec, three runs |

`serve_l4_1user.sh` is 40% above the same file with no draft head for one user, and 1% above it for four. The earlier line measured 69.0 ± 0.9 on 4 Dec. The numbers for `serve_l4_1user.sh` come from a server started with the same flags by hand; the script itself was run on the GPU with the earlier flags.

The model files also carry the model's own draft head at Q8_0, and `--spec-type draft-mtp` without `-md` uses it. On the L4 at threshold 0.5 it gave 66.9 tok/s (three runs) against 67.7 for the separate 4-bit head, and left 750 MiB more GPU memory free. It was not measured at threshold 0 or on the RTX 4090. The Balanced file with it ran out of GPU memory at 64k context and four slots.

## Quality

**Distance from the Q8_0 file** (KL divergence on held-out code, lower is closer): stock `UD-IQ4_XS` 0.0131, Balanced 0.0123, Speed 0.0184. On prose: 0.0508, 0.0559, 0.0754. These were measured without the draft head. No task benchmark was run.

With the draft head on, answers at temperature 0 are not word for word the same as without it: none of the ten test answers matched, on either card. In both setups every token was the model's own first choice; the two setups compute slightly different probabilities for the same text. At the ten points where the answers first differ (L4), the token chosen with the draft head was the second choice without it, at 33% to 49%. Whether answer quality changes was not measured. For one user, each setup gave the same answers on every run.

## Credits

Qwen4-35B-A3B is by the Qwen team, Alibaba Group (Apache License 2.0). The source GGUF and MTP file are from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). llama.cpp is by the [ggml / llama.cpp authors](https://github.com/ggml-org/llama.cpp) (MIT License).
