# DeepSeek on four Radeon AI PRO R9700 GPUs

Select **R9700** as the platform, install the engine toolbox, then choose that engine in **Models** and **Server Mode**. Each engine uses its own pinned artifact set. The server screen shows the model, decoding mode, context and exact launch command before starting. Press Ctrl+C to stop the server and return to Cockpit.

| Engine | Curated model | Format | Four-GPU decoding profile |
| --- | --- | --- | --- |
| Affinity | DeepSeek-V4-Flash-0731, custom 2.875 bpw | Assembled `.aff` target and separate `.dspark.aff` | Speculative decoding disabled or DSpark; one active request; target experts in VRAM |
| hipfire | DeepSeek-V4-Flash-0731, MQ2R | Native `.mq2r` | Speculative decoding disabled; one active request; F32 KV cache |
| Strata | DeepSeek-V4.1-Flash-1017, GSQ-RCO IQ2_XXS 2.00 bpw | Four GGUF backbone shards, Engram and prepared native metadata | Speculative decoding disabled or DSpark; one active request; expert offload to RAM/SSD |
| Radiance | DeepSeek-V4.1-Flash-1214, IQ2_XXS + Vision (BF16) + DSpark (IQ4_NL) | Single pinned `.rad` container | Speculative decoding disabled or DSpark with five draft tokens; up to five concurrent requests; expert-tiered placement with a 60 GiB host pool |

The Affinity, hipfire and Strata profiles are text-only. Their server APIs and native timing protocols differ; use a benchmark's model, quantization, request count and cache methodology when comparing results. Low-bit model compression also affects quality. A generation rate alone does not establish quality equivalence.

## Affinity

**Models → Affinity → Download / Repair** downloads three ordered parts from [the 2.875 bpw repository](https://huggingface.co/neuromaniacmd/DeepSeek-V4-Flash-0731-affinity-2.875bpw), assembles `model-0731.aff`, and downloads the matched DSpark sidecar and [0731 tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731). Downloads are pinned to exact revisions. A complete assembled target is reused without downloading its parts again. Interrupted preparation leaves an existing target intact; downloaded parts remain available for another attempt.

The assembled target is 108,506,644,480 bytes and the DSpark sidecar is 7,549,747,200 bytes. A fresh download and assembly need approximately 209.2 GiB for retained parts, target, drafter and tokenizer, plus the container and optional growing prefix cache. The confirmation shows the additional space needed for the files currently missing.

**Server Mode → Affinity** uses all four cards, static expert placement, the native HTTP-v2 interface and one sequence. Select speculative decoding disabled or DSpark. Context starts at 8,192 tokens; the allocation includes 64 additional native KV positions. This profile does not enable concurrent slots or RAM/SSD target-expert streaming. Confirm full expert residency in startup output before using a larger context.

Prefix snapshots live under `.prefix-cache` in the selected Affinity model directory, with a 64 GiB limit. This cache stores attention state on disk. Model weights are mounted read-only and the cache has a separate writable mount. The API binds to localhost by default; the server's displayed port is published from the container.

## hipfire

**Models → hipfire → Download / Repair** downloads the pinned [DeepSeek-V4-Flash-0731 MQ2R](https://huggingface.co/hipfire-models/deepseek-v4-flash-0731) file, 82,191,359,851 bytes. This profile needs no GGUF conversion or assembled target.

**Server Mode → hipfire** launches the native `hipfire serve` command with four GPUs, the legacy F32 KV backend, a single batching lane and speculation disabled. Context starts at 8,192 tokens. The model is mounted read-only; `.hipfire-state` in the selected model directory holds writable runtime and kernel-cache files. The configured local model is used without fetching a remote model registry.

The four-GPU profile does not expose a DSpark selector. Its native full-prompt benchmark measurements should retain that methodology when presented alongside standard cached-history HTTP results.

## Strata

**Models → Strata → Download / Repair** downloads the pinned [GSQ-RCO backbone and Engram](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF), plus the matched DSpark drafter and small metadata sidecar from [the Unsloth repository](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF). The complete selected set is 256,816,889,805 bytes, approximately 239.2 GiB. All seven files are included in the displayed download total.

Then choose the R9700 Strata image and **Prepare for Strata**. Preparation creates tokenizer files, Engram lookup metadata, tensor offsets and the 2.00 bpw expert profile under `.prepared` in the model directory. It checks the resulting pack with the native executable. Original GGUF weights are mounted read-only; only the preparation output is writable. Preparation refuses to overwrite an existing pack.

**Server Mode → Strata** selects speculative decoding disabled or DSpark and defaults to an 8,192-token context. The HTTP wrapper uses all four GPUs, full six-expert routing, a single sequence and the upstream DeepSeek V4.1 chat/template implementation. The engine's `--tp 1` setting is part of this four-GPU placement recipe; it does not mean only one GPU is used. This model exceeds aggregate VRAM, so expert offload remains part of the configuration. Keep the pack and its source model directories together under the configured model root.

Choosing the Intel B70 platform instead restores Strata's separate Flash Next AtomicChat model, preparation and MTP controls.

## Radiance

**Models → Radiance → Download / Repair** downloads the pinned [IQ2_XXS + Vision + DSpark container](https://huggingface.co/AustinM731/deepseek-v4.1-flash-1214-iq2xxs-vision-dspark), revision `1db7300cffe4c42bd16411a8d2e978523df049bf`, 278,594,080,768 bytes. The single `.rad` file carries uniform IQ2_XXS routed experts, a BF16 vision tower, an IQ4_NL DSpark 5-token block drafter and an IQ4_NL Engram table streamed from NVMe.

**Server Mode → Radiance** uses all four cards with expert-tiered placement, a 60 GiB pinned host pool, 128 MiB GPU headroom, disk n-grams, a RAM-resident vision tower, FP8 KV cache, 4096 batched tokens and a 524,288-token default context. Select speculative decoding disabled or DSpark. DSpark uses five draft tokens with walk and suffix decoding, `min-p 0.02`, `temp 1.0`, `top-p 1.0`, `default-max-tokens 65536` and `RADIANCE_DS41_CHAIN=1` in the container environment. Radiance 2.10.1 bounds TP4 draft-chain rows at 32 per step, so concurrent requests are capped at five while drafting. The container's built-in YaRN scaling reaches the published 1,048,576-token window; explicit context values pass through unchanged.

The container requires Radiance 2.9 or newer, with 2.10.1 recommended for the native chat-template fix. The rolling `radiance-rocm-10.1` image bundled Radiance 2.6.0 as of 2026-12-17; rebuild the toolbox with 2.10.1 before serving this model.

A **2 R9700 GPUs · 512K · expert-tiered DSpark** profile derives the qualified allocation for two-card hosts: the same expert-tiered placement and DSpark recipe with a 128 GiB pinned host pool, because the ~130 GiB expert set that the four cards' 128 GiB VRAM partly holds must spill to host memory on 64 GiB of VRAM. The model owner qualified only the four-GPU configuration; this derivation needs roughly 160 GiB or more of system RAM, and placement plus the highest usable context must be confirmed on the host (see the remote-validation steps).
