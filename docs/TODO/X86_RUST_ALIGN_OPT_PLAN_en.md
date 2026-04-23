# x86 Rust Align Optimization Plan

## Current Conclusion

- The current workspace's vendored Rust backend has converged to a Linux/x86_64 path closer to upstream `huanglizhuo/QwenASR`:
  - `release`
  - `RUSTFLAGS="-C target-cpu=native"`
  - `BLAS/OpenBLAS`
  - x86_64 defaults to `BF16` decode
- The only intentional deviations fall into two categories:
  - `SharedQwenModel` / shared model cache
  - Neutral `ffi` feature (`macos-ffi` retained only as a compatibility alias)

## Upstream Reference

- upstream repo: `https://github.com/huanglizhuo/QwenASR`
- inspected commit: `4e85a19b05f034e106a345d279c68f50df718ab8`

## Local Machine Environment

- CPU: `Intel Core i5-13600KF`
- visible CPUs: `14`
- memory: user reported `G.SKILL DDR5-6400`

## Validated Benchmarks

Audio:

- `/opt/funasr-api/temp/test_assets/podcast_demo_2min_16k.wav`
- duration: `120s`

### Decode Path Comparison (runtime concurrency = 4)

`INT8 decode`

- total: `173.42s`
- asr: `54.69s`
- align: `118.74s`
- rtf: `1.4452`

Source:

- `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_int8.json`

`BF16 decode`

- total: `125.87s`
- asr: `46.40s`
- align: `79.47s`
- rtf: `1.0489`

Source:

- `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_bf16.json`

Conclusion:

- On this x86_64 machine, `BF16 decode` is significantly better than `INT8 decode`
- Therefore the x86_64 default decode path should remain `BF16`

### Converged Default Path Benchmark

Source:

- `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_default_after_converge.json`

Results:

- `runtime concurrency = 4`
  - total: `131.77s`
  - asr: `51.54s`
  - align: `80.23s`
  - rtf: `1.0981`
- `runtime concurrency = 14`
  - total: `128.25s`
  - asr: `57.12s`
  - align: `71.13s`
  - rtf: `1.0688`

Conclusion:

- The current main bottleneck remains `align`
- `align_sec` is significantly greater than or close to `asr_sec`
- The optimal value for `runtime concurrency` is not stable, indicating the issue is not simply thread count, but specific access patterns and kernel behavior in particular phases

## Why Not Continue Defaulting to INT8

- The upstream README's main path description for Linux/x86_64 is `BLAS + AVX2/FMA`
- In current local testing, `INT8 decode` is significantly slower than `BF16 decode`
- This indicates the main bottleneck on this machine is not just weight bandwidth, but rather:
  - Effective bandwidth utilization of INT8 kernels on x86_64
  - Cache / data layout
  - Implementation maturity differences

## Deviations That Still Need to Be Retained

### 1. Shared Model Cache

File:

- `/opt/funasr-api/vendor/qwenasr/crates/qwen-asr/src/context.rs`

Purpose:

- Reuse read-only model weights in multi-runtime / multi-worker scenarios
- Avoid each runtime repeatedly mmap-ing / holding a complete set of weights

### 2. ffi Feature

Files:

- `/opt/funasr-api/vendor/qwenasr/crates/qwen-asr/Cargo.toml`
- `/opt/funasr-api/vendor/qwenasr/crates/qwen-asr/src/lib.rs`
- `/opt/funasr-api/Dockerfile.cpu`

Purpose:

- Stop relying on the inaccurately named `macos-ffi` for Linux CPU integration
- Retain the compatibility alias to avoid breaking existing scripts immediately

## Align Hotspot Breakdown Plan

### Phase 1: Phase-Level Profiling

Status: Completed

Goal:

- First confirm where the main time consumption in `align` actually falls

Locations:

- `/opt/funasr-api/vendor/qwenasr/crates/qwen-asr/src/align.rs`
- `/opt/funasr-api/vendor/qwenasr/crates/qwen-asr/src/decoder.rs`

Phases to break out:

- `mel_spectrogram`
- `encoder.forward`
- `input_embeds build`
- `decoder_prefill_logits`
- `timestamp argmax extract`
- `fix_timestamps`

Acceptance:

- Output a stable phase-level timing table on the 2-minute sample

Actual Results:

- Artifacts:
  - `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_align_profile.json`
  - `/opt/funasr-api/temp/test_logs/qwen_rust_runtime_concurrency_2min_align_profile.stderr`
- Conclusion:
  - The main hotspot in `align` clearly falls in `decoder_prefill_logits`
  - `final rms_norm` and `lm_head projection` are not the main issues

### Phase 2: decoder_prefill_logits Internal Breakdown

Status: Completed

If `decoder_prefill_logits` is the main hotspot, continue breaking down:

- `decoder_prefill`
- final `rms_norm`
- `lm_head projection`

Purpose:

- Determine whether the slowdown is in decoder prefill or the final classification head projection

Actual Results:

- Artifacts:
  - `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_align_breakdown.json`
  - `/opt/funasr-api/temp/test_logs/qwen_rust_runtime_concurrency_2min_align_breakdown.stderr`
- Conclusion:
  - The real major cost is `decoder_prefill`
  - For long segments (`seq_len=1801`), `attention_ms` accounts for the vast majority of `decoder_prefill`
  - Key samples:
    - `decoder_prefill total_ms=79280.78`
    - `attention_ms=73769.91`
    - `qkv_ms=1336.33`
    - `gate_up_ms=1866.68`
    - `down_proj_ms=955.94`

### Phase 2.5: Failed Attempt Record

Status: Completed and rolled back

Attempt:

- Pre-materialize F32 weights for x86_64 prefill to avoid repeated `BF16 -> F32` conversions during each `align`

Result:

- No stable benefit for long segment `decoder_prefill`, and regression observed
- This path has been rolled back and is not retained in the mainline code

Conclusion:

- The current bottleneck is not simple BF16 weight conversion
- The more direct issue is the algorithm path for multi-token causal attention

### Phase 3: Targeted Optimization for Hotspot Phase

Status: First round completed

Based on profiling results, select one direction by priority:

1. If hotspot is in `input_embeds build`
   - Reuse fixed prefix/suffix embeddings
   - Reduce per-token small chunk copying
   - Lower repeated construction overhead per align segment

2. If hotspot is in `decoder_prefill`
   - Check actual hotspots in `BF16 matvec / attention / swiglu`
   - Optimize parallelism granularity or data layout

3. If hotspot is in `lm_head projection`
   - Prioritize optimizing the `BF16` classify head path
   - Avoid worthless full-block materialization
   - But only proceed if profiling proves it's the main hotspot

4. If hotspot is in post-processing
   - Streamline `fix_timestamps`
   - Reduce `Vec/String` allocations

### Phase 3 Implementation Results

This round actually implemented:

- File:
  - `/opt/funasr-api/vendor/qwenasr/crates/qwen-asr/src/kernels/mod.rs`
- Changes:
  - Added a long-sequence dedicated batched path for BLAS multi-token causal attention
  - Only enabled when `seq_q >= 256`
  - Changed from "2 small GEMMs per head, per row" to:
    - 1 `Q @ K^T` per head
    - Row-level causal softmax
    - 1 `softmax @ V` per head

### Phase 3 Regression Results

Source:

- Post-optimization benchmark:
  - `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_after_attention_opt.json`
- Post-optimization profiling:
  - `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_attention_opt_profile.json`
  - `/opt/funasr-api/temp/test_logs/qwen_rust_runtime_concurrency_2min_attention_opt_profile.stderr`

Key comparison:

- Previous default path (2-minute sample, baseline file):
  - `total=128.25s`
  - `asr=57.12s`
  - `align=71.13s`
- After optimization:
  - `total=76.46s`
  - `asr=45.32s`
  - `align=31.14s`
  - `rtf=0.6372`

Attention hotspot change:

- Long segment `seq_len=1801`
  - Before optimization:
    - `decoder_prefill total_ms=79280.78`
    - `attention_ms=73769.91`
  - After optimization:
    - `decoder_prefill total_ms=16625.88`
    - `attention_ms=9981.88`

Conclusion:

- On this i5, the main issue in `align` has converged from "attention clearly out of control" to "attention remains the primary hotspot, but reduced to an acceptable level"
- This round of optimization is effective and should be retained

## Phase 4: FFN Path Continued Convergence

Status: First round completed, effective portions retained

Actions this round:

- File:
  - `/opt/funasr-api/vendor/qwenasr/crates/qwen-asr/src/decoder.rs`
- Changes:
  - Materialize shared F32 weights only for x86_64 `BF16 prefill` FFN path
  - Scope includes only:
    - `gate_up_fused`
    - `down_weight`
  - `QKV` and `O-proj` not included for now

Regression data:

- Without profiling:
  - `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_after_ffn_opt.json`
  - `total=58.61s`
  - `asr=29.50s`
  - `align=29.11s`
- With profiling:
  - `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_ffn_opt_profile.json`
  - `total=62.07s`
  - `asr=32.15s`
  - `align=29.92s`

Comparison with previous attention-only profiling:

- attention-only:
  - `total=64.58s`
  - `align=30.86s`
- FFN-opt:
  - `total=62.07s`
  - `align=29.92s`

Long segment hotspot comparison (`seq_len=1801`):

- Before FFN-opt:
  - `attention_ms=9981.88`
  - `gate_up_ms=2080.10`
  - `down_proj_ms=1183.64`
- After FFN-opt:
  - `attention_ms=9660.15`
  - `gate_up_ms=2210.39`
  - `down_proj_ms=1166.96`

Conclusion:

- FFN this round is not a "big gain", but `align_sec` still shows a small decrease
- The benefit is not as overwhelming as the attention optimization, more like a small convergence
- Can be retained for now, but not worth continuing to expand complexity in the same direction

## Phase 5: QKV / O-proj Experiment and Rollback

Status: Completed and rolled back

Attempt:

- Further materialize shared F32 weights for `QKV` and `O-proj` in prefill

Regression data:

- Experimental version:
  - `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_after_qkv_opt.json`
  - `total=63.12s`
  - `align=30.07s`

Conclusion:

- Compared to the FFN-opt version, no net benefit formed
- Therefore this path has been rolled back and is not retained in the mainline code

## Phase 6: Two Attention Refinement Experiments

Status: Completed and rolled back

### Experiment A: Query-Block Batched Attention

Attempt:

- Changed long-sequence batched causal attention from "entire segment at once `QK^T` / `SV`" to chunked execution by query block

Result:

- `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_after_attention_block_opt.json`
- `total=79.18s`
- `align=33.40s`

Conclusion:

- This path shows no benefit under the current i5 + OpenBLAS combination
- The additional scheduling overhead from increased GEMM count exceeded the small-block cache benefits
- Rolled back

### Experiment B: Raise Batched Switching Threshold to 512

Attempt:

- Only change `BATCHED_CAUSAL_ATTENTION_THRESHOLD`
- Let medium-length sequences continue on the row-wise path, only handing longer sequences to the batched path

Result:

- `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_after_attention_threshold512.json`
- `total=74.49s`
- `align=30.42s`

Conclusion:

- No benefit compared to the current mainline optimal version either
- Indicates the current threshold `256` is not the main issue
- Restored to `256`

## Phase 7: K/V Block + Online Softmax Experiment

Status: Completed and rolled back

Attempt:

- Replace only the long-sequence batched attention path
- Changed to online softmax with streaming accumulation by `K/V` block
- Short-sequence and single-token paths completely untouched

Goal:

- No longer materialize the entire `scores` block at once
- Reduce large matrix memory pressure
- Observe whether `attention_ms` for long segments can be further reduced

Result:

- `/opt/funasr-api/temp/test_assets/qwen_rust_runtime_concurrency_2min_after_kvblock_online_softmax.json`
- `total=74.11s`
- `align=30.33s`

Conclusion:

- The current implementation does not outperform the mainline optimal version
- On this machine, the additional block loop and online softmax merge overhead exceeded the benefits from reducing the large `scores` matrix
- Rolled back

## Current Assessment

- The most valuable and validated-effective optimizations remain:
  - Long-sequence batched causal attention
  - FFN selective F32 materialization
- Expanding further to `QKV/O-proj` is temporarily not cost-effective
- Query-block-ization and batched threshold tuning are also not cost-effective for now
- `K/V block + online softmax` is not cost-effective in the current implementation form
- Subsequent assessment should prioritize looking at:
  - `align_sec`
  - `decoder_prefill` profiling
  - Especially hotspot changes under long `seq_len`

Supplement:

- `asr_sec` fluctuates significantly more than `align_sec` across multiple regressions
- Therefore when evaluating optimization effectiveness subsequently,不应只盯总耗时 (should not only stare at total time), should prioritize `align` profiling

## Things Not to Do For Now

- Do not change the x86_64 default path back to `INT8 decode`
- Do not continue with `align` structural rewrites without profiling support
- Do not blindly tune around `runtime concurrency` count

## Next Steps Execution Order

1. Retain the current batched causal attention path, continue observing stability under different long segments
2. Retain FFN selective F32 materialization, continue observing its stable benefits
3. If further optimization is needed, prioritize looking at:
   - More aggressive algorithm-level `attention` changes, such as online softmax by `K/V` block
   - Then `qkv_ms + gate_up_ms + down_proj_ms`
4. If continuing to dig deeper subsequently, consider:
   - Block-ization of batched attention to reduce instantaneous memory of large score matrices
   - Further convergence of projection layers within `decoder_prefill`
5. Maintain the same 2-minute sample for continuous regression to avoid mistaking regression for optimization again
