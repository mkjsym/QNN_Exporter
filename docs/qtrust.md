# Q-Trust target export

Q-Trust prunes the prompt KV cache on the phone: after the prompt prefill the runner keeps a fixed budget of prompt
keys per (layer, KV head) and verifies on a second, much shorter graph. The DFlash draft can keep a budget of prompt
rows as well and then runs on a short-context draft graph. The runtime is in MobiSpec.cpp
(`examples/speculative-dflash-qnn-npu`, `QTRUST_TARGET_BUDGET`, `QTRUST_DRAFT_BUDGET`). This page covers the
exports they need.

## What the patch adds

`patch/qtrust.patch` applies on top of `patch/apply.sh`. It adds five environment variables. With none of them
set, the export is the same as without the patch.

| variable | effect |
|---|---|
| `QTRUST_Q_OUT=1` | the prompt graph (`prefill_forward`) also outputs every layer's post-RoPE attention queries, `[1, n_heads, prefill_ar_len, head_dim]` |
| `DECODE_AR_LEN=<rows>` | `kv_forward` takes that many rows per call instead of 1 (the verify block) |
| `DECODE_CONTEXT_LEN=<n>` | `kv_forward` gets its own n-wide context (n - rows KV slots); the prompt graph keeps `--max_context_len` |
| `QNN_ROPE_LEN=<positions>` | rows of the rotary table; required with `DECODE_CONTEXT_LEN` and `DRAFT_CONTEXT_LEN`, since positions keep counting from the prompt |
| `DRAFT_CONTEXT_LEN=<n>` | DFlash drafts only: the exported draft graphs get an n-wide context (n - `n_inject` - block KV slots); calibration keeps `--max_context_len` |

`DECODE_CONTEXT_LEN` refuses to export unless `QNN_ROPE_LEN >= max_context_len - prefill_ar_len + DECODE_CONTEXT_LEN`.
Both graphs come from one calibration, so they share their KV encodings, which the runner checks.

`DRAFT_CONTEXT_LEN` refuses to export unless `QNN_ROPE_LEN >= max_context_len`. A pruned draft cache keeps prompt
rows at their own positions, so the draft is calibrated on the long context and only the exported graphs are short.

## Apply

```bash
./patch/apply.sh $EXECUTORCH_ROOT
python3 patch/apply_qtrust.py $EXECUTORCH_ROOT            # --check, --reverse
```

It can be combined with the Qwen3-VL extension (`patch/apply_vlm.py`) in either order.

## Export

Qwen3-4B with the ordinary `qwen3-4b` entry: a 256-row prompt graph on a 1280 context (1024 prompt keys) and an
8-row verify graph on a 288 context (280 KV slots).

```bash
cd $EXECUTORCH_ROOT
QTRUST_Q_OUT=1 DECODE_AR_LEN=8 DECODE_CONTEXT_LEN=288 QNN_ROPE_LEN=1312 \
python examples/qualcomm/oss_scripts/llama/llama.py --decoder_model qwen3-4b --model_mode hybrid \
  --prefill_ar_len 256 --max_context_len 1280 --soc_model SM8750 --build_folder build-android \
  --artifact $ART --compile_only --calib_samples $QNN_EXPORTER/data/calib_specbench.json \
  --prompt "Once upon a time"
scripts/extract_context.sh $ART $CTX 6 params.json
```

Sizing for the runner:

- `DECODE_AR_LEN` >= the DFlash block the runner verifies (8 for the 4B DFlash draft).
- `DECODE_CONTEXT_LEN - DECODE_AR_LEN` >= `QTRUST_TARGET_BUDGET + -n + DECODE_AR_LEN`. The 288 context above holds a
  budget of 128 with `-n 128`.
- The prompt graph's context bounds the prompt length, as without Q-Trust.

## Draft export

The stock Qwen3-4B DFlash draft with a 416-wide context (392 KV slots), calibrated on a 4096 context:

```bash
DRAFT_CONTEXT_LEN=416 QNN_ROPE_LEN=4608 CTX=4096 SOC_MODEL=SM8750 \
  ./scripts/export_draft.sh qwen3-4b-dflash $ART /work/hidden_4b.pt
scripts/extract_context.sh $ART $CTX_DIR 1 params_draft.json
```

Sizing for the runner:

- `DRAFT_CONTEXT_LEN - n_inject - block` >= `QTRUST_DRAFT_BUDGET + -n + block`. The 416 context above holds a draft
  budget of 256 with `-n 128` and the 8-row block.
- `QNN_ROPE_LEN` >= the longest prompt + `-n` + block: the draft's positions are the prompt's.
- One draft graph serves every prompt length up to that bound; the budget, not the prompt, sets its size.

## Checks

On ExecuTorch 88a5f60543 with `patch/apply.sh`, Qwen3-0.6B hybrid export (`--prefill_ar_len 32
--max_context_len 512`, `data/calib_specbench.json`):

- With none of the variables set, the `.pte` is byte-identical to the export without this patch, apart from the
  8-byte creation timestamp the QNN backend writes into each delegate header.
- With `QTRUST_Q_OUT=1 DECODE_AR_LEN=8 DECODE_CONTEXT_LEN=160 QNN_ROPE_LEN=640` the prompt graph has 28 query outputs
  `[1, 16, 32, 128]` (UFIXED_16) and `kv_forward` is 8 rows on a 160 context. Two exports are byte-identical apart
  from the timestamp.
- Every dequantize reading the query's quantize node carries that node's calibrated encoding. The calibration graph
  has no query output, so the encoding override pairs a quantize node's readers by whether they lead to a graph
  output; pairing by position gave the calibrated encoding to the output branch and left the attention input on the
  prompt graph's placeholder calibration.
- `patch/apply_qtrust.py` and `patch/apply_vlm.py` apply and revert cleanly in either order.
