# Soul file format

Imprint uses two versioned file formats:

1. **`.soul` cartridge (`imprint-cartridge/v1`)** — the portable, immutable ZIP archive for trained voice adapters served by `imprint chat`, `imprint serve`, and the OpenAI `/v1` API.
2. **Experimental hub soul (`imprint-hub-soul/v1`)** — a 1,024-byte base64 JSON coordinate vector (`data/imprints/soul.json`) used by the experimental 0-step cross-family hub and cold start.

## `.soul` cartridge (`imprint-cartridge/v1`)

A `.soul` file is an uncompressed (`ZIP_STORED`), deterministic ZIP archive validated by `src/imprint/cartridge.py` against `src/imprint/cartridge-v1.schema.json`. It contains **only** weights, strict manifest metadata, and an optional specimen card — never raw training text or conversation history.

### Allowed archive members

| Member | Required | Purpose |
| :--- | :--- | :--- |
| `manifest.json` | Yes | Format (`imprint-cartridge/v1`), `payload_kind`, pinned `base_model` and 40-hex `revision`, `portal` slot architecture, and byte-length + SHA-256 inventory for every other member. |
| `adapter.safetensors` | For `portal_full` | Float32 PorTAL tensors (`z_user`, `core.*`, `alignment.*`) with no free-text `__metadata__`. |
| `z_user.f32` | For `portal_linear_256` | Reserved 1,024-byte (256 × little-endian float32) latent payload for a shared base-model decoder (`decoder_sha256`). |
| `card.md` | Optional (≤64 KiB) | 8-question base-vs-soul specimen sheet generated after training. |
| `peft/adapter_config.json`, `peft/adapter_model.safetensors` | Optional pair | Pre-exported PEFT LoRA adapter for llama.cpp or vLLM. |
| `adapter.gguf` | Optional | Pre-converted GGUF LoRA adapter. |

Any undeclared archive member, symlink, encrypted entry, duplicate JSON key, non-finite weight, or SHA-256 mismatch is rejected before loading.

### CLI inspection and export (no MLX required)

```bash
imprint souls add wenna.soul --name wenna
imprint souls ls
imprint souls show wenna
imprint export wenna --llama-cpp ./wenna-peft
```

---

## Experimental hub soul (`imprint-hub-soul/v1`)

**A hub soul is a JSON file holding 256 little-endian float32 numbers (1,024 bytes) in base64, plus where they came from.** This section specifies version 1 of the experimental hub format, `imprint-hub-soul/v1`, as written to `data/imprints/soul.json` and returned in legacy workbench backups.

## Example

```json
{
  "format": "imprint-hub-soul/v1",
  "dim": 256,
  "dtype": "float32",
  "bytes": 1024,
  "data_b64": "AAAAAAAAAAAAAAAA…",
  "origin": "examples",
  "source_model_id": "mlx-community/Qwen3.6-35B-A3B-4bit",
  "calibration_tier": "88-persona+causal",
  "created_at": 1796375397.0035
}
```

`data_b64` is shortened here; a real one is 1,368 characters.

## Fields

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `format` | string | Always `imprint-hub-soul/v1` for this version. Readers must reject other values. |
| `dim` | integer | Number of values. Always `256` in v1. |
| `dtype` | string | Always `float32`. |
| `bytes` | integer | Size of the decoded data. Always `1024` in v1. |
| `data_b64` | string | Standard base64 of the 256 values as little-endian IEEE 754 float32. |
| `origin` | string | How the soul was made: `examples` (read from example replies on a model) or `cold_start` (predicted from 1 to 4 messages). |
| `source_model_id` | string | The model the soul was read on, or an empty string for a cold start. |
| `calibration_tier` | string | Which calibration made it. `88-persona+causal` is the full v0.2.0 bundle; `preview` marks souls from preview mode. |
| `created_at` | number | Unix time in seconds. |

The export (`GET /api/export/soul`) returns this full object including `data_b64` under `soul`; `GET /api/status` returns the same metadata without `data_b64`.

## What the numbers mean

The 256 values are coordinates in the hub's shared style space, in 4 slots of 64. Each slot comes from a different depth of the model: for Qwen3.6, layers 9, 19, 29 and 39. A coordinate means the same thing on every calibrated model family, which is what lets one soul steer several families.

The numbers mean nothing without the calibration bundle that defined the space. A soul made with the v0.2.0 bundle only works with that bundle.

## Reading a soul

```python
import base64, json
import numpy as np

soul = json.load(open("data/imprints/soul.json"))
assert soul["format"] == "imprint-hub-soul/v1"
z = np.frombuffer(base64.b64decode(soul["data_b64"]), dtype="<f4")
assert z.shape == (256,) and np.isfinite(z).all()
```

Imprint rejects a file whose format is not `imprint-hub-soul/v1`, or whose data does not decode to 256 finite values.

## Limits of v1

- **The calibration release isn't recorded.** `calibration_tier` names the kind of calibration, not the bundle version. A future bundle with a different space would need a new format version or a new field.
- **No signature or owner field.** Anyone with the file can use the voice. Treat a soul like a writing sample.
- **The trained adapter is a different file.** Souls from sleep consolidation live in `active_imprint.npz` and `portal_transfer.npz`, which are NumPy archives tied to the per-user generator. They are not covered by this format. See [Data folder](data-folder.md).
