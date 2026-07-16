# Standalone MC-WER (Wing path)

Outputs from `scripts/run_mc_wer_standalone.py` land here — **separate** from `logs/primock57_smoke_test/`.

## When this works

- **Linux x86_64** (or Docker `linux/amd64`) with a full `pip install -r requirements.txt` (or equivalent), including **`scispacy`**, **`nmslib-metabrainz`**, and **`en_core_sci_lg`**.
- First-time setup may download the **UMLS** knowledge base for the `scispacy` linker (large; follow [scispaCy entity linking](https://github.com/allenai/scispacy)).

## On success

- `mc_wer_results.json` — WER/CER + MC-WER rows (overall + disease/medication/procedure groups).
- `tagged_row.csv` — one-row DataFrame with concept columns.
- `stats_ref.json` / `stats_pred.json` — `get_medical_term_stats` summaries.

## On failure (e.g. macOS arm64)

- `blocker.json` — error type and traceback tail.
- No fabricated MC-WER values.

## Run (native Linux)

```bash
cd /path/to/ASR_Core20Plus5
python scripts/run_mc_wer_standalone.py
```

Optional: `--ref path --pred path --config path`.

## Run (Docker — recommended on macOS)

From repo root:

```bash
./docker/run_mcwer_docker.sh
```

Or manually:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.mcwer -t asr-mcwer:latest .
docker run --rm --platform linux/amd64 -v "$(pwd):/workspace" -w /workspace asr-mcwer:latest \
  python scripts/run_mc_wer_standalone.py
```

- **Apple Silicon:** `linux/amd64` avoids many arm64 wheel edge cases; override with `DOCKER_PLATFORM=linux/arm64` if you prefer native arm.
- **First run:** the UMLS linker may download **~1 GB** into the container (ephemeral unless you add a volume for the cache).
