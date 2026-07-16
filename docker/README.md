# Docker helpers

## MC-WER (scispacy + UMLS)

Use this on **macOS** (or anywhere) when native `nmslib` / scispacy fails.

```bash
# From repository root
./docker/run_mcwer_docker.sh
```

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or compatible engine). The first container run may download **~1 GB** for the UMLS linker cache.

Files:

- `Dockerfile.mcwer` — Python 3.10 + minimal pip deps + `en_core_sci_lg`
- `requirements-mcwer.txt` — no PyTorch / ASR stack
- `run_mcwer_docker.sh` — build + run with repo mounted at `/workspace`

Results are written to `logs/mc_wer_standalone/` on the host.
