"""Stage 2 import + tiny normalisation smoke test for Wing's NeMo path.

Mirrors dataset_prepare/custom_dataset.py lines 23-24 and 99-100:
    from nemo_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer
    from nemo_text_processing.text_normalization.normalize import Normalizer
    itn = InverseNormalizer(lang='en')
    tn = Normalizer(lang='en', input_case='cased')
"""

import sys
import time

print("=" * 70)
print("Stage 2 NeMo / pynini local restoration test")
print("=" * 70)
print(f"Python: {sys.version}")

try:
    import pynini
    print(f"pynini       : OK ({pynini.__version__})")
except Exception as e:
    print(f"pynini       : FAIL -> {type(e).__name__}: {e}")
    sys.exit(1)

try:
    import nemo_text_processing
    print(f"nemo_text_processing : OK ({getattr(nemo_text_processing, '__version__', 'unknown')})")
except Exception as e:
    print(f"nemo_text_processing : FAIL -> {type(e).__name__}: {e}")
    sys.exit(1)

print()
print("--- Building Normalizer / InverseNormalizer (Wing's pair) ---")

t0 = time.time()
try:
    from nemo_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer
    from nemo_text_processing.text_normalization.normalize import Normalizer
except Exception as e:
    print(f"Top-level imports failed: {type(e).__name__}: {e}")
    sys.exit(1)
print(f"Imported InverseNormalizer + Normalizer in {time.time()-t0:.2f}s")

t0 = time.time()
try:
    itn = InverseNormalizer(lang="en")
    tn = Normalizer(lang="en", input_case="cased")
except Exception as e:
    print(f"Build failed: {type(e).__name__}: {e}")
    raise
print(f"Built in {time.time()-t0:.2f}s")

ref = "Patient takes 5 mg aspirin."
hyp = "patient takes five milligram aspirin"

print()
print("--- Forward normalisation (text -> spoken form) via Normalizer ---")
print(f"input  reference : {ref!r}")
t0 = time.time()
ref_norm = tn.normalize(ref, verbose=False)
print(f"output            : {ref_norm!r}  ({time.time()-t0:.2f}s)")

print()
print("--- Inverse text normalisation (spoken -> written) via InverseNormalizer ---")
print(f"input  hypothesis: {hyp!r}")
t0 = time.time()
hyp_itn = itn.inverse_normalize(hyp, verbose=False)
print(f"output            : {hyp_itn!r}  ({time.time()-t0:.2f}s)")

print()
print("All steps completed successfully.")
