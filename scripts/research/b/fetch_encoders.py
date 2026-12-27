"""Downloads the pretrained encoders at the revisions of the registry and compares every file with its SHA-256. Compute nodes of Ruche are offline, so this runs once on a
login node, which it only uses to copy files.

    python -B -m scripts.research.b.fetch_encoders [--registry configs/research/b/encoder_registry.yaml] [--only mantis dinov2 qwen3] [--check]

The files go to the cache of Hugging Face (`HF_HOME`). `--check` downloads nothing. No account and no token is needed or sent: the three models are public.
"""

import argparse
import sys
from pathlib import Path

from wp13_evidence import encoders, registry

ROOT = Path(__file__).resolve().parents[3]
OTHER = ["*.bin", "*.h5", "*.msgpack", "*.onnx", "*.ot", "onnx/*", "openvino/*", "*.gguf"]  # the same weights in other formats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", default=str(ROOT / "configs/research/b/encoder_registry.yaml"))
    p.add_argument("--only", nargs="+")
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    specs = {k: s for k, s in registry.encoder_registry(Path(a.registry)).items() if s.files}
    strange = set(a.only or ()) - set(specs)
    if strange:
        p.error(f"no pretrained encoder is called {', '.join(sorted(strange))}: there are {', '.join(specs)}")
    bad = 0
    for name in a.only or specs:
        s = specs[name]
        if not a.check:
            from huggingface_hub import snapshot_download
            snapshot_download(s.source, revision=s.revision, ignore_patterns=OTHER, token=False)
        try:
            print(f"fine   {name:<8} {s.source} at {s.revision[:12]}: {encoders._verified(s)}")
        except encoders.EncoderUnavailable as e:
            bad += 1
            print(f"WRONG  {name:<8} {e}")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
