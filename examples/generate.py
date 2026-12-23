"""Generate from a trusted local GPT-2 directory on the selected device."""

import argparse
from pathlib import Path

from infergrain import InferenceEngine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--prompt", default="Artificial intelligence is")
    args = parser.parse_args()
    engine = InferenceEngine.from_pretrained(args.model, use_kv_cache=True)
    result = engine.generate(args.prompt, max_new_tokens=16)
    print(args.prompt + result.text)
    print(engine.device, result.stats)


if __name__ == "__main__":
    main()
