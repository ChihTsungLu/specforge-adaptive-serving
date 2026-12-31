"""Share of vanilla output tokens that the draft's reduced vocabulary can express.

    python scripts/vocab_coverage.py <t2d mask .npy> <results dir>

The mask is the draft checkpoint's ``t2d`` tensor: one flag per target token. A token
outside it can never be drafted, whatever the draft has learned.
"""

import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from adaptive_serving.config import REPO_ROOT, ExperimentConfig


def is_cjk(text):
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def main():
    mask = np.load(sys.argv[1]).astype(bool)
    target = ExperimentConfig.load(REPO_ROOT / "configs" / "baseline.yaml").target
    tokenizer = AutoTokenizer.from_pretrained(target.repo, revision=target.revision)
    vocab = [i for i in range(len(tokenizer)) if is_cjk(tokenizer.decode([i]))]
    print(f"draft vocabulary: {mask.sum()} of {mask.size} tokens; "
          f"{mask[vocab].sum()} of {len(vocab)} tokens with Chinese characters")  # fmt: skip
    for path in sorted(Path(sys.argv[2]).glob("*-c1-vanilla-r0/requests.jsonl")):
        ids = []
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["phase"] == "timed" and record["ok"]:
                ids += tokenizer.encode(record["output_text"], add_special_tokens=False)
        covered = mask[ids].mean()
        print(f"{path.parent.name}: {covered:.1%} of {len(ids)} output tokens can be drafted")


if __name__ == "__main__":
    main()
