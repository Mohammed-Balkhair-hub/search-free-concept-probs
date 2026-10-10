"""Mirror models.yaml, datasets.yaml, concepts.yaml and gates.yaml into base.yaml.

`configs/base.yaml` repeats those four blocks and `tests/test_config.py` asserts
the copies are equal, so run this after editing a dedicated config file by hand.
`scripts/build_manifests.py` calls the same helper when it records a hash.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probepipe.config.loader import repo_root
from probepipe.data.config_record import mirror_into_base


def main() -> None:
    changed = mirror_into_base(repo_root())
    print("synced: " + (", ".join(changed) if changed else "nothing to do"))


if __name__ == "__main__":
    main()
