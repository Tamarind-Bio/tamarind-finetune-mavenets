import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AA = "ACDEFGHIKLMNPQRSTVWY"
HYDROPHOBIC = set("AVILMFWC")


def make_mave_tables(tmp: Path, length: int = 12, n_train: int = 80, n_valid: int = 24, seed: int = 1) -> tuple[Path, Path]:
    """A synthetic training and validation table (written by the test, never committed): id, sequence, fitness, where the
    fitness is the hydrophobic fraction plus noise, so a model can learn something from 80 rows."""
    rng = random.Random(seed)

    def table(n: int, name: str, prefix: str) -> Path:
        lines = ["mutant,sequence,score"]
        for i in range(n):
            seq = "".join(rng.choice(AA) for _ in range(length))
            fitness = sum(c in HYDROPHOBIC for c in seq) / length + rng.gauss(0, 0.03)
            lines.append(f"{prefix}{i},{seq},{fitness:.4f}")
        path = tmp / name
        path.write_text("\n".join(lines) + "\n")
        return path

    return table(n_train, "train.csv", "t"), table(n_valid, "valid.csv", "v")
