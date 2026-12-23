"""Write the synthetic train/val/test CSVs used in the README and CI."""
from pathlib import Path

from intentroute.data import ambiguous, synthetic, write_csv

here = Path(__file__).parent
write_csv(here / "train.csv", synthetic(40, seed=1))
write_csv(here / "val.csv", synthetic(25, seed=2) + ambiguous(seed=2))
write_csv(here / "test.csv", synthetic(25, seed=3) + ambiguous(seed=3))
print("wrote train.csv, val.csv, test.csv")
