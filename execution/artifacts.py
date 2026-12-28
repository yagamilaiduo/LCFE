from pathlib import Path
import numpy as np


class TrainingArtifacts:
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)

    def save(self, seeds, names: list[str], fields: list[str], history: np.ndarray):
        np.savez_compressed(
            self.output / 'history.npz',
            history=history,
            fields=fields,
            methods=names,
            seeds=seeds,
        )
