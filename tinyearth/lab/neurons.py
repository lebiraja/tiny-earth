"""What a hidden neuron responds to and what it goes along with, measured while the creature lives."""
import numpy as np

from ..layout import VALUE

REMEMBERED = 2000           # steps
ENOUGH = 50                 # fewer samples say nothing
TOP = 3


class Recorder:
    """The last 2,000 steps of one brain: senses, hidden neurons and action probabilities."""

    def __init__(self, inputs, hidden, size=REMEMBERED):
        self.senses = np.zeros((size, inputs), np.float32)
        self.hidden = np.zeros((size, hidden), np.float32)
        self.actions = np.zeros((size, VALUE), np.float32)
        self.seen = 0

    def add(self, senses, hidden, outputs):
        """Arrays with one row per step, oldest first."""
        rows = np.arange(self.seen, self.seen + len(senses)) % len(self.senses)
        self.senses[rows], self.hidden[rows] = senses, hidden
        self.actions[rows] = outputs[:, :VALUE]
        self.seen += len(senses)

    @property
    def samples(self):
        return min(self.seen, len(self.senses))

    def links(self):
        """For each hidden neuron its strongest correlations, at most three, strongest first."""
        n = self.samples
        if n < ENOUGH:
            return [[] for _ in range(self.hidden.shape[1])]
        others = np.concatenate([self.senses[:n], self.actions[:n]], axis=1)
        r = correlation(self.hidden[:n], others)
        inputs, found = self.senses.shape[1], []
        for row in r:
            best = np.argsort(-np.abs(row))[:TOP]
            found.append([
                {"kind": "sense", "index": int(i), "r": round(float(row[i]), 3)} if i < inputs else
                {"kind": "action", "index": int(i - inputs), "r": round(float(row[i]), 3)}
                for i in best if row[i] != 0])
        return found


def correlation(a, b):
    """(columns of a, columns of b). 0 where a column never changes."""
    def standard(values):
        values = values - values.mean(0)
        spread = np.sqrt((values ** 2).sum(0))
        return np.divide(values, spread, out=np.zeros_like(values), where=spread > 1e-4)
    return standard(a).T @ standard(b)


def silence(genome, neuron):
    """A copy of these genomes in which one hidden neuron never says anything to the others or to the
    actions. For lab tests on copies. Switch learning off as well, or the connections can grow back."""
    return genome.replace(recurrent=genome.recurrent.at[..., :, neuron].set(0.0),
                          actions=genome.actions.at[..., :, neuron].set(0.0))
