"""Same LSTM computation with a dense path for batches without variable lengths."""
import torch
from scripts_b.model import BiLSTMClassifier, PAD_ID


class HomogeneousBiLSTM(BiLSTMClassifier):
    def encode(self, x, lengths=None):
        if lengths is None:
            lengths = (x != PAD_ID).sum(dim=1)
        if bool((lengths == lengths[0]).all()):
            length = int(lengths[0])
            if length < 1:
                raise ValueError('Empty sequence')
            x = x[:, :length]
            out, _ = self.lstm(self.embedding(x))
            return self.dropout(self._pool(out, (x != PAD_ID).unsqueeze(-1)))
        return super().encode(x, lengths)


class FullLengthBatchSampler:
    """Every sample once per epoch, isolating long batches from short sequences."""
    def __init__(self, lengths, batch_size, seed):
        self.lengths = torch.as_tensor(lengths)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        full = self.lengths == self.lengths.max()
        batches = []
        for mask in (full, ~full):
            indices = torch.where(mask)[0]
            indices = indices[torch.randperm(len(indices), generator=generator)]
            batches.extend(indices[i:i+self.batch_size].tolist() for i in range(0, len(indices), self.batch_size))
        for i in torch.randperm(len(batches), generator=generator).tolist():
            yield batches[i]

    def __len__(self):
        full = int((self.lengths == self.lengths.max()).sum())
        short = len(self.lengths) - full
        return sum((n+self.batch_size-1)//self.batch_size for n in (full,short))
