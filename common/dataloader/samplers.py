import numpy as np
import torch


class CategoriesSampler:
    """Episode sampler: batch order flattened as (n_shot+n_query) blocks of n_way images."""

    def __init__(self, label, n_batch, n_cls, n_per):
        self.n_batch = int(n_batch)
        self.n_cls = n_cls
        self.n_per = n_per
        label = np.array(label)
        self.m_ind = []
        for i in range(max(label) + 1):
            ind = np.argwhere(label == i).reshape(-1)
            if len(ind) > 0:
                self.m_ind.append(ind)

    def __len__(self):
        return self.n_batch

    def __iter__(self):
        for _ in range(self.n_batch):
            batch = []
            classes = np.random.choice(len(self.m_ind), self.n_cls, replace=False)
            for c in classes:
                perm = np.random.permutation(len(self.m_ind[c]))[: self.n_per]
                if len(perm) < self.n_per:
                    perm = np.random.choice(self.m_ind[c], self.n_per, replace=True)
                batch.append(self.m_ind[c][perm])
            batch = np.stack(batch, axis=0)  # [n_cls, n_per]
            batch = batch.transpose(1, 0).reshape(-1)
            yield torch.from_numpy(batch).long()
