"""Train-only numeric scaling and category embeddings for the tabular networks."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pitch9.features import categorical_names


class TabularEncoder:
    def fit(self, frame):
        self.categories = categorical_names(frame)
        self.numeric = frame.columns.difference(self.categories).tolist()
        values = frame[self.numeric].replace([np.inf, -np.inf], np.nan)
        self.median = values.median().fillna(0)
        self.scale = values.std().replace(0, 1).fillna(1)
        self.vocabulary = {
            name: {value: index for index, value in enumerate(pd.unique(frame[name]), start=1)}
            for name in self.categories
        }
        self.category_sizes = [len(self.vocabulary[name]) + 1 for name in self.categories]
        return self

    def transform(self, frame):
        values = frame[self.numeric].replace([np.inf, -np.inf], np.nan)
        numeric = ((values.fillna(self.median) - self.median) / self.scale).clip(-8, 8)
        numeric = np.concatenate([
            numeric.to_numpy(dtype=np.float32),
            values.isna().to_numpy(dtype=np.float32),
        ], axis=1)
        categorical = np.column_stack([
            frame[name].map(self.vocabulary[name]).fillna(0).to_numpy(dtype=np.int64)
            for name in self.categories
        ])
        return torch.from_numpy(numeric), torch.from_numpy(categorical)


def fit_network(network, train, labels, *, epochs=8, batch_size=1024, seed=42):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = TabularEncoder().fit(train)
    numeric, categorical = encoder.transform(train)
    target = torch.as_tensor(labels.to_numpy(), dtype=torch.float32)
    model = network(numeric.shape[1], encoder.category_sizes).to(device)
    loader = DataLoader(
        TensorDataset(numeric, categorical, target), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    loss_function = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for values, codes, events in loader:
            optimizer.zero_grad()
            logits = model(values.to(device), codes.to(device))
            loss = loss_function(logits, events.to(device)[:, None].expand_as(logits))
            loss.backward()
            optimizer.step()

    def predict(frame):
        data = TensorDataset(*encoder.transform(frame))
        probabilities = []
        model.eval()
        with torch.inference_mode():
            for values, codes in DataLoader(data, batch_size=batch_size):
                logits = model(values.to(device), codes.to(device))
                probabilities.append(logits.sigmoid().mean(dim=1).cpu().numpy())
        return np.concatenate(probabilities)

    return model, predict
