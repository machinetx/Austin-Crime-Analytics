"""Train the 1D CNN with the same maturity and evaluation gates as the MLP."""

from importlib import import_module

training = import_module("13_train_mlp")
torch, nn = training.torch, training.nn

CONFIGS = [
    {"channels": [8, 12], "kernels": [5, 5], "dropout": 0.10, "learning_rate": 0.002},
    {"channels": [12, 16], "kernels": [7, 5], "dropout": 0.20, "learning_rate": 0.001},
]


class CNN(nn.Module):
    def __init__(self, n_features, channels, kernels, dropout):
        super().__init__()
        layers = []
        incoming = n_features
        for outgoing, kernel in zip(channels, kernels, strict=True):
            layers.extend([nn.ConstantPad1d((kernel - 1, 0), 0), nn.Conv1d(incoming, outgoing, kernel),
                           nn.BatchNorm1d(outgoing), nn.SiLU(), nn.Dropout(dropout)])
            incoming = outgoing
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(incoming * 5, 32), nn.BatchNorm1d(32), nn.SiLU(),
                                  nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, inputs, _geography):
        hidden = self.layers(inputs.transpose(1, 2))
        pooled = hidden.reshape(hidden.size(0), hidden.size(1), 4, 13).mean(dim=-1).flatten(1)
        return nn.functional.softplus(self.head(torch.cat([pooled, hidden[:, :, -1]], dim=1))
                                     .squeeze(1).float()) + 1e-6


def build(config, width, _n_cbgs):
    return CNN(width, config["channels"], config["kernels"], config["dropout"])


if __name__ == "__main__":
    training.cli("cnn", build, CONFIGS)
