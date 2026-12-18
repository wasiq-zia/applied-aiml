"""RNN / LSTM / GRU classifiers. Torch is imported by the caller."""

from __future__ import annotations


def build_recurrent_net(torch_nn, backbone: str, input_size: int, hidden_size: int, n_classes: int, num_layers: int, dropout: float):
    class LastHiddenNet(torch_nn.Module):
        def __init__(self) -> None:
            super().__init__()
            rnn_cls = {"rnn": torch_nn.RNN, "lstm": torch_nn.LSTM, "gru": torch_nn.GRU}[backbone]
            self.encoder = rnn_cls(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.drop = torch_nn.Dropout(dropout)
            self.head = torch_nn.Linear(hidden_size, n_classes)

        def forward(self, x):
            encoded, _ = self.encoder(x)
            last = self.drop(encoded[:, -1, :])
            return self.head(last)

    return LastHiddenNet()
