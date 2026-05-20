import torch.nn as nn


class SimpleFFNN(nn.Module):
    """
    A simple multi-layer feedforward neural network with two hidden layers.
    Used for TF-IDF and Word2Vec representations.
    """

    def __init__(self, input_dim, hidden=512, output_dim=5, dropout=0.3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),  # You could make this tunable too
            nn.Dropout(dropout),

            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden // 2, output_dim)
        )

    def forward(self, x):
        return self.model(x)


class LSTMClassifier(nn.Module):
    """
    LSTM-based sequence classifier for tokenized text input.
    Supports optional bidirectionality and multi-layer configurations.
    """

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        output_dim,
        num_layers=1,
        dropout=0.0,
        bidirectional=False,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        lstm_output_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(lstm_output_dim, output_dim)

    def forward(self, **kwargs):
        x = kwargs["input_ids"]
        x = self.embed(x)
        _, (h, _) = self.lstm(x)
        h_final = h[-1]  # last layer's hidden state
        logits = self.fc(h_final)
        return logits
