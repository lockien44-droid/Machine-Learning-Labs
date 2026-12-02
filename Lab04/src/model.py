"""Configurable feed-forward network for house price regression."""

from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim, hidden, hidden_activations=None,
                 output_activation="linear", dropout_rate=0.0):
        super().__init__()
        dimensions = [input_dim, *hidden]
        if any(isinstance(size, bool) or not isinstance(size, int) or size < 1
               for size in dimensions):
            raise ValueError("Input and hidden layer sizes must be positive integers.")

        names = list(hidden_activations) if hidden_activations is not None else ["relu"] * len(hidden)
        if len(names) != len(hidden):
            raise ValueError("Provide exactly one activation per hidden layer.")
        factories = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU,
                     "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
        if any(name not in factories for name in names):
            raise ValueError("Unsupported hidden activation.")
        if output_activation not in ("linear", "relu", "softplus"):
            raise ValueError("Output activation must be linear, relu or softplus.")
        if not 0 <= dropout_rate < 1:
            raise ValueError("dropout_rate must be in [0, 1).")
        self.architecture = dict(input_dim=input_dim, hidden=list(hidden),
                                 hidden_activations=names, output_activation=output_activation,
                                 dropout_rate=dropout_rate)

        # Parameter names remain compatible with earlier Linear/ReLU checkpoints.
        self.hidden_layers = nn.ModuleList(
            nn.Linear(source, target)
            for source, target in zip(dimensions, dimensions[1:])
        )
        self.activations = nn.ModuleList(factories[name]() for name in names)
        self.dropouts = nn.ModuleList(nn.Dropout(dropout_rate) for _ in hidden)
        self.output_layer = nn.Linear(dimensions[-1], 1)
        self.output_activation = {"linear": nn.Identity, "relu": nn.ReLU,
                                  "softplus": nn.Softplus}[output_activation]()

    def forward(self, X):
        """Return one continuous value per sample."""
        for layer, activation, dropout in zip(self.hidden_layers, self.activations, self.dropouts):
            X = dropout(activation(layer(X)))
        return self.output_activation(self.output_layer(X)).squeeze(-1)
