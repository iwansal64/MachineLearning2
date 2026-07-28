from random import random
from typing import Any


class Neuron:
    tracked_num_of_neurons = 0

    def __init__(
        self,
        previous_weights: list[int],
        forward_weights: list[int],
        layer_index: int,
        start_activation: float = 0,
        start_bias: float | None = None,
    ):
        """This class is used to represent each neuron (node) inside neural network"""
        self.id = Neuron.tracked_num_of_neurons
        self.activation = start_activation
        self.bias = start_bias if start_bias else random() - 0.5
        self.previous_weights = previous_weights
        self.forward_weights = forward_weights
        self.layer_index = layer_index

        Neuron.tracked_num_of_neurons += 1

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "previous_weights" and type(value) != list:
            raise TypeError(
                "To assign neuron previous weights value must be a list type!"
            )

        super().__setattr__(name, value)

    def __repr__(self) -> str:
        return f"Neuron#{self.id}(bias:{self.bias},previous_weights:{self.previous_weights},forward_weights:{self.forward_weights})"
