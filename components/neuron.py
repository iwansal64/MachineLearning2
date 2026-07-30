from random import random
from typing import Any


class Neuron:
    tracked_num_of_neurons = 0

    def __init__(self, layer_id: int, start_activation: float = 0) -> None:
        self.id = Neuron.tracked_num_of_neurons
        self.activation = start_activation
        self.layer_id = layer_id
        
        Neuron.tracked_num_of_neurons += 1
        

class InterconnectableNeuron(Neuron):
    """This class is used to represent each neuron in Deep Layer in neural network"""

    def __init__(
        self,
        previous_weights: list[int],
        forward_weights: list[int],
        layer_id: int,
        start_activation: float = 0,
        start_bias: float | None = None,
    ):
        self.bias = start_bias if start_bias else random() - 0.5
        self.previous_weights = previous_weights
        self.forward_weights = forward_weights

        super().__init__(layer_id, start_activation)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "previous_weights" and type(value) != list:
            raise TypeError(
                "To assign neuron previous weights value must be a list type!"
            )

        super().__setattr__(name, value)

    def __repr__(self) -> str:
        return f"Neuron#{self.id}(layer_id:{self.layer_id},bias:{self.bias},previous_weights:{self.previous_weights},forward_weights:{self.forward_weights})"

class SinglePointNeuron(Neuron):
    """This class represents output for each resulting pixels from Convolutional Layer process"""

    def __init__(self, layer_id: int, start_activation: float = 0) -> None:
        super().__init__(layer_id, start_activation)
        
    def __repr__(self) -> str:
        return f"Neuron#{self.id}(layer_id:{self.layer_id})"
