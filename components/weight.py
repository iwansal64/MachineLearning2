from random import random


class Weight:
    tracked_num_of_weights = 0

    def __init__(
        self,
        previous_neuron: int,
        forward_neuron: int,
        start_value: float | None = None,
    ) -> None:
        """This class is used to contains information about connection between neurons"""
        self.id = (
            Weight.tracked_num_of_weights
        )  # ? Sequential ID from 0 to the number of weights
        self.value = (
            start_value if start_value else random() - 0.5
        )  # ? From -0.5 to 0.5
        self.previous_neuron = previous_neuron
        self.forward_neuron = forward_neuron

        Weight.tracked_num_of_weights += 1
