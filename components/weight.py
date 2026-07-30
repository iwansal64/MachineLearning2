from random import random

class Weight:
    tracked_num_of_weights = 0
    
    def __init__(self, layer_id: int, start_value: float | None = None) -> None:
        self.layer_id = layer_id
        self.value = (
            start_value if start_value else random() - 0.5
        )  # ? From -0.5 to 0.5

class InterconnectableWeight(Weight):
    """This class is used to contains information about connection between neurons in Deep Layer"""

    def __init__(
        self,
        layer_id: int,
        previous_neuron: int,
        forward_neuron: int,
        start_value: float | None = None,
    ) -> None:
        self.id = (
            InterconnectableWeight.tracked_num_of_weights
        )  # ? Sequential ID from 0 to the number of weights
        self.previous_neuron = previous_neuron
        self.forward_neuron = forward_neuron

        Weight.tracked_num_of_weights += 1

        super().__init__(layer_id, start_value)

class FilterWeight(Weight):
    """This class is used to contains information of value in each pixel of filter in Convolutional Layer"""
    tracked_num_of_filter = 0
    
    def __init__(self, layer_id: int, filter_id: int, position: tuple[int, int], start_value: float | None = None) -> None:
        self.filter_id = filter_id
        self.position = position
        
        super().__init__(layer_id, start_value)