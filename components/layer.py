from enum import Enum

from components.neuron import InterconnectableNeuron, SinglePointNeuron
from components.weight import FilterWeight, InterconnectableWeight


class LayerType(Enum):
    INPUT = 1
    OUTPUT = 2
    DEEP = 3
    CONV = 4
    MAXPOOL = 5
    LASTMAXPOOL = 6
    
class Layer:
    num_of_tracked_layer: int = 0
    layer_type: LayerType

    def __init__(self) -> None:
        self.id = Layer.num_of_tracked_layer
        
        Layer.num_of_tracked_layer += 1
    

class InputLayer(Layer):
    layer_type = LayerType.INPUT
    neurons: list[SinglePointNeuron]

    def __init__(self) -> None:
        self.neurons = []
        
        super().__init__()

class ConvLayer(Layer):
    layer_type = LayerType.CONV
    filter_weights: dict[int, list[list[FilterWeight]]]
    neurons: dict[int, list[list[SinglePointNeuron]]]

    def __init__(self) -> None:
        self.filter_weights = {}
        self.neurons = []
        
        super().__init__()
    
class MaxPoolLayer(Layer):
    layer_type = LayerType.MAXPOOL
    neurons: list[SinglePointNeuron]
    
    def __init__(self) -> None:
        self.neurons = []
        
        super().__init__()
    
class LastMaxPoolLayer(Layer):
    layer_type = LayerType.LASTMAXPOOL
    neurons: dict[int, InterconnectableNeuron]
    weights: dict[int, InterconnectableWeight]

    def __init__(self) -> None:
        self.weights = {}
        self.neurons = {}
        
        super().__init__()
        
class DeepLayer(Layer):
    layer_type = LayerType.DEEP
    weights: dict[int, InterconnectableWeight]
    neurons: dict[int, InterconnectableNeuron]
    
    def __init__(self) -> None:
        self.weights = {}
        self.neurons = {}
        
        super().__init__()
        
class OutputLayer(Layer):
    layer_type = LayerType.OUTPUT
    neurons: dict[int, InterconnectableNeuron]
    
    def __init__(self) -> None:
        self.neurons = {}
        
        super().__init__()