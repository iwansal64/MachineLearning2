from components.neuron import Neuron
from components.weight import Weight


class NeuralNetwork:
    def __init__(self, num_of_hidden_layers: int, num_of_nodes_each_hidden_layer: int, num_of_input_nodes: int) -> None:
        # ? Model Parameters
        self.num_of_hidden_layers = num_of_hidden_layers                        # ? This will used to differentiate different datesets (with more datasets needed more hidden layer to work with)
        self.num_of_nodes_each_hidden_layer = num_of_nodes_each_hidden_layer    # ? This is used to recognize pattern, too small means can't see the pattern, too high means overfitting (which can't see the big picture of the shape (too strict))
        self.num_of_input_nodes = num_of_input_nodes                            # ? This must exactly match the data that want to be tested
        
        # ? Model state
        self.neurons: list[dict[int, Neuron]] = []
        self.weights: list[dict[int, Weight]] = []

        # ? Initiate model state
        # - Add input neurons
        self.neurons.append({})
        for _ in range(num_of_input_nodes):
            neuron = Neuron(previous_weights=[], forward_weights=[], layer_index=0)
            self.neurons[0][neuron.id] = neuron
    
        # - Add neurons and weights in hidden layers
        for layer_index in range(1, num_of_hidden_layers + 1):
            self.neurons.append({})
            self.weights.append({})
    
            # ? Create new neuron for current layer
            for _ in range(num_of_nodes_each_hidden_layer):
                new_neuron_for_this_layer = Neuron(previous_weights=[], forward_weights=[], layer_index=layer_index)
                self.neurons[layer_index][new_neuron_for_this_layer.id] = (
                    new_neuron_for_this_layer
                )
    
                # ? Establish weight that connects all of the previous neuron to the current new created neuron
                for neuron_from_previous_layer in self.neurons[layer_index - 1].values():
                    weight = Weight(
                        neuron_from_previous_layer.id, new_neuron_for_this_layer.id
                    )
                    self.weights[layer_index - 1][weight.id] = weight
                    self.neurons[layer_index][
                        new_neuron_for_this_layer.id
                    ].previous_weights.append(weight.id)
    
            # ? Add connection for neuron from previous layer
            for neuron_from_previous_layer in self.neurons[layer_index - 1].values():
                neuron_from_previous_layer.forward_weights.extend(
                    [weight.id for weight in self.weights[layer_index - 1].values()]
                )
    
        # - Add output neurons
        self.neurons.append({})
        self.weights.append({})
        for _ in range(
            10
        ):  # ? Use '10' because there will be 10 different outputs (to classify number there're only 0-9)
            new_neuron_for_output_layer = Neuron(previous_weights=[], forward_weights=[], layer_index=len(self.neurons)-1)
            self.neurons[-1][new_neuron_for_output_layer.id] = new_neuron_for_output_layer
    
            # ? Establish weight that connects all of the previous neuron to the current new created neuron
            for neuron_from_previous_layer in self.neurons[-2].values():
                weight = Weight(
                    neuron_from_previous_layer.id, new_neuron_for_output_layer.id
                )
                self.weights[-1][weight.id] = weight
                new_neuron_for_output_layer.previous_weights.append(weight.id)
