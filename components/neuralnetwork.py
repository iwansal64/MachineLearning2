from math import e
from typing import TypedDict

from components.activationfunctions import ActivationFunctions
from components.neuron import InterconnectableNeuron, SinglePointNeuron
from components.weight import FilterWeight, InterconnectableWeight
from components.layer import ConvLayer, DeepLayer, InputLayer, OutputLayer, MaxPoolLayer, LastMaxPoolLayer


class FeedForwardResult(TypedDict):
    percentage_output: list[float]
    prediction: int
        
        

class NumberGuessingNeuralNetwork:
    '''This class is used to manage Neural Network of an AI model.'''
    def __init__(self, num_of_convolution_layer: int, filter_configurations: list[tuple[int, int, int]], num_of_hidden_layers: int, num_of_nodes_each_hidden_layer: int, num_of_input_nodes: int) -> None:
        # ? Verify parameters
        if len(self.filter_configurations) != num_of_convolution_layer:
            raise ValueError(f"Mismatched number of convolution layer and filter list. len(filter_configurations) = {len(self.filter_configurations)}. num_of_convolution_layer = {num_of_convolution_layer}")
        
        # ? Model Parameters
        self.num_of_convolution_layer = num_of_convolution_layer                    # ? This layer will process features of an image
        self.filter_configurations = filter_configurations                          # ? This will used to store the pattern of important features of an image
        self.num_of_hidden_layers = num_of_hidden_layers                            # ? This will used to differentiate different datesets (with more datasets needed more hidden layer to work with)
        self.num_of_neurons_each_hidden_layer = num_of_nodes_each_hidden_layer      # ? This is used to recognize pattern, too small means can't see the pattern, too high means overfitting (which can't see the big picture of the shape (too strict))
        self.num_of_input_neurons = num_of_input_nodes                              # ? This must exactly match the data that want to be tested

        
        # ? Model state
        self.layers: list[Layer] = []


        # ? Initiate model state
        # - Add input layer
        self.layers.append(InputLayer())
        
        input_layer_neurons: list[SinglePointNeuron] = []
        for _ in range(num_of_input_nodes):
            input_layer_neurons.append(SinglePointNeuron(layer_id=0))

        input_layer = self.layers[-1]
        if isinstance(input_layer, InputLayer):
            input_layer.neurons = input_layer_neurons

        # - Add convolutional layer
        convolutional_layer_neurons: dict[int, list[SinglePointNeuron]] = {}
        convolutional_layer_weights: dict[int, list[FilterWeight]] = {}
        # ? Create convolution layer
        for index in range(self.num_of_convolution_layer):
            current_conv_layer = ConvLayer()
            self.layers.append(current_conv_layer)
            # ? Creating filters for each layer
            for _ in range(self.filter_configurations[index][2]):
                filter_id = FilterWeight.tracked_num_of_filter
                FilterWeight.tracked_num_of_filter += 1
                convolutional_layer_weights[filter_id] = []
                convolutional_layer_neurons[filter_id] = []
                # ? Iterate through the size of filter horizontally
                for y in range(self.filter_configurations[index][0]):
                    # ? Iterate through the size of filter vertically
                    for x in range(self.filter_configurations[index][1]):
                        convolutional_layer_weights[filter_id].append(FilterWeight(layer_id=current_conv_layer.id, filter_id=filter_id, position=(x, y)))
                        convolutional_layer_neurons[filter_id].append(SinglePointNeuron(layer_id=current_conv_layer.id))

    
        # - Add neurons and weights in hidden layers
        for layer_index in range(1, num_of_hidden_layers + 1):
            # ? Create new neuron for current layer
            for _ in range(num_of_nodes_each_hidden_layer):
                new_neuron_for_this_layer = InterconnectableNeuron(previous_weights=[], forward_weights=[], layer_id=layer_index)
                neurons[layer_index][new_neuron_for_this_layer.id] = (
                    new_neuron_for_this_layer
                )
    
                # ? Establish weight that connects all of the previous neuron to the current new created neuron
                for neuron_from_previous_layer in neurons[layer_index - 1].values():
                    weight = InterconnectableWeight(
                        neuron_from_previous_layer.id, new_neuron_for_this_layer.id
                    )
                    weights[layer_index - 1][weight.id] = weight
                    neurons[layer_index][
                        new_neuron_for_this_layer.id
                    ].previous_weights.append(weight.id)
    
            # ? Add connection for neuron from previous layer
            for neuron_from_previous_layer in neurons[layer_index - 1].values():
                neuron_from_previous_layer.forward_weights.extend(
                    [weight.id for weight in weights[layer_index - 1].values()]
                )
    
        # - Add output neurons
        neurons.append({})
        weights.append({})
        for _ in range(
            10
        ):  # ? Use '10' because there will be 10 different outputs (to classify number there're only 0-9)
            new_neuron_for_output_layer = InterconnectableNeuron(previous_weights=[], forward_weights=[], layer_id=len(neurons)-1)
            neurons[-1][new_neuron_for_output_layer.id] = new_neuron_for_output_layer
    
            # ? Establish weight that connects all of the previous neuron to the current new created neuron
            for neuron_from_previous_layer in neurons[-2].values():
                weight = InterconnectableWeight(
                    neuron_from_previous_layer.id, new_neuron_for_output_layer.id
                )
                weights[-1][weight.id] = weight
                new_neuron_for_output_layer.previous_weights.append(weight.id)
                

    def feed_forward(self, input_data: list[float]) -> FeedForwardResult:
        '''
        Feed Forward is a process inside Neural Network model to predict the output based on some type of inputs.
        This includes predicting text depends on the previous text, predict image in a given prompt, predict number in a given image.
        
        Feed forward, is used to reapeatedly pass informations between neurons in a layer to the next layer without 
        any cycle loop. This process usually used to make a prediction of some categories from given input.

        There are 5 types of layers we will use here (may change in the future);
        1. Input Layer: Neurons in this layer doesn't have activation function and the values simply come from image pixels
        2. Convolutional 2D Layer: This process extract features in the image using filter that has lower size from the image to create another image.
        3. Max Pooling Layer: In this layer, filtered images from Convolutional 2D layer gets shrinked into smaller size version of the image.
        4. Dense Layer: This process is used to predict the final output by looking at the extracted features from previous layer.
        5. Output Layer: This is the last layer which tells the output of feed forwarding process.

        Convolutional 2D Layer:
        In this layer, there's 2 dimensional filter which takes width and height. 2x2 filter takes 4 pixels. With this filter, it iterates to each pixels.
        Each pixel in the image gets new value. The new value is highly depends on the filter weights (the value of each pixel in the filter) and 
        surrounding pixels (2x2 filter will makes each pixel in the image depends on other 3 pixels surrounding it). Doing this to all pixels in 
        the image and we can get a new image with smaller size. Each filters used for different kind of extraction. Some filters used to detects edges, 
        some used to detects horizontal line, and more. We're not the one to configure the filter and what're they used to. The model will learn by itself
        through a process called back-propagation which will be explained in a different function.

        Mathematically,

        in 1 filter:
        z()i,j = [m=0->(kw-1)]Σ( [n=0->(kh-1)]Σ( W()n,m * x()n+i,m+j )) + b
        a()i,j = ReLU(z()i,j)

        in all filters:
        z()i,j,k = [m=0->(kw-1)]Σ( [n=0->(kh-1)]Σ( W()n,m,k * x()n+i,m+j )) + b()k
        a()i,j,k = ReLU(z()i,j,k)

        in all filters with rgb channels:
        z()i,j,k = [c=0->(cin)]Σ( [m=0->(kw-1)]Σ( [n=0->(kh-1)]Σ( W()n,m,k,c * x()n+i,m+j ))) + b()k
        a()i,j,k = ReLU(z()i,j,k)

        with:
        z()i,j      = The raw value for pixel at position (i,j) (higher i means the more close to bottom. higher j means the more close to the right edge)
        z()i,j,k    = The raw value for pixel at position (i,j) for filter k
        a()i,j      = The real 0-1 value for pixel output in coordinate (i,j)
        kw          = The size of filter in width (horizontally)
        kh          = The size of filter in height (vertically)
        W()n,m      = Weight in the filter at position (n,m)
        W()n,m,k    = Weight in filter k at position (n,m)
        W()n,m,k,c  = Weight in filter k, channel c at position (n,m)
        x()n+i,m+j  = Value of pixel in the input image at position (n+i,m+j)
        b()         = Bias for single filter
        b()k        = Biar for filter k
        ReLU        = An activation function used for this convolutional 2D layer
        

        Dense Layer:
        The theory is quite complicated. It's basically a bunch of nodes (or so we can call it neuron) communicate to each other.
        Moreover, between those neurons, there are strings that connects one to another in which each of those strings has some number that represent
        how strong the connection between neurons. That is something we call 'weight'.
        
        Mathematically,

        z(l)j = ([i=0->N(l-1)]Σ( w(l-1)i,j * a(l-1)i )) + b(l)j
        a(l)j = f(l)(z(l)j)
        
        with:
        z(l)j       = Pre-activation neuron j in layer l
        a(l-1)i     = Activation neuron i in layer l-1 (previous activated neuron)
        N(l-1)      = Number of neurons in layer l-1
        w(l-1)i,j   = Weight from neuron i in layer l-1 to neuron j in layer l (weight that connects previous neuron to current neuron)
        b(l)j       = Bias for neuron j in layer l
        a(l)j       = Activation neuron j in layer l (current activation neuron)
        f(l)        = Activation function for neurons in layer l
        
        
        This function will recieved 'input_data' as parameter. This data should represent an image that corresponds to a particular number
        from 0 to 9.
        
        This function will retuns the result of feed forwarding process such as each neurons activation values, weights adjustment values,
        and certainly, the output percentage
        '''
        
        # ? Check if the input data valid
        if len(input_data) != self.num_of_input_neurons:
            raise ValueError(f"Input data is invalid. It has a length of {len(input_data)} which differents from {self.num_of_input_neurons}")

        
        # ? Put each input value to input nodes
        for index_of_input_neuron, input_neuron in enumerate(self.neurons[0].values()):
            input_neuron.activation = input_data[index_of_input_neuron]
            
        # ? Iterate each layer of neurons to process the value and send it to each neuron's weights
        for list_of_neurons_in_current_layer in self.neurons[1:]:
            # ? Iterate each neuron in current layer
            for current_neuron_in_current_layer in list_of_neurons_in_current_layer.values():
                weighted_sum = 0
                # ? Iterate each weight that connect current neuron in current layer to neurons in previous layer
                for weight_id in current_neuron_in_current_layer.previous_weights:
                    current_weight_to_current_neuron_in_current_layer = self.weights[current_neuron_in_current_layer.layer_id-1][weight_id]
                    # ? Get the neuron behind the weight
                    previous_neuron_that_connects_to_current_weight_to_current_neuron_in_current_layer = self.neurons[current_neuron_in_current_layer.layer_id-1][current_weight_to_current_neuron_in_current_layer.previous_neuron]
                    # ? Get the activation value of the neuron from previous layer that connects to current neuron through the associated weight
                    # ? and add them to the weighted sum
                    weighted_sum += current_weight_to_current_neuron_in_current_layer.value * previous_neuron_that_connects_to_current_weight_to_current_neuron_in_current_layer.activation

                # ? After adding all of the activation values from previous layer, add bias to the weighted sum
                preactivation_value = weighted_sum + current_neuron_in_current_layer.bias
                # ? Lastly, use activation function to activate the preactivation_value for all hidden layer
                current_neuron_in_current_layer.activation = ActivationFunctions.ReLU(preactivation_value) if current_neuron_in_current_layer.layer_id < len(self.neurons) - 1 else preactivation_value
        
        percentage_output: list[float] = []
        prediction: int = 0
        sum_of_exponential: float = 0
        highest_output: int = 0
        for output_neuron in self.neurons[-1].values():
            sum_of_exponential += e**(output_neuron.activation)
        for index, output_neuron in enumerate(self.neurons[-1].values()):
            current_output_neuron_raw_value = e**(output_neuron.activation)/sum_of_exponential
            percentage_output.append(round(current_output_neuron_raw_value*100, 2))
            if current_output_neuron_raw_value > highest_output:
                highest_output = current_output_neuron_raw_value
                prediction = index
            
        return {
            "percentage_output": percentage_output,
            "prediction": prediction
        }