from components.neuralnetwork import NumberGuessingNeuralNetwork


def main() -> None:
    # ? Test Data
    example_data: list[list[float]] = [
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [1, 0, 0, 1, 0],
        [1, 0, 0, 0, 1],
    ]
    
    nn = NumberGuessingNeuralNetwork(2, 2, 5, 25)

    # ? Compress 2 Dimensional Vector to 1 Dimensional (for easier processing)
    compressed_data: list[float] = []

    for one_dimension in example_data:  # ? Get each dimension in 2 dimensional data
        compressed_data.extend(one_dimension.copy())

    result = nn.feed_forward(compressed_data)
    print(result)

if __name__ == "__main__":
    main()
