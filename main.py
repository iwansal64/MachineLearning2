from components.neuralnetwork import NeuralNetwork


def main() -> None:
    # ? Test Data
    example_data = [
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [1, 0, 0, 1, 0],
        [1, 0, 0, 0, 1],
    ]
    
    _ = NeuralNetwork(2, 4, 5)

    # ? Compress 2 Dimensional Vector to 1 Dimensional (for easier processing)
    compressed_data: list[int] = []

    for one_dimension in example_data:  # ? Get each dimension in 2 dimensional data
        compressed_data.extend(one_dimension.copy())


if __name__ == "__main__":
    main()
