from PySide6.QtGui import QColor, Qt
from PySide6.QtWidgets import QApplication, QGraphicsScene, QGraphicsView

from components.neuralnetwork import NumberGuessingNeuralNetwork

app = QApplication([])
scene = QGraphicsScene()


def draw_circle(
    scene: QGraphicsScene,
    radius: int,
    pos: tuple[int, int],
    color: QColor | None = None,
):
    scene.addEllipse(
        pos[0] - radius,
        pos[1] - radius,
        radius * 2,
        radius * 2,
        brush=color if color else QColor(200, 200, 200),
    )


model = NumberGuessingNeuralNetwork(2, 2, 4, 5)
neurons = model.neurons
weights = model.weights

# ? Draw setting
neuron_radius = 20
neuron_y_gap = 60
neuron_x_gap = 300


# ? Draw weights as lines
start_x_pos = 60
start_y_pos = 60
x_pos = start_x_pos
first = True
for current_layer_index, layer_of_neurons in enumerate(neurons):
    x_pos += neuron_x_gap
    y_pos = start_y_pos
    for index_of_current_neuron, neuron in enumerate(layer_of_neurons.values()):
        if not first:
            for index_of_neuron_in_prev_layer, previous_weight_id in enumerate(
                neuron.previous_weights
            ):
                weight_value = weights[neuron.layer_id - 1][previous_weight_id].value
                line_red_colorness = int(min(max(weight_value * 255, 25), 255))
                line_blue_colorness = int(min(max(-weight_value * 255, 25), 255))
                scene.addLine(
                    float(x_pos),
                    float(y_pos),
                    float(x_pos - neuron_x_gap),
                    float(
                        y_pos
                        + (
                            neuron_y_gap
                            * (index_of_neuron_in_prev_layer - index_of_current_neuron)
                        )
                    ),
                    pen=QColor(line_red_colorness, 25, line_blue_colorness),
                )

        y_pos += neuron_y_gap
    first = False


# ? Draw neurons as circles
x_pos = start_x_pos
first = True
for current_layer_index, layer_of_neurons in enumerate(neurons):
    x_pos += neuron_x_gap
    y_pos = start_y_pos
    for index_of_current_neuron, neuron in enumerate(layer_of_neurons):
        draw_circle(scene, neuron_radius, (x_pos, y_pos))
        y_pos += neuron_y_gap


view = QGraphicsView(scene)
view.setBackgroundBrush(Qt.GlobalColor.black)
view.resize(1100, 1100)
view.show()

app.exec()
