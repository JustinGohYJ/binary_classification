import data
import user_input
import colour
import mlp
import graph
import sys
import numpy as np
import tkinter as tk
from tkinter import filedialog
from PIL import Image
from pathlib import Path

# feel free to experiment with these hyperparameters
PREDICTION_THRESHOLD = 0.5
MINI_BATCH_SIZE = 32
DROPOUT_VALUE = 0.4
MOMENTUM_BETA = 0.9
L2_LAMBDA = 1e-3
IMAGE_SIZE = 64
MODEL_SIZE = (3 * IMAGE_SIZE * IMAGE_SIZE), 175, 80, 1

PATH_TO_MODELS = "saved_models"
PATH_TO_PIZZA = "pizza_resized"
PATH_TO_NOT_PIZZA = "not_pizza_resized"

def main() -> None:

    run_type = user_input.validate_argv(sys.argv)
    if run_type == "invalid":
        return

    if run_type == "train":
        weights, biases = train_new_model()
    elif run_type == "run":
        weights, biases = load_parameters()

    while weights is not None and biases is not None:
        path_input = input("Path to image ('exit' to leave): ")

        if path_input == "exit":
            if run_type != "run":
                save_parameters(weights, biases)
            break

        if data.valid_image(Path(path_input)):
            file_img_prediction(path_input, weights, biases)
            continue

        folder_img_prediction(path_input, weights, biases)
    
    return


def load_parameters() -> tuple[list, list]:
    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        initialdir=Path(PATH_TO_MODELS).resolve(),
        filetypes=[("NumPy model files", "*.npz")]
    )

    root.destroy()

    if not file_path:
        return None, None

    model = np.load(file_path, allow_pickle=True)

    W = list(model["W"])
    B = list(model["B"])

    return W, B


def train_new_model():
    data_split = user_input.validate_user_datasplit()
    print(f"{colour.PURPLE}There's no point choosing a large epoch as the program chooses the best parameters when finished{colour.RESET}")
    epoch = user_input.validate_user_num(int, 1, 500, "Enter a suitable epochs")
    learning_rate = user_input.validate_user_num(float, 0.0001, 0.01, "Choose the learning rate")

    not_pizza_path, pizza_path = data.save_usable_dataset(IMAGE_SIZE, PATH_TO_NOT_PIZZA, PATH_TO_PIZZA)

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_epoch = 0
    best_W = None
    best_B = None

    print("Loading network & data", flush=True, end="")
    W, B = mlp.init_network(*MODEL_SIZE)
    optimizer = mlp.Momentum(W, B, beta=MOMENTUM_BETA, l2_lambda=L2_LAMBDA)
    samples = data.build_samples([not_pizza_path, pizza_path])
    train, val, test = data.build_split(samples, data_split)

    input_train, labels_train = mlp.load_batch(train)
    input_val, labels_val = mlp.load_batch(val)

    batch_size = MINI_BATCH_SIZE
    treshold = PREDICTION_THRESHOLD
    dropout_val = DROPOUT_VALUE
    print(f"\r{colour.CLEAR}", end="")
    
    title = input("Key in title for graphs: ")

    for i in range(epoch):
        # train
        W, B = mlp.full_pass(
            input_train, 
            labels_train, 
            W, B, learning_rate, 
            batch_size, optimizer, dropout=dropout_val
        )
        # judge it after updates
        avg_train_loss, train_accuracy = mlp.evaluate(input_train, labels_train, W, B, treshold)
        train_losses.append(avg_train_loss)

        # val loss
        avg_val_loss, val_accuracy = mlp.evaluate(input_val, labels_val, W, B, treshold)
        val_losses.append(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_epoch = i + 1
            best_W = [layer.copy() for layer in W]
            best_B = [layer.copy() for layer in B]
            best_val_loss = avg_val_loss

        print(f"{colour.BLUE}Epoch: {i + 1}{colour.RESET}")
        print(f"Training Loss: {avg_train_loss:.3f}")
        print(f"Training Accuracy: {train_accuracy:.2%}")
        print(f"Validation Loss: {avg_val_loss:.3f}")
        print(f"Validation Accuracy: {val_accuracy:.2%}\n")


    W, B = best_W, best_B
    print(f"Best epoch: {best_epoch} (validation loss: {best_val_loss:.3f})")
    
    # test data
    input_test, labels_test = mlp.load_batch(test)
    avg_test_loss, test_accuracy = mlp.evaluate(input_test, labels_test, W, B, treshold)
    print(f"Final Test Loss: {colour.GREEN}{avg_test_loss:.3f}{colour.RESET}")
    print(f"Final Test Accuracy: {colour.GREEN}{test_accuracy:.2%}{colour.RESET}")

    graph.duo_line_graph(range(epoch), train_losses, val_losses, save_path=f"lin-{title}.png")
    model_pred = mlp.obtain_prediction(input_test, W, B, treshold)
    graph.plt_confusion_matrix(labels_test, model_pred, save_path=f"conf-{title}.png")
    
    return W, B


def save_parameters(weights, bias):
    user_save = input("Would you like to save the parameters (y/n)? ")
    if user_save.lower() == 'n':
        print("Not saving weights")
        return
    
    folder = Path("saved_models")
    folder.mkdir(exist_ok=True)
    
    while True:
        file_name = input("Filename: ")

        if (folder / f"{file_name}.npz").exists():
            print("Filename already exists. Choose another.")
            continue

        break

    print("Saving weights...", flush=True, end='\r')

    model_size = len(weights)
    W_save = np.empty(model_size, dtype=object)
    B_save = np.empty(model_size, dtype=object)

    for i in range(model_size):
        W_save[i] = weights[i]
        B_save[i] = bias[i]

    np.savez(
        folder / f"{file_name}.npz",
        W = W_save,
        B = B_save
    )
    print(f"{colour.CLEAR}Completed")


def file_img_prediction(image_path, weights, biases) -> None:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize((64, 64), Image.Resampling.LANCZOS)

        image_input = np.array(image).flatten() / 255

        predictions = mlp.obtain_prediction(
            image_input,
            weights,
            biases,
            PREDICTION_THRESHOLD,
        )

        prediction = "pizza" if predictions[0, 0] else "not pizza"
        print(f"{Path(image_path).name}: {prediction}")


def folder_img_prediction(path_str, weights, biases) -> None:
    folder_path = Path(path_str)
    if not folder_path.is_dir():
        print("Not valid folder or image")
        return

    for image_path in folder_path.iterdir():
        if not image_path.is_file() or not data.valid_image(image_path):
            continue
        file_img_prediction(image_path, weights, biases)



if __name__ == "__main__":
    main()