import data
import colour
import sys
import mlp
import graph
import numpy as np
from PIL import Image
from pathlib import Path

PREDICTION_THRESHOLD = 0.5

def main() -> None:
    '''
    0: img
    1: dir
    -1: invalid
    '''
    # user_type = valid_argv(sys.argv)
    # if user_type == -1:
    #     return

    # print(user_type)
    # epoch = validate_user_num(int, 1, 100, "Enter a suitable epochs")
    # learning_rate = validate_user_num(float, 0.0001, 0.01, "Choose the learning rate")
    # data_split = validate_user_datasplit()
    data_split = [70, 20, 10]

    # temp hard code
    not_pizza_path = Path("not_pizza_resized")
    pizza_path = Path("pizza_resized")
    
    samples = data.build_samples([not_pizza_path, pizza_path])
    train, val, test = data.build_split(samples, data_split)
    epoch = 75
    batch_size = 32
    treshold = PREDICTION_THRESHOLD
    dropout_val = 0.4
    title = sys.argv[1]
    
    train_losses = []
    train_accuracy = 0
    val_losses = []

    best_val_loss = float('inf')
    best_epoch = 0
    best_W = None
    best_B = None

    print("Loading network & data", flush=True, end="")
    W, B = mlp.init_network(12288, 256, 100, 1)
    optimizer = mlp.Momentum(W, B, beta=0.9, l2_lambda=1e-3)
    input_train, labels_train = mlp.load_batch(train)
    input_val, labels_val = mlp.load_batch(val)
    print(f"\r{colour.CLEAR}", end="")
   
    # i = 0
    # while train_accuracy < 99:
    for i in range(epoch):
        # train
        W, B = mlp.full_pass(
            input_train, 
            labels_train, 
            W, B, 0.001, 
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

        print(f"Epoch: {i + 1}")
        print(f"Training Loss: {avg_train_loss:.3f}")
        print(f"Training Accuracy: {train_accuracy:.2%}")
        print(f"Validation Loss: {avg_val_loss:.3f}")
        print(f"Validation Accuracy: {val_accuracy:.2%}")
        print()

    W, B = best_W, best_B

    print(f"Best epoch: {best_epoch} (validation loss: {best_val_loss:.3f})")
    

    input_test, labels_test = mlp.load_batch(test)
    avg_test_loss, test_accuracy = mlp.evaluate(input_test, labels_test, W, B, treshold)
    print(f"Final Test Loss: {avg_test_loss:.3f}")
    print(f"Final Test Accuracy: {test_accuracy:.2%}")

    graph.duo_line_graph(range(epoch), train_losses, val_losses, save_path=f"lin-{title}.png")
    
    model_pred = mlp.obtain_prediction(input_test, W, B, treshold)
    graph.plt_confusion_matrix(labels_test, model_pred, save_path=f"conf-{title}.png")

    user_input = ""
    while True:
        user_input = input("Path to image ('exit' to leave): ")
        if user_input == "exit":
            break
        write_prediction(user_input, W, B)

def write_prediction(path_str, weights, biases) -> None:
    folder_path = Path(path_str)
    if not folder_path.is_dir():
        print("Not valid folder")
        return

    for image_path in folder_path.iterdir():
        if not image_path.is_file() or not data.valid_image(image_path):
            continue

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
        print(f"{image_path.name}: {prediction}")



# validate ranged user input for int/float
def validate_user_num(type, min, max, message):
    print("")
    while True:
        try:
            val = type(input(f"{message} [{min} - {max}]: "))
        except ValueError:
            print(f"{colour.RED}Invalid input, expected {colour.YELLOW}{type.__name__}{colour.RESET}")
            continue

        if not min <= val <= max:
            print(f"{colour.RED}Input must be between {colour.YELLOW}{min} and {max}{colour.RESET}")
            continue

        return val
            

# handles datasplit input returns percentage <1
def validate_user_datasplit() -> list[int]:
    print("Input a suitable percentage split for the data [Must sum to 100]")
    print(f"{colour.PURPLE}Training, Validation, Test{colour.RESET}")

    while True:
        # Force at least 1% in each category
        total = 100
        training = validate_user_num(int, 1, total - 2, "Training: ")
        total -= training
        validation = validate_user_num(int, 1, total - 1, "Validation: ")
        test = total - validation

        confirm = input(f"\nConfirm data split {colour.YELLOW}(y/n){colour.RESET}: \n"
                          f"Training: {training}\n"
                          f"Validation: {validation}\n"
                          f"Test: {test}\n"
                          f"{colour.YELLOW}Answer: {colour.RESET}")

        # defaults no
        if confirm.lower() == 'y':
            return [training, validation, test]


def valid_argv(argv) -> int:

    # missing / extra argv
    if len(argv) != 2:
        print(f"{colour.RED}Wrong Usage!{colour.RESET}")
        print(f"Usage: python untrained.py {colour.YELLOW}<path to image(s)>{colour.RESET}")
        return -1

    user_path = Path(argv[1])

    # checks valid dir
    if not data.valid_file(user_path):
        if not user_path.is_dir():
            print(f"{colour.RED}Ensure <path> is a valid file or directory in the parent directory{colour.RESET}")
            return -1

        # valid folder
        return 1

    # valid file, invalid image
    if not data.valid_image(user_path):
        print(f"{colour.RED}Ensure <file> is a valid image{colour.RESET}")
        return -1

    # valid image
    return 0

if __name__ == "__main__":
    main()