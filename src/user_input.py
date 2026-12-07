from . import colour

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


def validate_argv(argv) -> int:

    # missing / extra argv
    if len(argv) != 2:
        print(f"{colour.RED}Wrong Usage!{colour.RESET}")
        print(f"Usage: python pizza_detector.py {colour.YELLOW}<run or train>{colour.RESET}")
        return "invalid"

    user_type = argv[1]
    if user_type.lower() == "run":
        return "run"

    if user_type.lower() == "train":
        return "train"

    print(f"{colour.RED}Wrong Usage!{colour.RESET}")
    print(f"Usage: python pizza_detector.py {colour.YELLOW}<run or train>{colour.RESET}")
    return "invalid"
