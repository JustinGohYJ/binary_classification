import numpy as np

def augment_data(x) -> np.ndarray:
    augmented = x.copy()

    for i in range(len(augmented)):
        image = augmented[i].reshape(64, 64, 3)

        # mirror
        if np.random.random() < 0.5:
            image = mirror_image(image)

        # brightness
        if np.random.random() < 0.5:
            factor = np.random.uniform(0.8, 1.2)
            image = brighten_image(image, factor)

        # contrast
        if np.random.random() < 0.5:
            factor = np.random.uniform(0.8, 1.2)
            image = adjust_contrast(image, factor)

        augmented[i] = image.flatten()

    return augmented



def mirror_image(image) -> np.ndarray:
    # horizontal mirror
    return image[:, ::-1, :]


def brighten_image(image, factor) -> np.ndarray:
    image = image * factor
    return np.clip(image, 0, 1)


def adjust_contrast(image, factor) -> np.ndarray:
    mean = np.mean(image)
    image = (image - mean) * factor + mean
    return np.clip(image, 0, 1)