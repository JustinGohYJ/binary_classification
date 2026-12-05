import numpy as np


def mirror_image(images, mask):
    images[mask] = images[mask, :, ::-1, :]
    return images


def brighten_image(images, mask):
    # sum mask to count amt of factors needed
    factors = np.random.uniform(0.8, 1.2, np.sum(mask))

    # image dimension is (img_amt, img_size, img_size, rgb)
    images[mask] *= factors[:, None, None, None]

    return np.clip(images, 0, 1)


# linear contrast adjustment
def adjust_contrast(images, mask):
    factors = np.random.uniform(0.8, 1.2, np.sum(mask))
    # calculate average of img height, width and rgb channels
    means = np.mean(images, axis=(1, 2, 3), keepdims=True)

    images[mask] = (
        (images[mask] - means[mask])
        * factors[:, None, None, None]
        + means[mask]
    )
    return np.clip(images, 0, 1)


def augment_data(x, augmentation_ratio) -> np.ndarray:
    batch_size = len(x)
    augment_size = int(batch_size * augmentation_ratio)

    images = x.reshape(batch_size, 64, 64, 3).copy()

    random_mask_values = np.random.random(augment_size)

    mirror_mask = random_mask_values < 0.33
    brightness_mask = (random_mask_values >= 0.33) & (random_mask_values < 0.67)
    contrast_mask = random_mask_values >= 0.67

    images[:augment_size] = mirror_image(images[:augment_size], mirror_mask)
    images[:augment_size] = brighten_image(images[:augment_size], brightness_mask)
    images[:augment_size] = adjust_contrast(images[:augment_size], contrast_mask)

    # don't flatten
    return images.reshape(batch_size, -1)