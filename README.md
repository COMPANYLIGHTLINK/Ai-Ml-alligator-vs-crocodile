# Alligator vs Crocodile Image Classifier (TensorFlow / Keras)

This folder contains a small **binary image classification** project: a Convolutional Neural Network (CNN) learns to classify an image as either an **alligator** or a **crocodile**.

## Folder structure

```text
D:\python\alligator-vs-crocodile\
├── alligator-vs-crocodile-prediction-using-tensorflow.ipynb  # main notebook
├── README.md                                                  # this explainer
├── alligator\                                                 # alligator training images
├── crocodile\                                                 # crocodile training images
└── alligator_crocodile_classifier.h5                          # saved model (created after training)
```

The notebook expects the dataset root to contain one subfolder per class:

```text
alligator-vs-crocodile/
  alligator/   -> images of alligators
  crocodile/   -> images of crocodiles
```

Keras reads the folder names as class labels.

## What the notebook does (step by step)

1. **Import libraries**
   - `numpy` / `pandas` for data handling.
   - `matplotlib` for displaying images.
   - `tensorflow.keras` for building/training the CNN.
   - `ImageDataGenerator` for loading images from folders and applying augmentation.

2. **Set reproducibility seeds**
   - `np.random.seed(42)` and `tf.random.set_seed(42)` make runs more repeatable (not perfectly identical on every machine/GPU).

3. **Build the CNN model**
   The model is a `Sequential` CNN:
   - `Conv2D(32, 3x3, relu, input_shape=(64,64,3))`  
     Learns 32 small visual filters (edges/textures/patterns) from 64x64 RGB images.
   - `MaxPooling2D(2x2)`  
     Downsamples feature maps (keeps important signals, reduces size/computation).
   - `Conv2D(64, 3x3, relu)`  
     Learns deeper/more complex features from the previous layer's output.
   - `MaxPooling2D(2x2)`
   - `Flatten()`  
     Converts 2D feature maps into a 1D vector.
   - `Dense(128, relu)`  
     Fully connected layer that combines learned features for the decision.
   - `Dense(1, sigmoid)`  
     Output layer for **binary classification**. Sigmoid outputs a value between `0` and `1`.

4. **Compile the model**
   - `optimizer='adam'`: adaptive optimizer (good default).
   - `loss='binary_crossentropy'`: correct loss for binary (0/1) classification.
   - `metrics=['accuracy']`: reports classification accuracy during training.

5. **Create an image data generator (augmentation)**
   ```python
   ImageDataGenerator(rescale=1./255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True)
   ```
   - `rescale=1./255` converts pixel values from `0-255` to `0-1` (helps training).
   - `shear/zoom/horizontal_flip` randomly augments images so the model sees variations and generalizes better.

6. **Load images from folders**
   ```python
   flow_from_directory(..., target_size=(64,64), batch_size=32, class_mode='binary',
                       classes=['crocodile', 'alligator'])
   ```
   - Reads images from the dataset root.
   - Resizes them to `64x64`.
   - Returns batches with labels.
   - `classes=['crocodile', 'alligator']` sets label order:
     - `crocodile -> 0`
     - `alligator -> 1`

7. **Train and save the model**
   - `model.fit(full_data_generator, epochs=10)` trains for 10 passes over the data.
   - `model.save('alligator_crocodile_classifier.h5')` saves the trained model.

8. **Predict a new image**
   - Load one image, resize to `64x64`, convert to array, add batch dimension.
   - `model.predict(...)` returns a sigmoid score (near `0` = crocodile, near `1` = alligator).
   - The code rounds the score to pick the class label and displays the image.

## Key concept: why sigmoid + binary_crossentropy?

This is a 2-class problem. The model outputs one number `p`:
- `p` close to `0` -> model thinks "crocodile"
- `p` close to `1` -> model thinks "alligator"

`binary_crossentropy` penalizes confident wrong predictions heavily, which is ideal for this setup.

## How to run (this machine)

Use the global Python 3.13.14 install (no venv):

```powershell
cd D:\python\alligator-vs-crocodile
C:\Users\compa\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\python.exe -c "print('ok')"
```

Open the notebook in VS Code and select the **Python 3.13.14** kernel/interpreter, then Run All.

Or run it headless (script-style) by executing cells in order with the same Python.

## How to test your own image

1. Put the image file inside `alligator\` or `crocodile\` (or anywhere).
2. Update the `new_image_path` in the last notebook cell to that image's full path.
3. Run the last cell (or Run All). The notebook prints the predicted class and shows the image.

## Important notes / limitations

- **Small sample set = demo only.** With only a handful of images, the model can run but will not be reliable. Real accuracy needs a larger, balanced dataset.
- **No train/validation split.** This notebook trains on the full generator (no separate validation/test set), so reported accuracy can be misleading.
- **Overfitting risk.** Small datasets make CNNs memorize images. More data, augmentation, and validation are needed for a real model.
- **Class order matters.** The prediction mapping must match the training class order (`crocodile=0`, `alligator=1` as configured).
- **Image size is fixed.** Inputs are resized to `64x64`, which is fast but loses detail.

## Good next improvements

- Split data into `train/` and `val/` (or use `validation_split`).
- Add more images per class (balanced).
- Add Dropout / BatchNormalization to reduce overfitting.
- Plot training accuracy/loss curves.
- Save in native Keras format (`.keras`) instead of legacy `.h5`.
- Use transfer learning (e.g., MobileNetV2) for much better accuracy on small datasets.
