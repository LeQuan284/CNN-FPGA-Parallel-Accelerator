import tensorflow as tf
from tensorflow.keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# Random Seed
# ==========================================================

tf.random.set_seed(0)
np.random.seed(0)

# ==========================================================
# Load MNIST
# ==========================================================

(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training images :", x_train.shape)
print("Testing images  :", x_test.shape)

# ==========================================================
# Normalize
# ==========================================================

x_train = x_train.astype(np.float32) / 255.0
x_test = x_test.astype(np.float32) / 255.0

# ==========================================================
# Add Channel Dimension
# ==========================================================

x_train = x_train[..., np.newaxis]
x_test = x_test[..., np.newaxis]

print("Train shape =", x_train.shape)
print("Test  shape =", x_test.shape)

# ==========================================================
# CNN Architecture (Match FPGA)
# ==========================================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        filters=4,
        kernel_size=(3,3),
        padding="valid",
        activation=None,
        use_bias=True
    ),

    tf.keras.layers.ReLU(),

    tf.keras.layers.MaxPooling2D(
        pool_size=(2,2)
    ),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        units=10,
        activation=None,
        use_bias=True
    )

])

print("\n==============================")
print("Model Summary")
print("==============================")

model.summary()

# ==========================================================
# Compile
# ==========================================================

loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=loss_fn,
    metrics=["accuracy"]
)

# ==========================================================
# Save Best Model
# ==========================================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath="digit_model.keras",
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=3,
    restore_best_weights=True
)

# ==========================================================
# Train
# ==========================================================

history = model.fit(

    x_train,

    y_train,

    epochs=10,

    batch_size=64,

    validation_split=0.1,

    shuffle=True,

    callbacks=[
        checkpoint,
        early_stop
    ]

)

# ==========================================================
# Evaluate
# ==========================================================

loss, accuracy = model.evaluate(

    x_test,

    y_test,

    verbose=0

)

print("\n==============================")
print("Test Accuracy")
print("==============================")

print("Loss     =", loss)
print("Accuracy = {:.2f}%".format(accuracy*100))

# ==========================================================
# Predict Example
# ==========================================================

index = 0

logits = model.predict(
    x_test[index:index+1],
    verbose=0
)

prediction = np.argmax(logits)

print("\n==============================")
print("Prediction Example")
print("==============================")

print("Predicted =", prediction)
print("Actual    =", y_test[index])

print("\nLogits")

for i in range(10):
    print(f"Digit {i}: {logits[0][i]:10.5f}")

# ==========================================================
# Display Image
# ==========================================================

plt.figure(figsize=(4,4))

plt.imshow(
    x_test[index].reshape(28,28),
    cmap="gray"
)

plt.title(
    f"Prediction = {prediction}   Label = {y_test[index]}"
)

plt.axis("off")

plt.show()

# ==========================================================
# Plot Accuracy
# ==========================================================

plt.figure(figsize=(6,4))

plt.plot(history.history["accuracy"], label="Train")

plt.plot(history.history["val_accuracy"], label="Validation")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.title("Training Accuracy")

plt.grid(True)

plt.legend()

plt.show()

# ==========================================================
# Plot Loss
# ==========================================================

plt.figure(figsize=(6,4))

plt.plot(history.history["loss"], label="Train")

plt.plot(history.history["val_loss"], label="Validation")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("Training Loss")

plt.grid(True)

plt.legend()

plt.show()

# ==========================================================
# Save Final Model
# ==========================================================

model.save("digit_model_final.keras")

print("\n==============================")
print("Training Finished")
print("==============================")

print("Best model saved as : digit_model.keras")
print("Final model saved as: digit_model_final.keras")