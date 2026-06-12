import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

def main():
    print("====================================================")
    print("Project 10: Multi-Class Classification on Fashion MNIST")
    print("Goal: Classify Fashion MNIST clothing images into 10 classes")
    print("====================================================\n")

    # 1. Load and Preprocess Fashion MNIST
    print("Loading Fashion MNIST dataset...")
    fashion_mnist = tf.keras.datasets.fashion_mnist
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

    print(f"Train set size: {x_train.shape[0]} images, size: {x_train.shape[1]}x{x_train.shape[2]}")
    print(f"Test set size:  {x_test.shape[0]} images, size: {x_test.shape[1]}x{x_test.shape[2]}")

    # Scale pixel values to [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    class_names = [
        'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
    ]

    # 2. Build the Neural Network Model
    # Flatten (28x28 -> 784) -> Dense 128 (ReLU) -> Dense 64 (ReLU) -> Dense 10 (Softmax)
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])

    # 3. Compile the Model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Setup Early Stopping callback
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    # Custom progress logger callback
    class ProgressCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            epoch_num = epoch + 1
            if epoch_num % 2 == 0 or epoch_num == 1:
                print(f"Epoch {epoch_num:2d} - "
                      f"loss: {logs['loss']:.4f} - acc: {logs['accuracy']:.4f} | "
                      f"val_loss: {logs['val_loss']:.4f} - val_acc: {logs['val_accuracy']:.4f}")

    # 4. Train the Model
    print("\nStarting model training...")
    history = model.fit(
        x_train, y_train,
        validation_split=0.15,
        epochs=20,
        batch_size=64,
        verbose=0,
        callbacks=[early_stop, ProgressCallback()]
    )
    stopped_epoch = len(history.epoch)
    print(f"Training completed at epoch: {stopped_epoch}\n")

    # 5. Evaluate the Model on Test Set
    eval_results = model.evaluate(x_test, y_test, verbose=0)
    print("--- Model Performance (Test Set) ---")
    print(f"Test Loss:     {eval_results[0]:.4f}")
    print(f"Test Accuracy: {eval_results[1]*100:.2f}%\n")

    # 6. Generate Predictions for Visualization
    predictions = model.predict(x_test, verbose=0)
    pred_labels = np.argmax(predictions, axis=1)

    # 7. Visualization Plotting
    print("Generating performance and prediction curves...")
    
    # 3-Panel Layout: [Loss Curve] [Accuracy Curve] [Prediction Showcase]
    fig = plt.figure(figsize=(18, 6))
    
    # GridSpec to allocate 1/3, 1/3, and 1/3 space
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.2])
    
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Plot 1: Loss curves
    ax1.plot(history.history['loss'], label='Train Loss', color='#1a73e8', linewidth=2, linestyle=':')
    ax1.plot(history.history['val_loss'], label='Val Loss', color='#d93025', linewidth=2.5)
    ax1.axvline(x=stopped_epoch-1, color='#5f6368', linestyle='--', label=f'Best Epoch ({stopped_epoch})')
    ax1.set_title('Loss Curve', fontsize=14, fontweight='bold', pad=10)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Sparse Categorical Crossentropy Loss', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(fontsize=11)

    # Plot 2: Accuracy curves
    ax2.plot(history.history['accuracy'], label='Train Accuracy', color='#1e8e3e', linewidth=2, linestyle=':')
    ax2.plot(history.history['val_accuracy'], label='Val Accuracy', color='#e37400', linewidth=2.5)
    ax2.axvline(x=stopped_epoch-1, color='#5f6368', linestyle='--', label=f'Best Epoch ({stopped_epoch})')
    ax2.set_title('Accuracy Curve', fontsize=14, fontweight='bold', pad=10)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(fontsize=11)
    ax2.set_ylim(0.7, 1.0)

    # Plot 3: Prediction Showcase (12 random test images with validation)
    # We display them in a 3x4 layout inside ax3 by adding a nested grid or subplots
    ax3.axis('off')
    ax3.set_title('Sample Test Predictions', fontsize=14, fontweight='bold', pad=15)
    
    # We will draw nested grid of images
    # Select first 12 images from test set
    indices = np.arange(12)
    for idx, test_idx in enumerate(indices):
        # Calculate sub-position within the right side of the figure
        # 3 rows, 4 columns
        r = idx // 4
        c = idx % 4
        
        # Position offset calculation in the sub-plot
        # We manually place images as mini subplots using inset axes
        inset_ax = ax3.inset_axes([c * 0.25, 1.0 - (r + 1) * 0.33, 0.22, 0.28])
        inset_ax.imshow(x_test[test_idx], cmap='binary')
        inset_ax.axis('off')
        
        pred_val = pred_labels[test_idx]
        true_val = y_test[test_idx]
        
        title_color = '#1e8e3e' if pred_val == true_val else '#d93025'
        pred_name = class_names[pred_val]
        true_name = class_names[true_val]
        
        # Add labels
        inset_ax.text(14, 32, f"P: {pred_name}\nT: {true_name}", 
                      color=title_color, fontsize=8, ha='center', fontweight='bold')

    plt.tight_layout()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, 'fashion_mnist_results.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
