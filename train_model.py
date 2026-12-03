import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import os
from collections import Counter


class GestureTrainer:
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.history = None

        if not os.path.exists('models'):
            os.makedirs('models')

    def load_data(self, filepath='data/gesture_data.pkl'):
        """Load collected gesture data."""
        try:
            with open(filepath, 'rb') as f:
                data_dict = pickle.load(f)

            X = np.array(data_dict['data'])
            y = self.label_encoder.fit_transform(data_dict['labels'])

            print(f"Data loaded successfully!")
            print(f"Total samples    : {len(X)}")
            print(f"Feature shape    : {X.shape}")
            print(f"Number of classes: {len(self.label_encoder.classes_)}")
            print(f"Classes          : {list(self.label_encoder.classes_)}")

            counts = Counter(data_dict['labels'])
            print("\nClass distribution:")
            for cls, cnt in sorted(counts.items()):
                print(f"  {cls:<15} {cnt} samples")

            return X, y

        except FileNotFoundError:
            print("No data found! Please run collect_data.py first.")
            return None, None

    def create_model(self, input_shape, num_classes):
        """Create neural network model."""
        model = keras.Sequential([
            layers.Input(shape=(input_shape,)),

            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),

            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),

            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),

            layers.Dense(num_classes, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train(self, X, y, epochs=100, validation_split=0.2):
        """Train the model with EarlyStopping and ModelCheckpoint."""
        X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=validation_split,
            random_state=42,
            stratify=y
        )

        print(f"\nTraining samples  : {X_train.shape[0]}")
        print(f"Validation samples: {X_val.shape[0]}")

        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        class_weight_dict = dict(enumerate(class_weights))

        self.model = self.create_model(
            input_shape=X_train.shape[1],
            num_classes=len(self.label_encoder.classes_)
        )

        print("\nModel Architecture:")
        self.model.summary()

        early_stop = EarlyStopping(
            monitor='val_accuracy',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )

        # Saves directly to models/gesture_model.h5
        checkpoint = ModelCheckpoint(
            filepath='models/gesture_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )

        print("\nStarting training...")
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=32,
            validation_data=(X_val, y_val),
            class_weight=class_weight_dict,
            callbacks=[early_stop, checkpoint],
            verbose=1
        )

        # Restore optimal checkpoint for evaluation
        self.model = tf.keras.models.load_model('models/gesture_model.h5')

        val_loss, val_accuracy = self.model.evaluate(X_val, y_val, verbose=0)
        print(f"\n{'='*50}")
        print(f"Best Model Validation Accuracy: {val_accuracy * 100:.2f}%")
        print(f"Best Model Validation Loss    : {val_loss:.4f}")

        y_pred = np.argmax(self.model.predict(X_val, verbose=0), axis=1)
        print(f"\nClassification Report:")
        print(classification_report(
            y_val,
            y_pred,
            target_names=self.label_encoder.classes_
        ))

        return self.history

    def plot_training_history(self):
        """Plot training curves."""
        if self.history is None:
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(self.history.history['accuracy'], label='Train', linewidth=2)
        ax1.plot(self.history.history['val_accuracy'], label='Validation', linewidth=2)
        ax1.set_title('Model Accuracy', fontsize=14)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(self.history.history['loss'], label='Train', linewidth=2)
        ax2.plot(self.history.history['val_loss'], label='Validation', linewidth=2)
        ax2.set_title('Model Loss', fontsize=14)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('models/training_history.png', dpi=150)
        plt.show()
        print("Training chart saved to models/training_history.png")

    def save_labels(self, model_name='gesture_model'):
        """Persist label encoder mapping."""
        with open(f'models/{model_name}_labels.pkl', 'wb') as f:
            pickle.dump(self.label_encoder, f)
        print(f"Labels saved    : models/{model_name}_labels.pkl")


def main():
    print("=" * 50)
    print("SIGN2SIGN - Model Training")
    print("=" * 50)

    trainer = GestureTrainer()
    X, y = trainer.load_data()
    if X is None:
        return

    epochs = int(input("\nEnter number of epochs (default 100): ") or "100")
    val_split = float(input("Enter validation split (default 0.2): ") or "0.2")

    trainer.train(X, y, epochs=epochs, validation_split=val_split)
    trainer.plot_training_history()
    trainer.save_labels('gesture_model')

    print("\n Training completed!")


if __name__ == "__main__":
    main()