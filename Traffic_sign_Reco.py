import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import random
import warnings
warnings.filterwarnings('ignore')

# Set environment variables for better performance
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce TensorFlow logging

# Machine Learning imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications, backend as K
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint, EarlyStopping
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

# For Grad-CAM
import lime
from lime import lime_image
from skimage.segmentation import mark_boundaries

print(f"TensorFlow version: {tf.__version__}")
print(f"NumPy version: {np.__version__}")

class AdvancedTrafficSignCNN:
    def __init__(self, dataset_path="dataset/raw_images"):
        self.dataset_path = dataset_path
        self.class_names = []
        self.model = None
        self.history = None
        self.img_size = (128, 128)  # Reduced from 224 for faster processing
        self.batch_size = 16  # Reduced from 32 for memory efficiency
        self.num_classes = 0
        self.class_weights = None
        self.train_datagen = None
        self.val_datagen = None
        
    def load_and_preprocess_dataset(self):
        print("Loading dataset...")
        
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset '{self.dataset_path}' not found")

        images = []
        labels = []

        self.class_names = sorted(os.listdir(self.dataset_path))
        self.num_classes = len(self.class_names)

        print(f"\nFound {self.num_classes} classes:")
        print(self.class_names)

        class_counts = {cls: 0 for cls in self.class_names}
        class_image_paths = {cls: [] for cls in self.class_names}

        for class_idx, class_name in enumerate(self.class_names):
            class_path = os.path.join(self.dataset_path, class_name)
            for file in os.listdir(class_path):
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    img_path = os.path.join(class_path, file)
                    class_image_paths[class_name].append(img_path)

        # Check for class imbalance
        print("\nClass distribution before augmentation:")
        for cls in self.class_names:
            print(f"  {cls}: {len(class_image_paths[cls])} samples")
        
        # Apply data augmentation only to minority classes
        max_samples = max([len(paths) for paths in class_image_paths.values()])
        augment_factor = 2  # Reduced augmentation for speed
        
        for class_idx, class_name in enumerate(self.class_names):
            img_paths = class_image_paths[class_name]
            num_samples = len(img_paths)
            
            # Limit the number of augmented samples per class
            max_augmented = min(150, max_samples * 2)  # Cap at 150 samples per class
            
            for i, img_path in enumerate(img_paths):
                if class_counts[class_name] >= max_augmented:
                    break
                    
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                # Original image
                img_processed = self.advanced_preprocessing(img)
                images.append(img_processed)
                labels.append(class_idx)
                class_counts[class_name] += 1
                
                # Apply augmentation only if needed and within limit
                if num_samples < max_samples and class_counts[class_name] < max_augmented:
                    img_aug = self.apply_augmentation(img)
                    img_processed = self.advanced_preprocessing(img_aug)
                    images.append(img_processed)
                    labels.append(class_idx)
                    class_counts[class_name] += 1

        images = np.array(images)
        labels = np.array(labels)

        print("\nDataset Summary after augmentation:")
        total_samples = len(labels)
        for cls, count in class_counts.items():
            print(f"  {cls}: {count} samples")
            print(f"  Percentage: {count/total_samples*100:.2f}%")

        self.class_weights = dict(enumerate(
            compute_class_weight("balanced", classes=np.unique(labels), y=labels)
        ))
        print("\nClass weights:", self.class_weights)

        return images, labels

    def apply_augmentation(self, img):
        """Apply simple data augmentation to image"""
        # Ensure image is RGB
        if len(img.shape) == 2:  # Grayscale image
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:  # RGBA image
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        
        # Simple rotation only (faster than multiple augmentations)
        angle = random.randint(-10, 10)
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h))
        
        return img

    def advanced_preprocessing(self, img):
        """Robust preprocessing that ensures 3-channel RGB output"""
        # Handle different image formats
        if len(img.shape) == 2:  # Grayscale
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:  # RGBA
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        elif img.shape[2] == 3:  # BGR (OpenCV default)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            # If it's something else, convert to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize
        img = cv2.resize(img, self.img_size)
        
        # Simple contrast enhancement (faster than CLAHE)
        img = cv2.convertScaleAbs(img, alpha=1.2, beta=10)
        
        img = img.astype(np.float32) / 255.0
        
        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std
        
        return img

    def build_model(self):
        print("Building Efficient Model...")

        # Using a simpler model for faster training
        base = applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=(self.img_size[0], self.img_size[1], 3),
            pooling='avg'
        )

        # Freeze most layers, fine-tune only last few
        base.trainable = True
        for layer in base.layers[:-20]:  # Freeze all but last 20 layers
            layer.trainable = False

        x = base.output
        
        # Add simple dense layers
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        out = layers.Dense(self.num_classes, activation="softmax")(x)

        model = models.Model(base.input, out)

        # Simple optimizer
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        return model

    def get_gradcam_heatmap(self, img_array, model, last_conv_layer_name="block_16_project"):
        """Generate Grad-CAM heatmap for a given image"""
        # Try to find the last convolutional layer
        if last_conv_layer_name is None:
            for layer in reversed(model.layers):
                if 'conv' in layer.name:
                    last_conv_layer_name = layer.name
                    break
        
        grad_model = models.Model(
            [model.inputs],
            [model.get_layer(last_conv_layer_name).output, model.output]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            class_idx = tf.argmax(predictions[0])
            loss = predictions[:, class_idx]
        
        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
        
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        heatmap = heatmap.numpy()
        
        return heatmap

    def visualize_gradcam(self, img, heatmap, alpha=0.4):
        """Overlay Grad-CAM heatmap on original image"""
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        superimposed_img = heatmap * alpha + img
        superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
        
        return superimposed_img

    def apply_lime_explanation(self, model, img_array, class_names, num_samples=500):
        """Apply LIME explanation to image"""
        try:
            explainer = lime_image.LimeImageExplainer()
            
            def model_predict(imgs):
                imgs = np.array(imgs)
                if imgs.shape[-1] == 3:  # RGB
                    # Denormalize and renormalize for LIME
                    imgs = imgs * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
                    imgs = (imgs - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
                return model.predict(imgs, verbose=0)
            
            # Prepare image for LIME
            img_for_lime = img_array[0].copy()
            img_for_lime = img_for_lime * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
            img_for_lime = np.clip(img_for_lime, 0, 1)
            
            explanation = explainer.explain_instance(
                img_for_lime,
                model_predict,
                top_labels=3,
                hide_color=0,
                num_samples=num_samples
            )
            
            return explanation
        except Exception as e:
            print(f"LIME failed: {e}")
            return None

    def train_with_kfold(self, images, labels, n_folds=3, epochs=20):
        print(f"\nStarting K-Fold training ({n_folds} folds, {epochs} epochs)...")

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        fold_accuracies = []
        fold_f1_scores = []
        
        all_histories = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(images, labels)):
            print(f"\n{'='*50}")
            print(f"   Fold {fold + 1}/{n_folds}")
            print(f"{'='*50}")

            X_train, X_val = images[train_idx], images[val_idx]
            y_train, y_val = labels[train_idx], labels[val_idx]

            # Simple data augmentation
            self.train_datagen = ImageDataGenerator(
                rotation_range=10,
                width_shift_range=0.1,
                height_shift_range=0.1,
                zoom_range=0.1,
                horizontal_flip=False
            )
            
            self.val_datagen = ImageDataGenerator()

            y_train_cat = keras.utils.to_categorical(y_train, self.num_classes)
            y_val_cat = keras.utils.to_categorical(y_val, self.num_classes)

            model = self.build_model()

            callbacks = [
                EarlyStopping(monitor="val_accuracy", patience=5, 
                            restore_best_weights=True, verbose=1),
                ReduceLROnPlateau(monitor="val_loss", patience=3,
                                factor=0.5, min_lr=1e-6, verbose=1),
                ModelCheckpoint(f"traffic_sign_fold{fold+1}_best.h5", 
                              monitor='val_accuracy', save_best_only=True)
            ]

            print(f"Training for maximum {epochs} epochs...")

            history = model.fit(
                self.train_datagen.flow(X_train, y_train_cat, batch_size=self.batch_size),
                steps_per_epoch=max(1, len(X_train) // self.batch_size),
                validation_data=(X_val, y_val_cat),
                epochs=epochs,
                class_weight=self.class_weights,
                callbacks=callbacks,
                verbose=1
            )
            
            all_histories.append(history.history)

            # Load best model
            model = keras.models.load_model(f"traffic_sign_fold{fold+1}_best.h5")
            
            # Evaluate
            y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
            
            fold_acc = accuracy_score(y_val, y_pred)
            fold_f1 = f1_score(y_val, y_pred, average='weighted', zero_division=0)
            
            fold_accuracies.append(fold_acc)
            fold_f1_scores.append(fold_f1)
            
            print(f"\nFold {fold+1} Results:")
            print(f"  Accuracy:  {fold_acc:.4f}")
            print(f"  F1-Score:  {fold_f1:.4f}")

            # Clean up checkpoint file
            try:
                os.remove(f"traffic_sign_fold{fold+1}_best.h5")
            except:
                pass

        # Plot training history
        self.plot_training_history(all_histories)
        
        print(f"\n{'='*50}")
        print("K-Fold Cross-Validation Summary:")
        print(f"{'='*50}")
        print(f"Mean Accuracy:  {np.mean(fold_accuracies):.4f} (+/- {np.std(fold_accuracies):.4f})")
        print(f"Mean F1-Score:  {np.mean(fold_f1_scores):.4f} (+/- {np.std(fold_f1_scores):.4f})")
        
        # Train final model on all data
        print("\nTraining final model on all training data...")
        final_model = self.build_model()
        
        y_train_cat = keras.utils.to_categorical(labels, self.num_classes)
        
        final_history = final_model.fit(
            images, y_train_cat,
            validation_split=0.1,
            epochs=15,  # Shorter training for final model
            batch_size=self.batch_size,
            class_weight=self.class_weights,
            verbose=1
        )
        
        self.model = final_model
        
        return {
            'accuracies': fold_accuracies,
            'f1_scores': fold_f1_scores
        }

    def plot_training_history(self, all_histories):
        """Plot training history across all folds"""
        if not all_histories:
            return
            
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax = axes[0]
        for fold_idx, history in enumerate(all_histories):
            if 'accuracy' in history:
                ax.plot(history['accuracy'], label=f'Fold {fold_idx+1} Train', alpha=0.7)
            if 'val_accuracy' in history:
                ax.plot(history['val_accuracy'], label=f'Fold {fold_idx+1} Val', linestyle='--', alpha=0.7)
        
        ax.set_title('Accuracy across Folds')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot loss
        ax = axes[1]
        for fold_idx, history in enumerate(all_histories):
            if 'loss' in history:
                ax.plot(history['loss'], label=f'Fold {fold_idx+1} Train', alpha=0.7)
            if 'val_loss' in history:
                ax.plot(history['val_loss'], label=f'Fold {fold_idx+1} Val', linestyle='--', alpha=0.7)
        
        ax.set_title('Loss across Folds')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=100, bbox_inches='tight')
        plt.show()

    def evaluate_model(self, images, labels):
        print("\nEvaluating model...")

        y_true = labels
        pred_probs = self.model.predict(images, verbose=0)
        y_pred = np.argmax(pred_probs, axis=1)

        acc = accuracy_score(y_true, y_pred) * 100
        prec = precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100
        rec = recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100

        print(f"\n{'='*50}")
        print("MODEL PERFORMANCE METRICS")
        print(f"{'='*50}")
        print(f"Accuracy:  {acc:.2f}%")
        print(f"Precision: {prec:.2f}%")
        print(f"Recall:    {rec:.2f}%")
        print(f"F1 Score:  {f1:.2f}%")
        print(f"{'='*50}")

        # Confusion Matrix
        conf = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(conf, annot=True, fmt="d", cmap="Blues",
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.title("Confusion Matrix", fontsize=16)
        plt.xlabel("Predicted Label", fontsize=12)
        plt.ylabel("True Label", fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=100, bbox_inches='tight')
        plt.show()

        # Classification Report
        print("\nDetailed Classification Report:")
        print("-" * 60)
        print(classification_report(y_true, y_pred, target_names=self.class_names, zero_division=0))
        print("-" * 60)

        # Plot accuracy by class
        self.plot_class_accuracy(y_true, y_pred)

        return acc, f1, prec, rec

    def plot_class_accuracy(self, y_true, y_pred):
        """Plot accuracy for each class"""
        class_accuracies = []
        
        for class_idx in range(self.num_classes):
            mask = y_true == class_idx
            if np.sum(mask) > 0:
                class_acc = np.sum(y_pred[mask] == class_idx) / np.sum(mask) * 100
                class_accuracies.append(class_acc)
            else:
                class_accuracies.append(0)
        
        plt.figure(figsize=(10, 5))
        bars = plt.bar(range(self.num_classes), class_accuracies)
        plt.axhline(y=np.mean(class_accuracies), color='r', linestyle='--', 
                   label=f'Mean Accuracy: {np.mean(class_accuracies):.1f}%')
        
        plt.xlabel('Class')
        plt.ylabel('Accuracy (%)')
        plt.title('Accuracy per Class', fontsize=16)
        plt.xticks(range(self.num_classes), self.class_names, rotation=45, ha='right')
        plt.ylim([0, 105])
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, acc in zip(bars, class_accuracies):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('class_accuracy.png', dpi=100, bbox_inches='tight')
        plt.show()

    def visualize_explanations(self, images, labels, num_samples=5):
        """Visualize Grad-CAM and LIME explanations with predictions"""
        print(f"\nGenerating explanations for {num_samples} samples...")
        
        # Get random samples
        indices = np.random.choice(len(images), min(num_samples, len(images)), replace=False)
        
        fig, axes = plt.subplots(len(indices), 3, figsize=(15, 4*len(indices)))
        
        if len(indices) == 1:
            axes = axes.reshape(1, -1)
        
        for i, idx in enumerate(indices):
            img = images[idx]
            true_label = labels[idx]
            
            # Prepare image for model
            img_expanded = np.expand_dims(img, axis=0)
            
            # Get prediction
            pred_probs = self.model.predict(img_expanded, verbose=0)
            pred_label = np.argmax(pred_probs[0])
            confidence = pred_probs[0][pred_label] * 100
            
            # Get top 3 predictions
            top_indices = np.argsort(pred_probs[0])[-3:][::-1]
            top_classes = [self.class_names[idx] for idx in top_indices]
            top_confidences = [pred_probs[0][idx] * 100 for idx in top_indices]
            
            # Original image (denormalized)
            img_display = img.copy()
            img_display = img_display * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
            img_display = np.clip(img_display, 0, 1)
            
            axes[i, 0].imshow(img_display)
            axes[i, 0].set_title(f'True: {self.class_names[true_label]}\nPred: {self.class_names[pred_label]} ({confidence:.1f}%)', 
                               fontsize=10, fontweight='bold')
            axes[i, 0].axis('off')
            
            # Grad-CAM
            try:
                heatmap = self.get_gradcam_heatmap(img_expanded, self.model, last_conv_layer_name="block_16_project")
                grad_cam_img = self.visualize_gradcam(
                    (img_display * 255).astype(np.uint8), 
                    heatmap
                )
                axes[i, 1].imshow(grad_cam_img)
                axes[i, 1].set_title('Grad-CAM Heatmap\n(Red = Important Areas)', fontsize=10)
                axes[i, 1].axis('off')
            except Exception as e:
                axes[i, 1].text(0.5, 0.5, f'Grad-CAM Failed\n{str(e)[:50]}', 
                               ha='center', va='center', transform=axes[i, 1].transAxes, fontsize=8)
                axes[i, 1].axis('off')
            
            # LIME
            try:
                explanation = self.apply_lime_explanation(
                    self.model, img_expanded, self.class_names, num_samples=300
                )
                
                if explanation is not None:
                    temp, mask = explanation.get_image_and_mask(
                        pred_label,
                        positive_only=True,
                        num_features=5,
                        hide_rest=False
                    )
                    
                    lime_img = mark_boundaries(temp, mask)
                    axes[i, 2].imshow(lime_img)
                    axes[i, 2].set_title('LIME Explanation\n(Green = Important for Prediction)', fontsize=10)
                    axes[i, 2].axis('off')
                else:
                    axes[i, 2].text(0.5, 0.5, 'LIME Explanation\nNot Available', 
                                   ha='center', va='center', transform=axes[i, 2].transAxes, fontsize=8)
                    axes[i, 2].axis('off')
            except Exception as e:
                axes[i, 2].text(0.5, 0.5, f'LIME Failed\n{str(e)[:50]}', 
                               ha='center', va='center', transform=axes[i, 2].transAxes, fontsize=8)
                axes[i, 2].axis('off')
            
            # Print prediction details in console
            print(f"\nSample {i+1}:")
            print(f"  True class: {self.class_names[true_label]}")
            print(f"  Predicted: {self.class_names[pred_label]} ({confidence:.1f}%)")
            print(f"  Top 3 predictions:")
            for j in range(3):
                print(f"    {top_classes[j]}: {top_confidences[j]:.1f}%")
        
        plt.suptitle('Model Explanations and Predictions', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('explanations_predictions.png', dpi=100, bbox_inches='tight')
        plt.show()

    def predict_single_image(self, image_path):
        """Make prediction on a single image"""
        if not os.path.exists(image_path):
            print(f"Error: Image file '{image_path}' not found!")
            return None
        
        # Load and preprocess image
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not read image '{image_path}'!")
            return None
        
        # Preprocess
        img_processed = self.advanced_preprocessing(img)
        img_expanded = np.expand_dims(img_processed, axis=0)
        
        # Make prediction
        pred_probs = self.model.predict(img_expanded, verbose=0)[0]
        pred_label = np.argmax(pred_probs)
        confidence = pred_probs[pred_label] * 100
        
        # Get top 3 predictions
        top_indices = np.argsort(pred_probs)[-3:][::-1]
        
        print(f"\n{'='*50}")
        print("IMAGE PREDICTION RESULT")
        print(f"{'='*50}")
        print(f"Image: {os.path.basename(image_path)}")
        print(f"\nTop Predictions:")
        print("-" * 30)
        
        for idx in top_indices:
            print(f"{self.class_names[idx]}: {pred_probs[idx]*100:.1f}%")
        
        print(f"\nFinal Prediction: {self.class_names[pred_label]} ({confidence:.1f}%)")
        print(f"{'='*50}")
        
        # Display image with prediction
        img_display = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(8, 6))
        plt.imshow(img_display)
        plt.title(f'Prediction: {self.class_names[pred_label]}\nConfidence: {confidence:.1f}%', 
                 fontsize=14, fontweight='bold', color='green' if confidence > 80 else 'orange')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig('single_prediction.png', dpi=100, bbox_inches='tight')
        plt.show()
        
        # Generate explanations for this image
        print("\nGenerating explanations...")
        self.visualize_single_explanation(img_processed, pred_label, pred_probs)
        
        return {
            'predicted_class': self.class_names[pred_label],
            'confidence': confidence,
            'all_probabilities': {self.class_names[i]: float(pred_probs[i]*100) for i in range(len(pred_probs))}
        }

    def visualize_single_explanation(self, img, pred_label, pred_probs):
        """Generate explanations for a single image"""
        img_expanded = np.expand_dims(img, axis=0)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image (denormalized)
        img_display = img.copy()
        img_display = img_display * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
        img_display = np.clip(img_display, 0, 1)
        
        axes[0].imshow(img_display)
        axes[0].set_title(f'Original Image\nPrediction: {self.class_names[pred_label]}\nConfidence: {pred_probs[pred_label]*100:.1f}%', 
                         fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Grad-CAM
        try:
            heatmap = self.get_gradcam_heatmap(img_expanded, self.model, last_conv_layer_name="block_16_project")
            grad_cam_img = self.visualize_gradcam(
                (img_display * 255).astype(np.uint8), 
                heatmap
            )
            axes[1].imshow(grad_cam_img)
            axes[1].set_title('Grad-CAM Heatmap\nRed areas influenced the prediction', fontsize=12)
            axes[1].axis('off')
        except Exception as e:
            axes[1].text(0.5, 0.5, f'Grad-CAM Failed\n{str(e)[:30]}', 
                       ha='center', va='center', transform=axes[1].transAxes)
            axes[1].axis('off')
        
        # LIME
        try:
            explanation = self.apply_lime_explanation(
                self.model, img_expanded, self.class_names, num_samples=300
            )
            
            if explanation is not None:
                temp, mask = explanation.get_image_and_mask(
                    pred_label,
                    positive_only=True,
                    num_features=5,
                    hide_rest=False
                )
                
                lime_img = mark_boundaries(temp, mask)
                axes[2].imshow(lime_img)
                axes[2].set_title('LIME Explanation\nGreen areas support the prediction', fontsize=12)
                axes[2].axis('off')
            else:
                axes[2].text(0.5, 0.5, 'LIME Explanation\nNot Available', 
                           ha='center', va='center', transform=axes[2].transAxes)
                axes[2].axis('off')
        except Exception as e:
            axes[2].text(0.5, 0.5, f'LIME Failed\n{str(e)[:30]}', 
                       ha='center', va='center', transform=axes[2].transAxes)
            axes[2].axis('off')
        
        plt.suptitle('Model Prediction and Explanations', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('single_image_explanations.png', dpi=100, bbox_inches='tight')
        plt.show()
        
        # Print probability distribution
        print(f"\nProbability Distribution:")
        print("-" * 40)
        for i, prob in enumerate(pred_probs):
            print(f"{self.class_names[i]:20s}: {prob*100:5.1f}% {'✓' if i == pred_label else ''}")

    def run_pipeline(self, epochs=20, folds=3):
        print("\n" + "="*50)
        print("FAST TRAFFIC SIGN RECOGNITION SYSTEM")
        print("With Grad-CAM & LIME Explanations")
        print("="*50)

        # Load and preprocess data
        images, labels = self.load_and_preprocess_dataset()
        
        # Split data for final evaluation
        X_train, X_test, y_train, y_test = train_test_split(
            images, labels, test_size=0.2, stratify=labels, random_state=42
        )
        
        print(f"\nData Split:")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Testing samples:  {len(X_test)}")

        # Train with K-Fold cross-validation
        fold_results = self.train_with_kfold(X_train, y_train,
                                             n_folds=folds,
                                             epochs=epochs)

        # Final evaluation on test set
        print(f"\n{'='*50}")
        print("FINAL EVALUATION ON TEST SET")
        print(f"{'='*50}")
        
        acc, f1, prec, rec = self.evaluate_model(X_test, y_test)
        
        # Visualize explanations on test samples
        print(f"\n{'='*50}")
        print("VISUALIZING EXPLANATIONS")
        print(f"{'='*50}")
        self.visualize_explanations(X_test, y_test, num_samples=5)
        
        # Demo prediction on a random test image
        print(f"\n{'='*50}")
        print("DEMO PREDICTION")
        print(f"{'='*50}")
        
        # Try to find an image for demo prediction
        demo_image = None
        for class_name in self.class_names:
            class_path = os.path.join(self.dataset_path, class_name)
            if os.path.exists(class_path):
                images_in_class = [f for f in os.listdir(class_path) 
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                if images_in_class:
                    demo_image = os.path.join(class_path, images_in_class[0])
                    break
        
        if demo_image and os.path.exists(demo_image):
            print(f"\nDemo prediction on: {os.path.basename(demo_image)}")
            self.predict_single_image(demo_image)
        else:
            print("\nNo sample image found for demo prediction.")
        
        # Summary
        print(f"\n{'='*50}")
        print("FINAL SUMMARY")
        print(f"{'='*50}")
        print(f"Model Performance:")
        print(f"  Accuracy:  {acc:.2f}%")
        print(f"  Precision: {prec:.2f}%")
        print(f"  Recall:    {rec:.2f}%")
        print(f"  F1-Score:  {f1:.2f}%")
        
        print(f"\nCross-Validation Results:")
        print(f"  Mean CV Accuracy:  {np.mean(fold_results['accuracies'])*100:.2f}%")
        print(f"  Mean CV F1-Score:  {np.mean(fold_results['f1_scores'])*100:.2f}%")
        
        # Save final model
        self.model.save("final_traffic_sign_model.h5")
        print(f"\nModel saved as 'final_traffic_sign_model.h5'")
        
        # Save class names for future use
        np.save("class_names.npy", self.class_names)
        
        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "cv_results": fold_results
        }


# MAIN
if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    random.seed(42)
    
    print("\n" + "="*50)
    print("TRAFFIC SIGN RECOGNITION SYSTEM")
    print("With Explanations & Predictions")
    print("Using MobileNetV2, 3 folds, 20 epochs")
    print("="*50)
    
    # Initialize and run the system
    ts = AdvancedTrafficSignCNN("dataset/raw_images")
    
    # Run with reduced parameters for speed
    results = ts.run_pipeline(epochs=20, folds=3)
    
    # Function to make predictions on new images
    def predict_new_image(model_wrapper, image_path):
        """Helper function to predict on new images"""
        if os.path.exists("final_traffic_sign_model.h5"):
            print(f"\n{'='*50}")
            print("PREDICTING ON NEW IMAGE")
            print(f"{'='*50}")
            
            # Load the saved model if not already loaded
            if model_wrapper.model is None:
                model_wrapper.model = keras.models.load_model("final_traffic_sign_model.h5")
                model_wrapper.class_names = np.load("class_names.npy", allow_pickle=True)
            
            return model_wrapper.predict_single_image(image_path)
        else:
            print("Model not found. Please run training first.")
            return None
    
    print("\n" + "="*50)
    print("PROCESS COMPLETED SUCCESSFULLY!")
    print("="*50)
    print("\nOutput files created:")
    print("  - final_traffic_sign_model.h5 (trained model)")
    print("  - class_names.npy (class labels)")
    print("  - training_history.png (training plots)")
    print("  - confusion_matrix.png (confusion matrix)")
    print("  - class_accuracy.png (per-class accuracy)")
    print("  - explanations_predictions.png (Grad-CAM & LIME)")
    print("  - single_prediction.png (demo prediction)")
    print("  - single_image_explanations.png (demo explanations)")
    print("\nTo predict on new images:")
    print("  1. Load the model: model = keras.models.load_model('final_traffic_sign_model.h5')")
    print("  2. Use ts.predict_single_image('path/to/your/image.jpg')")
    print("="*50)