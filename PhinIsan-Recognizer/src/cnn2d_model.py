"""
CNN 2D Model for PhinIsan-Recognizer
Mel-spectrogram based classification using 2D CNN

Features:
- 2D CNN for mel-spectrogram classification
- Transfer learning support (VGGish, YamNet)
- Multiple architecture options
- Customizable layers and parameters
"""

import os
import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import VGG16, VGG19, MobileNetV2
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, Flatten, 
                                   Dense, Dropout, BatchNormalization, 
                                   GlobalAveragePooling2D, Activation)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint, 
                                          ReduceLROnPlateau, TensorBoard)

logger = logging.getLogger(__name__)

class CNN2DConfig:
    """Configuration for CNN 2D model"""
    def __init__(self):
        # Input shape
        self.input_shape = (128, 94, 1)  # (n_mels, time_steps, channels)
        
        # Architecture parameters
        self.num_classes = 8  # Number of phin patterns
        self.dropout_rate = 0.3
        self.use_batch_norm = True
        self.activation = 'relu'
        self.pooling = 'max'
        
        # Training parameters
        self.learning_rate = 0.001
        self.batch_size = 32
        self.epochs = 100
        self.patience = 15
        
        # Transfer learning
        self.use_transfer_learning = True
        self.transfer_model = 'VGG16'  # VGG16, VGG19, MobileNetV2
        self.freeze_base = True
        self.unfreeze_at = 50  # Epoch to unfreeze base model
        
        # Model paths
        self.model_path = 'models/cnn/phin_cnn2d_model.h5'
        self.checkpoint_path = 'models/cnn/checkpoint/cnn2d_best.h5'
        self.log_dir = 'logs/cnn'

class PhinCNN2D:
    """2D CNN model for phin pattern recognition from mel-spectrogram"""
    
    def __init__(self, config: CNN2DConfig = None):
        self.config = config or CNN2DConfig()
        self.model = None
        self.history = None
        
    def build_custom_cnn(self) -> Model:
        """Build custom CNN architecture"""
        try:
            inputs = Input(shape=self.config.input_shape)
            x = inputs
            
            # Block 1
            x = Conv2D(32, (3, 3), padding='same', activation=self.config.activation)(x)
            if self.config.use_batch_norm:
                x = BatchNormalization()(x)
            x = Conv2D(32, (3, 3), padding='same', activation=self.config.activation)(x)
            if self.config.use_batch_norm:
                x = BatchNormalization()(x)
            x = MaxPooling2D((2, 2))(x)
            x = Dropout(self.config.dropout_rate * 0.5)(x)
            
            # Block 2
            x = Conv2D(64, (3, 3), padding='same', activation=self.config.activation)(x)
            if self.config.use_batch_norm:
                x = BatchNormalization()(x)
            x = Conv2D(64, (3, 3), padding='same', activation=self.config.activation)(x)
            if self.config.use_batch_norm:
                x = BatchNormalization()(x)
            x = MaxPooling2D((2, 2))(x)
            x = Dropout(self.config.dropout_rate)(x)
            
            # Block 3
            x = Conv2D(128, (3, 3), padding='same', activation=self.config.activation)(x)
            if self.config.use_batch_norm:
                x = BatchNormalization()(x)
            x = Conv2D(128, (3, 3), padding='same', activation=self.config.activation)(x)
            if self.config.use_batch_norm:
                x = BatchNormalization()(x)
            x = MaxPooling2D((2, 2))(x)
            x = Dropout(self.config.dropout_rate)(x)
            
            # Block 4
            x = Conv2D(256, (3, 3), padding='same', activation=self.config.activation)(x)
            if self.config.use_batch_norm:
                x = BatchNormalization()(x)
            x = Conv2D(256, (3, 3), padding='same', activation=self.config.activation)(x)
            if self.config.use_batch_norm:
                x = BatchNormalization()(x)
            x = MaxPooling2D((2, 2))(x)
            x = Dropout(self.config.dropout_rate)(x)
            
            # Global average pooling
            x = GlobalAveragePooling2D()(x)
            x = Dropout(self.config.dropout_rate)(x)
            
            # Dense layers
            x = Dense(512, activation=self.config.activation)(x)
            x = Dropout(self.config.dropout_rate)(x)
            x = Dense(256, activation=self.config.activation)(x)
            x = Dropout(self.config.dropout_rate * 0.5)(x)
            
            # Output layer
            outputs = Dense(self.config.num_classes, activation='softmax')(x)
            
            model = Model(inputs=inputs, outputs=outputs, name='PhinCNN2D')
            
            logger.info("Built custom CNN model")
            return model
            
        except Exception as e:
            logger.error(f"Error building custom CNN: {e}")
            raise
    
    def build_transfer_learning_model(self) -> Model:
        """Build transfer learning model"""
        try:
            inputs = Input(shape=self.config.input_shape)
            
            # Handle grayscale input for pre-trained models
            if self.config.input_shape[-1] == 1:
                x = layers.Concatenate(axis=-1)([inputs, inputs, inputs])
            else:
                x = inputs
            
            # Load pre-trained base model
            if self.config.transfer_model == 'VGG16':
                base_model = VGG16(
                    weights='imagenet',
                    include_top=False,
                    input_tensor=x
                )
            elif self.config.transfer_model == 'VGG19':
                base_model = VGG19(
                    weights='imagenet',
                    include_top=False,
                    input_tensor=x
                )
            elif self.config.transfer_model == 'MobileNetV2':
                base_model = MobileNetV2(
                    weights='imagenet',
                    include_top=False,
                    input_tensor=x
                )
            else:
                raise ValueError(f"Unsupported transfer model: {self.config.transfer_model}")
            
            # Freeze base model if specified
            if self.config.freeze_base:
                base_model.trainable = False
            
            # Add custom top layers
            x = base_model.output
            x = GlobalAveragePooling2D()(x)
            x = Dropout(self.config.dropout_rate)(x)
            x = Dense(512, activation=self.config.activation)(x)
            x = Dropout(self.config.dropout_rate)(x)
            x = Dense(256, activation=self.config.activation)(x)
            x = Dropout(self.config.dropout_rate * 0.5)(x)
            
            # Output layer
            outputs = Dense(self.config.num_classes, activation='softmax')(x)
            
            model = Model(inputs=inputs, outputs=outputs)
            
            logger.info(f"Built transfer learning model with {self.config.transfer_model}")
            return model
            
        except Exception as e:
            logger.error(f"Error building transfer learning model: {e}")
            raise
    
    def build_model(self) -> Model:
        """Build the model based on configuration"""
        try:
            if self.config.use_transfer_learning:
                model = self.build_transfer_learning_model()
            else:
                model = self.build_custom_cnn()
            
            # Compile model
            model.compile(
                optimizer=Adam(learning_rate=self.config.learning_rate),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy', 'top_k_categorical_accuracy']
            )
            
            self.model = model
            logger.info("Model built and compiled successfully")
            
            return model
            
        except Exception as e:
            logger.error(f"Error building model: {e}")
            raise
    
    def get_callbacks(self) -> List[callbacks.Callback]:
        """Get training callbacks"""
        try:
            # Create directories
            os.makedirs(os.path.dirname(self.config.checkpoint_path), exist_ok=True)
            os.makedirs(self.config.log_dir, exist_ok=True)
            
            callbacks_list = [
                # Model checkpoint
                ModelCheckpoint(
                    filepath=self.config.checkpoint_path,
                    monitor='val_accuracy',
                    save_best_only=True,
                    save_weights_only=False,
                    verbose=1
                ),
                
                # Early stopping
                EarlyStopping(
                    monitor='val_accuracy',
                    patience=self.config.patience,
                    restore_best_weights=True,
                    verbose=1
                ),
                
                # Learning rate reduction
                ReduceLROnPlateau(
                    monitor='val_accuracy',
                    factor=0.5,
                    patience=self.config.patience // 2,
                    min_lr=1e-7,
                    verbose=1
                ),
                
                # TensorBoard
                TensorBoard(
                    log_dir=self.config.log_dir,
                    histogram_freq=1,
                    write_graph=True,
                    write_images=True,
                    update_freq='epoch'
                )
            ]
            
            return callbacks_list
            
        except Exception as e:
            logger.error(f"Error creating callbacks: {e}")
            raise
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray) -> dict:
        """Train the model"""
        try:
            if self.model is None:
                self.build_model()
            
            # Get callbacks
            callbacks_list = self.get_callbacks()
            
            # Train model
            logger.info("Starting model training...")
            self.history = self.model.fit(
                X_train, y_train,
                batch_size=self.config.batch_size,
                epochs=self.config.epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks_list,
                verbose=1
            )
            
            logger.info("Model training completed")
            return self.history.history
            
        except Exception as e:
            logger.error(f"Error training model: {e}")
            raise
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        try:
            if self.model is None:
                raise ValueError("Model not built or loaded")
            
            predictions = self.model.predict(X)
            return predictions
            
        except Exception as e:
            logger.error(f"Error making predictions: {e}")
            raise
    
    def predict_class(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels"""
        try:
            predictions = self.predict(X)
            return np.argmax(predictions, axis=1)
            
        except Exception as e:
            logger.error(f"Error predicting classes: {e}")
            raise
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities"""
        return self.predict(X)
    
    def save_model(self, path: str = None):
        """Save the model"""
        try:
            if self.model is None:
                raise ValueError("Model not built")
            
            save_path = path or self.config.model_path
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            self.model.save(save_path)
            logger.info(f"Model saved to {save_path}")
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise
    
    def load_model(self, path: str = None):
        """Load the model"""
        try:
            load_path = path or self.config.model_path
            
            if not os.path.exists(load_path):
                raise FileNotFoundError(f"Model file not found: {load_path}")
            
            self.model = keras.models.load_model(load_path)
            logger.info(f"Model loaded from {load_path}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def get_model_summary(self) -> str:
        """Get model summary"""
        if self.model is None:
            return "Model not built"
        
        summary_list = []
        self.model.summary(print_fn=lambda x: summary_list.append(x))
        return '\n'.join(summary_list)
    
    def unfreeze_base_model(self):
        """Unfreeze base model layers for fine-tuning"""
        try:
            if not self.config.use_transfer_learning:
                logger.warning("Not using transfer learning, skipping unfreeze")
                return
            
            if self.model is None:
                raise ValueError("Model not built")
            
            # Find and unfreeze base model
            for layer in self.model.layers:
                if hasattr(layer, 'trainable') and 'model' in layer.name.lower():
                    layer.trainable = True
                    logger.info(f"Unfroze layer: {layer.name}")
            
            # Recompile model
            self.model.compile(
                optimizer=Adam(learning_rate=self.config.learning_rate * 0.1),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy', 'top_k_categorical_accuracy']
            )
            
            logger.info("Base model unfrozen and model recompiled")
            
        except Exception as e:
            logger.error(f"Error unfreezing base model: {e}")
            raise


def create_cnn2d_model(input_shape: Tuple[int, int, int], num_classes: int,
                        use_transfer_learning: bool = True) -> PhinCNN2D:
    """Create and return a CNN2D model"""
    try:
        config = CNN2DConfig()
        config.input_shape = input_shape
        config.num_classes = num_classes
        config.use_transfer_learning = use_transfer_learning
        
        model = PhinCNN2D(config)
        model.build_model()
        
        return model
        
    except Exception as e:
        logger.error(f"Error creating CNN2D model: {e}")
        raise


if __name__ == "__main__":
    # Test the CNN2D model
    logging.basicConfig(level=logging.INFO)
    
    # Create model
    model = create_cnn2d_model((128, 94, 1), 8)
    
    # Print model summary
    print(model.get_model_summary())
    
    logger.info("CNN2D model test completed!")