"""
CNN-LSTM Model for PhinIsan-Recognizer
Sequence-based classification using CNN feature extraction + LSTM temporal modeling

Features:
- CNN for feature extraction from mel-spectrograms
- LSTM for temporal sequence modeling
- Attention mechanism (optional)
- Bidirectional LSTM support
"""

import os
import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, TimeDistributed,
                                   LSTM, Bidirectional, Dense, Dropout, BatchNormalization,
                                   GlobalAveragePooling2D, Attention, MultiHeadAttention,
                                   LayerNormalization, Reshape, Permute, Flatten)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                          ReduceLROnPlateau, TensorBoard)

logger = logging.getLogger(__name__)

class CNNLSTMConfig:
    """Configuration for CNN-LSTM model"""
    def __init__(self):
        # Input shape
        self.input_shape = (128, 94, 1)  # (n_mels, time_steps, channels)
        self.sequence_length = 94  # Time steps for LSTM
        self.feature_dim = 128     # Frequency bins
        
        # CNN parameters
        self.cnn_filters = [32, 64, 128, 256]
        self.cnn_kernel_sizes = [(3, 3), (3, 3), (3, 3), (3, 3)]
        self.cnn_pool_sizes = [(2, 2), (2, 2), (2, 2), (2, 2)]
        self.cnn_dropout = 0.3
        self.use_batch_norm = True
        self.cnn_activation = 'relu'
        
        # LSTM parameters
        self.lstm_units = [128, 64]
        self.lstm_dropout = 0.3
        self.lstm_recurrent_dropout = 0.2
        self.use_bidirectional = True
        self.return_sequences = True
        
        # Attention parameters
        self.use_attention = True
        self.attention_heads = 4
        self.attention_dim = 64
        
        # Classification parameters
        self.num_classes = 8
        self.dense_units = [256, 128]
        self.dropout_rate = 0.3
        self.classification_activation = 'softmax'
        
        # Training parameters
        self.learning_rate = 0.001
        self.batch_size = 32
        self.epochs = 100
        self.patience = 15
        
        # Model paths
        self.model_path = 'models/cnn_lstm/phin_cnn_lstm_model.h5'
        self.checkpoint_path = 'models/cnn_lstm/checkpoint/cnn_lstm_best.h5'
        self.log_dir = 'logs/cnn_lstm'

class PhinCNNLSTM:
    """CNN-LSTM model for phin pattern recognition with temporal modeling"""
    
    def __init__(self, config: CNNLSTMConfig = None):
        self.config = config or CNNLSTMConfig()
        self.model = None
        self.history = None
        
    def build_cnn_feature_extractor(self, inputs: Input) -> layers.Layer:
        """Build CNN feature extractor"""
        try:
            x = inputs
            
            # CNN blocks for feature extraction
            for i, (filters, kernel_size, pool_size) in enumerate(
                zip(self.config.cnn_filters, self.config.cnn_kernel_sizes, self.config.cnn_pool_sizes)
            ):
                # Conv layers
                x = Conv2D(
                    filters, kernel_size, padding='same',
                    activation=self.config.cnn_activation, name=f'conv2d_{i}_1'
                )(x)
                
                if self.config.use_batch_norm:
                    x = BatchNormalization(name=f'bn_{i}_1')(x)
                
                x = Conv2D(
                    filters, kernel_size, padding='same',
                    activation=self.config.cnn_activation, name=f'conv2d_{i}_2'
                )(x)
                
                if self.config.use_batch_norm:
                    x = BatchNormalization(name=f'bn_{i}_2')(x)
                
                # Pooling
                x = MaxPooling2D(pool_size, name=f'maxpool_{i}')(x)
                
                # Dropout
                x = Dropout(self.config.cnn_dropout, name=f'dropout_cnn_{i}')(x)
            
            return x
            
        except Exception as e:
            logger.error(f"Error building CNN feature extractor: {e}")
            raise
    
    def reshape_for_lstm(self, cnn_features: layers.Layer) -> layers.Layer:
        """Reshape CNN features for LSTM input"""
        try:
            # Get shape: (batch, height, width, channels)
            # We want to treat width as sequence length and flatten height+channels
            
            # Option 1: Flatten height and channels, keep width as sequence
            x = Permute((2, 1, 3))(cnn_features)  # (batch, width, height, channels)
            x = Reshape((-1, x.shape[2] * x.shape[3]))(x)  # (batch, width, height*channels)
            
            return x
            
        except Exception as e:
            logger.error(f"Error reshaping for LSTM: {e}")
            raise
    
    def build_lstm_layers(self, sequence_input: layers.Layer) -> layers.Layer:
        """Build LSTM layers for sequence modeling"""
        try:
            x = sequence_input
            
            # LSTM layers
            for i, units in enumerate(self.config.lstm_units):
                return_seq = self.config.return_sequences if i < len(self.config.lstm_units) - 1 else False
                
                if self.config.use_bidirectional:
                    x = Bidirectional(
                        LSTM(
                            units, return_sequences=return_seq,
                            dropout=self.config.lstm_dropout,
                            recurrent_dropout=self.config.lstm_recurrent_dropout,
                            name=f'lstm_{i}'
                        ),
                        name=f'bidirectional_lstm_{i}'
                    )(x)
                else:
                    x = LSTM(
                        units, return_sequences=return_seq,
                        dropout=self.config.lstm_dropout,
                        recurrent_dropout=self.config.lstm_recurrent_dropout,
                        name=f'lstm_{i}'
                    )(x)
            
            return x
            
        except Exception as e:
            logger.error(f"Error building LSTM layers: {e}")
            raise
    
    def build_attention_layer(self, lstm_output: layers.Layer) -> layers.Layer:
        """Build attention layer"""
        try:
            if not self.config.use_attention:
                return lstm_output
            
            # Multi-head attention
            attention_output = MultiHeadAttention(
                num_heads=self.config.attention_heads,
                key_dim=self.config.attention_dim,
                name='multi_head_attention'
            )(lstm_output, lstm_output)
            
            # Add and normalize
            x = layers.Add(name='attention_add')([lstm_output, attention_output])
            x = LayerNormalization(name='attention_ln')(x)
            
            return x
            
        except Exception as e:
            logger.error(f"Error building attention layer: {e}")
            raise
    
    def build_classification_head(self, features: layers.Layer) -> layers.Layer:
        """Build classification head"""
        try:
            x = features
            
            # Dense layers
            for i, units in enumerate(self.config.dense_units):
                x = Dense(
                    units, activation='relu',
                    name=f'dense_{i}'
                )(x)
                x = Dropout(self.config.dropout_rate, name=f'dropout_dense_{i}')(x)
                
                if self.config.use_batch_norm:
                    x = BatchNormalization(name=f'bn_dense_{i}')(x)
            
            # Output layer
            outputs = Dense(
                self.config.num_classes,
                activation=self.config.classification_activation,
                name='predictions'
            )(x)
            
            return outputs
            
        except Exception as e:
            logger.error(f"Error building classification head: {e}")
            raise
    
    def build_model(self) -> Model:
        """Build complete CNN-LSTM model"""
        try:
            # Input layer
            inputs = Input(shape=self.config.input_shape, name='input')
            
            # CNN feature extraction
            cnn_features = self.build_cnn_feature_extractor(inputs)
            
            # Reshape for sequence processing
            sequence_features = self.reshape_for_lstm(cnn_features)
            
            # LSTM sequence modeling
            lstm_output = self.build_lstm_layers(sequence_features)
            
            # Attention mechanism
            attention_output = self.build_attention_layer(lstm_output)
            
            # Flatten for classification
            if len(attention_output.shape) > 2:
                # If still 3D (batch, sequence, features), take the last timestep
                x = attention_output[:, -1, :]
            else:
                x = attention_output
            
            # Classification head
            outputs = self.build_classification_head(x)
            
            # Create model
            model = Model(inputs=inputs, outputs=outputs, name='PhinCNNLSTM')
            
            self.model = model
            logger.info("Built CNN-LSTM model")
            
            return model
            
        except Exception as e:
            logger.error(f"Error building model: {e}")
            raise
    
    def compile_model(self):
        """Compile the model"""
        try:
            if self.model is None:
                raise ValueError("Model not built")
            
            # Optimizer
            optimizer = Adam(
                learning_rate=self.config.learning_rate,
                clipnorm=1.0  # Gradient clipping
            )
            
            # Compile
            self.model.compile(
                optimizer=optimizer,
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy', 'top_k_categorical_accuracy']
            )
            
            logger.info("Model compiled successfully")
            
        except Exception as e:
            logger.error(f"Error compiling model: {e}")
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
                self.compile_model()
            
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
    
    def get_attention_weights(self, X: np.ndarray) -> np.ndarray:
        """Get attention weights for visualization"""
        try:
            if not self.config.use_attention:
                logger.warning("Attention not enabled in this model")
                return None
            
            # Create a model that outputs attention weights
            attention_layer = None
            for layer in self.model.layers:
                if 'attention' in layer.name.lower():
                    attention_layer = layer
                    break
            
            if attention_layer is None:
                logger.warning("No attention layer found")
                return None
            
            # Create intermediate model
            intermediate_model = Model(
                inputs=self.model.input,
                outputs=attention_layer.output
            )
            
            attention_weights = intermediate_model.predict(X)
            return attention_weights
            
        except Exception as e:
            logger.error(f"Error getting attention weights: {e}")
            return None


def create_cnn_lstm_model(input_shape: Tuple[int, int, int], num_classes: int,
                       use_attention: bool = True, use_bidirectional: bool = True) -> PhinCNNLSTM:
    """Create and return a CNN-LSTM model"""
    try:
        config = CNNLSTMConfig()
        config.input_shape = input_shape
        config.num_classes = num_classes
        config.use_attention = use_attention
        config.use_bidirectional = use_bidirectional
        
        model = PhinCNNLSTM(config)
        model.build_model()
        model.compile_model()
        
        return model
        
    except Exception as e:
        logger.error(f"Error creating CNN-LSTM model: {e}")
        raise


if __name__ == "__main__":
    # Test the CNN-LSTM model
    logging.basicConfig(level=logging.INFO)
    
    # Create model
    model = create_cnn_lstm_model((128, 94, 1), 8)
    
    # Print model summary
    print(model.get_model_summary())
    
    logger.info("CNN-LSTM model test completed!")