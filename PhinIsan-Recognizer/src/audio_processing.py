"""
Audio preprocessing and data augmentation utilities for PhinIsan-Recognizer

Features:
- Audio loading and preprocessing
- Mel-spectrogram generation
- Data augmentation (pitch shift, time stretch, noise addition)
- Background noise mixing (molam style)
- Audio segmentation
"""

import os
import random
import logging
from typing import Tuple, Optional, List, Union
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import tensorflow as tf

logger = logging.getLogger(__name__)

class AudioConfig:
    """Configuration for audio processing"""
    def __init__(self):
        self.sample_rate = 16000
        self.duration = 3.0  # seconds
        self.n_mels = 128
        self.n_fft = 2048
        self.hop_length = 512
        self.win_length = 1024
        self.fmin = 20
        self.fmax = 8000
        self.target_shape = (128, 94, 1)  # (n_mels, time_steps, channels)
        
        # Data augmentation parameters
        self.pitch_shift_range = (-2, 2)  # semitones
        self.time_stretch_range = (0.8, 1.2)
        self.noise_factor = 0.1
        self.background_noise_ratio = 0.3

class AudioPreprocessor:
    """Audio preprocessing utilities for phin music analysis"""
    
    def __init__(self, config: AudioConfig = None):
        self.config = config or AudioConfig()
        
    def load_audio(self, file_path: str, target_sr: int = None) -> Tuple[np.ndarray, int]:
        """Load audio file and resample if necessary"""
        try:
            target_sr = target_sr or self.config.sample_rate
            
            audio, sr = librosa.load(file_path, sr=target_sr, mono=True)
            
            # Trim silence
            audio, _ = librosa.effects.trim(audio, top_db=20)
            
            # Pad or truncate to target duration
            target_length = int(self.config.sample_rate * self.config.duration)
            
            if len(audio) > target_length:
                # Truncate
                audio = audio[:target_length]
            else:
                # Pad with zeros
                audio = np.pad(audio, (0, target_length - len(audio)), mode='constant')
            
            return audio, sr
            
        except Exception as e:
            logger.error(f"Error loading audio {file_path}: {e}")
            raise
    
    def save_audio(self, audio: np.ndarray, file_path: str, sample_rate: int = None):
        """Save audio to file"""
        try:
            sample_rate = sample_rate or self.config.sample_rate
            sf.write(file_path, audio, sample_rate)
            logger.info(f"Saved audio: {file_path}")
        except Exception as e:
            logger.error(f"Error saving audio {file_path}: {e}")
            raise
    
    def compute_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Compute mel-spectrogram"""
        try:
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.config.sample_rate,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length,
                win_length=self.config.win_length,
                n_mels=self.config.n_mels,
                fmin=self.config.fmin,
                fmax=self.config.fmax
            )
            
            # Convert to log scale
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Normalize to [0, 1]
            mel_spec_norm = (mel_spec_db + 80) / 80  # Assuming -80dB minimum
            mel_spec_norm = np.clip(mel_spec_norm, 0, 1)
            
            return mel_spec_norm
            
        except Exception as e:
            logger.error(f"Error computing mel-spectrogram: {e}")
            raise
    
    def mel_spectrogram_to_audio(self, mel_spec: np.ndarray) -> np.ndarray:
        """Convert mel-spectrogram back to audio (approximate)"""
        try:
            # Denormalize
            mel_spec_db = mel_spec * 80 - 80
            mel_spec_linear = librosa.db_to_power(mel_spec_db)
            
            # Griffin-Lim reconstruction
            audio = librosa.feature.inverse.mel_to_audio(
                mel_spec_linear,
                sr=self.config.sample_rate,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length,
                win_length=self.config.win_length
            )
            
            return audio
            
        except Exception as e:
            logger.error(f"Error converting mel-spectrogram to audio: {e}")
            raise
    
    def preprocess_file(self, file_path: str) -> np.ndarray:
        """Complete preprocessing pipeline for a single file"""
        try:
            # Load audio
            audio, _ = self.load_audio(file_path)
            
            # Compute mel-spectrogram
            mel_spec = self.compute_mel_spectrogram(audio)
            
            # Ensure target shape
            if mel_spec.shape != self.config.target_shape[:2]:
                mel_spec = self._resize_spectrogram(mel_spec)
            
            # Add channel dimension
            mel_spec = np.expand_dims(mel_spec, axis=-1)
            
            return mel_spec
            
        except Exception as e:
            logger.error(f"Error preprocessing file {file_path}: {e}")
            raise
    
    def _resize_spectrogram(self, mel_spec: np.ndarray) -> np.ndarray:
        """Resize spectrogram to target dimensions"""
        target_height, target_width = self.config.target_shape[:2]
        current_height, current_width = mel_spec.shape
        
        # Resize height (frequency bins)
        if current_height != target_height:
            mel_spec = np.repeat(mel_spec, target_height // current_height + 1, axis=0)
            mel_spec = mel_spec[:target_height, :]
        
        # Resize width (time steps)
        if current_width != target_width:
            if current_width < target_width:
                # Pad
                pad_width = target_width - current_width
                mel_spec = np.pad(mel_spec, ((0, 0), (0, pad_width)), mode='constant')
            else:
                # Truncate
                mel_spec = mel_spec[:, :target_width]
        
        return mel_spec


class DataAugmentor:
    """Data augmentation utilities for phin music"""
    
    def __init__(self, config: AudioConfig = None):
        self.config = config or AudioConfig()
        
    def pitch_shift(self, audio: np.ndarray, n_semitones: float = None) -> np.ndarray:
        """Apply pitch shifting"""
        try:
            if n_semitones is None:
                n_semitones = random.uniform(*self.config.pitch_shift_range)
            
            return librosa.effects.pitch_shift(
                audio, sr=self.config.sample_rate, n_steps=n_semitones
            )
        except Exception as e:
            logger.error(f"Error applying pitch shift: {e}")
            return audio
    
    def time_stretch(self, audio: np.ndarray, rate: float = None) -> np.ndarray:
        """Apply time stretching"""
        try:
            if rate is None:
                rate = random.uniform(*self.config.time_stretch_range)
            
            return librosa.effects.time_stretch(audio, rate=rate)
        except Exception as e:
            logger.error(f"Error applying time stretch: {e}")
            return audio
    
    def add_noise(self, audio: np.ndarray, noise_factor: float = None) -> np.ndarray:
        """Add random noise"""
        try:
            if noise_factor is None:
                noise_factor = self.config.noise_factor
            
            noise = np.random.normal(0, noise_factor, audio.shape)
            return audio + noise
        except Exception as e:
            logger.error(f"Error adding noise: {e}")
            return audio
    
    def add_background_noise(self, audio: np.ndarray, bg_audio: np.ndarray = None) -> np.ndarray:
        """Add background noise (molam style)"""
        try:
            if bg_audio is None:
                # Generate synthetic background noise
                noise = np.random.normal(0, 0.1, audio.shape)
                # Add some low-frequency components typical of molam
                t = np.linspace(0, len(audio) / self.config.sample_rate, len(audio))
                low_freq = 0.05 * np.sin(2 * np.pi * 50 * t)  # 50 Hz component
                bg_audio = noise + low_freq
            
            # Mix audio and background
            bg_ratio = self.config.background_noise_ratio
            return (1 - bg_ratio) * audio + bg_ratio * bg_audio[:len(audio)]
            
        except Exception as e:
            logger.error(f"Error adding background noise: {e}")
            return audio
    
    def apply_augmentation(self, audio: np.ndarray, 
                          augmentations: List[str] = None) -> np.ndarray:
        """Apply multiple augmentations"""
        try:
            if augmentations is None:
                augmentations = ['pitch_shift', 'time_stretch', 'add_noise']
            
            augmented = audio.copy()
            
            for aug_type in augmentations:
                if aug_type == 'pitch_shift':
                    augmented = self.pitch_shift(augmented)
                elif aug_type == 'time_stretch':
                    augmented = self.time_stretch(augmented)
                elif aug_type == 'add_noise':
                    augmented = self.add_noise(augmented)
                elif aug_type == 'background_noise':
                    augmented = self.add_background_noise(augmented)
            
            # Ensure audio stays in valid range
            augmented = np.clip(augmented, -1, 1)
            
            return augmented
            
        except Exception as e:
            logger.error(f"Error applying augmentations: {e}")
            return audio
    
    def augment_spectrogram(self, mel_spec: np.ndarray) -> np.ndarray:
        """Apply augmentations to mel-spectrogram"""
        try:
            augmented = mel_spec.copy()
            
            # Frequency masking
            if random.random() < 0.3:
                freq_mask_param = random.randint(1, 10)
                f0 = random.randint(0, max(1, augmented.shape[0] - freq_mask_param))
                augmented[f0:f0 + freq_mask_param, :] = 0
            
            # Time masking
            if random.random() < 0.3:
                time_mask_param = random.randint(1, 10)
                t0 = random.randint(0, max(1, augmented.shape[1] - time_mask_param))
                augmented[:, t0:t0 + time_mask_param] = 0
            
            # Random scaling
            if random.random() < 0.3:
                scale = random.uniform(0.8, 1.2)
                augmented *= scale
            
            return augmented
            
        except Exception as e:
            logger.error(f"Error augmenting spectrogram: {e}")
            return mel_spec


class AudioDataset:
    """Dataset utilities for loading and preprocessing audio files"""
    
    def __init__(self, data_dir: str, config: AudioConfig = None):
        self.data_dir = Path(data_dir)
        self.config = config or AudioConfig()
        self.preprocessor = AudioPreprocessor(self.config)
        self.augmentor = DataAugmentor(self.config)
        
    def load_dataset(self, split: str = 'train', augment: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset for a specific split"""
        try:
            split_dir = self.data_dir / split
            
            if not split_dir.exists():
                raise ValueError(f"Split directory not found: {split_dir}")
            
            X = []
            y = []
            
            # Get all pattern directories
            pattern_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
            pattern_mapping = {pattern.name: idx for idx, pattern in enumerate(pattern_dirs)}
            
            logger.info(f"Loading {split} dataset from {len(pattern_dirs)} patterns")
            
            for pattern_dir in pattern_dirs:
                pattern_name = pattern_dir.name
                pattern_idx = pattern_mapping[pattern_name]
                
                # Get all audio files in this pattern
                audio_files = list(pattern_dir.glob("*.wav"))
                
                logger.info(f"Pattern {pattern_name}: {len(audio_files)} files")
                
                for audio_file in audio_files:
                    try:
                        # Load and preprocess
                        mel_spec = self.preprocessor.preprocess_file(str(audio_file))
                        
                        # Apply augmentation if training
                        if augment and split == 'train':
                            mel_spec = self.augmentor.augment_spectrogram(mel_spec)
                        
                        X.append(mel_spec)
                        y.append(pattern_idx)
                        
                    except Exception as e:
                        logger.error(f"Error processing {audio_file}: {e}")
                        continue
            
            if not X:
                raise ValueError(f"No valid audio files found in {split_dir}")
            
            X = np.array(X)
            y = np.array(y)
            
            logger.info(f"Loaded {split} dataset: X.shape={X.shape}, y.shape={y.shape}")
            
            return X, y
            
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise
    
    def get_pattern_names(self, split: str = 'train') -> List[str]:
        """Get list of pattern names for a split"""
        split_dir = self.data_dir / split
        pattern_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
        return [d.name for d in sorted(pattern_dirs)]


def create_sample_audio(output_dir: str, num_samples: int = 5):
    """Create sample audio files for testing"""
    try:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        config = AudioConfig()
        preprocessor = AudioPreprocessor(config)
        augmentor = DataAugmentor(config)
        
        for i in range(num_samples):
            # Generate synthetic audio
            duration = 3.0
            sample_rate = config.sample_rate
            t = np.linspace(0, duration, int(sample_rate * duration))
            
            # Create phin-like sound
            freq = 220 + i * 50  # Different base frequencies
            audio = np.sin(2 * np.pi * freq * t)
            
            # Add harmonics
            for harmonic in range(2, 5):
                audio += (1/harmonic) * np.sin(2 * np.pi * freq * harmonic * t)
            
            # Apply some augmentation
            audio = augmentor.apply_augmentation(audio, ['pitch_shift', 'add_noise'])
            
            # Save original
            original_path = output_path / f"sample_{i}_original.wav"
            preprocessor.save_audio(audio, str(original_path), sample_rate)
            
            # Compute mel-spectrogram
            mel_spec = preprocessor.compute_mel_spectrogram(audio)
            
            # Save mel-spectrogram image (optional)
            spec_path = output_path / f"sample_{i}_mel_spec.npy"
            np.save(spec_path, mel_spec)
            
            logger.info(f"Created sample {i}: {original_path}")
        
        logger.info(f"Created {num_samples} sample audio files in {output_path}")
        
    except Exception as e:
        logger.error(f"Error creating sample audio: {e}")


if __name__ == "__main__":
    # Test the audio processing pipeline
    logging.basicConfig(level=logging.INFO)
    
    # Create sample audio
    create_sample_audio("audio_samples/test_samples")
    
    logger.info("Audio processing pipeline test completed!")