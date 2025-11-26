#!/usr/bin/env python3
"""
Gradio web application for PhinIsan-Recognizer
Real-time phin pattern recognition with web interface

Features:
- Upload audio files (wav, mp3, m4a)
- Real-time prediction with confidence scores
- Visualize mel-spectrogram
- Multiple model support
- Thai and English interface
"""

import os
import sys
import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import gradio as gr
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append('src')

from audio_processing import AudioConfig, AudioPreprocessor
from cnn2d_model import PhinCNN2D, CNN2DConfig
from cnn_lstm_model import PhinCNNLSTM, CNNLSTMConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Thai translations
THAI_TRANSLATIONS = {
    'title': 'PhinIsan-Recognizer: ระบบจำแนกลายพิณอีสาน',
    'description': 'อัปโหลดไฟล์เสียงพิณอีสาน เพื่อจำแนกลายดนตรี',
    'upload_audio': 'อัปโหลดไฟล์เสียง',
    'select_model': 'เลือกโมเดล',
    'predict': 'ทำนายผล',
    'clear': 'ล้างข้อมูล',
    'result': 'ผลลัพธ์',
    'confidence': 'ความมั่นใจ',
    'pattern': 'ลาย',
    'spectrogram': 'สเปกโทรแกรม',
    'audio_player': 'เล่นเสียง',
    'processing': 'กำลังประมวลผล...',
    'error': 'เกิดข้อผิดพลาด',
    'success': 'สำเร็จ',
    'supported_formats': 'รองรับไฟล์: WAV, MP3, M4A, FLAC ขนาดไม่เกิน 10MB',
    'phin_patterns': {
        'lay_teoy_khong': 'ลายเต้ยโขง',
        'lay_baisee_sukwan': 'ลายบายศรีสู่ขวัญ',
        'lay_yawsing': 'ลายย่าวซิ่ง',
        'lay_samarn': 'ลายสามัญ',
        'lay_serng': 'ลายเซิ้ง',
        'lay_torng': 'ลายตอง',
        'lay_laos': 'ลายลาว',
        'lay_songchan': 'ลายสองจังหวะ'
    }
}

class PhinRecognizerApp:
    """Gradio web application for PhinIsan-Recognizer"""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models = {}
        self.audio_config = AudioConfig()
        self.audio_preprocessor = AudioPreprocessor(self.audio_config)
        
        # Load models
        self.load_models()
        
        # Pattern names
        self.pattern_names = [
            'lay_teoy_khong', 'lay_baisee_sukwan', 'lay_yawsing', 
            'lay_samarn', 'lay_serng', 'lay_torng', 'lay_laos', 'lay_songchan'
        ]
    
    def load_models(self):
        """Load trained models"""
        try:
            # CNN 2D Model
            cnn_path = self.models_dir / "cnn" / "phin_cnn2d_model.h5"
            if cnn_path.exists():
                logger.info(f"Loading CNN 2D model from {cnn_path}")
                cnn_model = PhinCNN2D()
                cnn_model.load_model(str(cnn_path))
                self.models['CNN 2D'] = cnn_model
                logger.info("CNN 2D model loaded successfully")
            else:
                logger.warning(f"CNN 2D model not found at {cnn_path}")
            
            # CNN-LSTM Model
            cnn_lstm_path = self.models_dir / "cnn_lstm" / "phin_cnn_lstm_model.h5"
            if cnn_lstm_path.exists():
                logger.info(f"Loading CNN-LSTM model from {cnn_lstm_path}")
                cnn_lstm_model = PhinCNNLSTM()
                cnn_lstm_model.load_model(str(cnn_lstm_path))
                self.models['CNN-LSTM'] = cnn_lstm_model
                logger.info("CNN-LSTM model loaded successfully")
            else:
                logger.warning(f"CNN-LSTM model not found at {cnn_lstm_path}")
            
            if not self.models:
                logger.error("No models loaded. Please train models first.")
                raise RuntimeError("No models available")
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise
    
    def preprocess_audio(self, audio_file) -> np.ndarray:
        """Preprocess uploaded audio file"""
        try:
            # Save uploaded file to temporary location
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_path = tmp_file.name
                
                # Copy file content
                if hasattr(audio_file, 'name'):
                    # Gradio file object
                    import shutil
                    shutil.copy(audio_file.name, tmp_path)
                else:
                    # Path object
                    import shutil
                    shutil.copy(str(audio_file), tmp_path)
            
            # Load and preprocess audio
            audio, sr = self.audio_preprocessor.load_audio(tmp_path)
            mel_spec = self.audio_preprocessor.compute_mel_spectrogram(audio)
            
            # Ensure correct shape for model input
            if len(mel_spec.shape) == 2:
                mel_spec = np.expand_dims(mel_spec, axis=-1)  # Add channel dimension
            if len(mel_spec.shape) == 3:
                mel_spec = np.expand_dims(mel_spec, axis=0)  # Add batch dimension
            
            # Clean up
            os.unlink(tmp_path)
            
            return mel_spec
            
        except Exception as e:
            logger.error(f"Error preprocessing audio: {e}")
            raise
    
    def predict_pattern(self, audio_input, model_name: str) -> Tuple[str, float, np.ndarray]:
        """Predict phin pattern from audio"""
        try:
            if model_name not in self.models:
                raise ValueError(f"Model {model_name} not available")
            
            model = self.models[model_name]
            
            # Preprocess audio
            mel_spec = self.preprocess_audio(audio_input)
            
            # Make prediction
            predictions = model.predict_proba(mel_spec)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class_idx]
            
            # Get pattern name
            pattern_name = self.pattern_names[predicted_class_idx]
            
            return pattern_name, confidence, mel_spec[0]
            
        except Exception as e:
            logger.error(f"Error predicting pattern: {e}")
            raise
    
    def create_spectrogram_plot(self, mel_spec: np.ndarray) -> plt.Figure:
        """Create mel-spectrogram visualization"""
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Remove channel dimension if present
            if len(mel_spec.shape) == 3:
                mel_spec = mel_spec.squeeze(-1)
            
            # Create spectrogram plot
            im = ax.imshow(mel_spec, aspect='auto', origin='lower', cmap='viridis')
            ax.set_title('Mel-Spectrogram')
            ax.set_xlabel('Time Frames')
            ax.set_ylabel('Frequency Bins')
            
            # Add colorbar
            plt.colorbar(im, ax=ax, label='Magnitude')
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            logger.error(f"Error creating spectrogram plot: {e}")
            raise
    
    def create_confidence_plot(self, confidence: float, pattern_name: str) -> plt.Figure:
        """Create confidence score visualization"""
        try:
            fig, ax = plt.subplots(figsize=(8, 2))
            
            # Create horizontal bar chart
            ax.barh(['Confidence'], [confidence], color='lightblue', height=0.3)
            ax.set_xlim(0, 1)
            ax.set_xlabel('Confidence Score')
            ax.set_title(f'Prediction Confidence: {pattern_name}')
            
            # Add confidence value as text
            ax.text(confidence + 0.02, 0, f'{confidence:.3f}', 
                   va='center', fontweight='bold')
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            logger.error(f"Error creating confidence plot: {e}")
            raise
    
    def process_audio(self, audio_file, model_name: str, language: str = 'th'):
        """Process audio file and return results"""
        try:
            if audio_file is None:
                return self.get_error_message("กรุณาอัปโหลดไฟล์เสียง", language)
            
            if not self.models:
                return self.get_error_message("ไม่มีโมเดลที่โหลดไว้", language)
            
            # Predict pattern
            pattern_name, confidence, mel_spec = self.predict_pattern(audio_file, model_name)
            
            # Get Thai pattern name
            thai_pattern_name = THAI_TRANSLATIONS['phin_patterns'].get(pattern_name, pattern_name)
            
            # Create visualizations
            spec_fig = self.create_spectrogram_plot(mel_spec)
            conf_fig = self.create_confidence_plot(confidence, pattern_name)
            
            # Prepare results
            if language == 'th':
                result_text = f"**ลายที่ทำนาย:** {thai_pattern_name}\n"
                result_text += f"**ความมั่นใจ:** {confidence:.3f}"
            else:
                result_text = f"**Predicted Pattern:** {pattern_name}\n"
                result_text += f"**Confidence:** {confidence:.3f}"
            
            return result_text, spec_fig, conf_fig
            
        except Exception as e:
            logger.error(f"Error processing audio: {e}")
            return self.get_error_message(f"เกิดข้อผิดพลาด: {str(e)}", language)
    
    def get_error_message(self, error_msg: str, language: str = 'th') -> Tuple[str, None, None]:
        """Get localized error message"""
        if language == 'th':
            return f"**ข้อผิดพลาด:** {error_msg}", None, None
        else:
            return f"**Error:** {error_msg}", None, None
    
    def create_interface(self):
        """Create Gradio interface"""
        try:
            # Define interface
            with gr.Blocks(title=THAI_TRANSLATIONS['title']) as app:
                
                # Header
                gr.Markdown(f"# {THAI_TRANSLATIONS['title']}")
                gr.Markdown(THAI_TRANSLATIONS['description'])
                
                # Language selection
                with gr.Row():
                    language = gr.Radio(
                        choices=['th', 'en'],
                        value='th',
                        label="ภาษา / Language"
                    )
                
                # Input section
                with gr.Row():
                    with gr.Column():
                        audio_input = gr.Audio(
                            label=THAI_TRANSLATIONS['upload_audio'],
                            type="filepath"
                        )
                        
                        model_dropdown = gr.Dropdown(
                            choices=list(self.models.keys()),
                            value=list(self.models.keys())[0] if self.models else None,
                            label=THAI_TRANSLATIONS['select_model']
                        )
                        
                        with gr.Row():
                            predict_btn = gr.Button(THAI_TRANSLATIONS['predict'], variant="primary")
                            clear_btn = gr.Button(THAI_TRANSLATIONS['clear'])
                        
                        gr.Markdown(THAI_TRANSLATIONS['supported_formats'])
                    
                    with gr.Column():
                        result_output = gr.Markdown(label=THAI_TRANSLATIONS['result'])
                        spectrogram_plot = gr.Plot(label=THAI_TRANSLATIONS['spectrogram'])
                        confidence_plot = gr.Plot(label=THAI_TRANSLATIONS['confidence'])
                
                # Examples
                gr.Examples(
                    examples=[
                        ["audio_samples/sample_phin_1.wav", "CNN 2D", "th"],
                        ["audio_samples/sample_phin_2.wav", "CNN-LSTM", "th"]
                    ],
                    inputs=[audio_input, model_dropdown, language],
                    outputs=[result_output, spectrogram_plot, confidence_plot],
                    fn=self.process_audio,
                    cache_examples=False
                )
                
                # Event handlers
                predict_btn.click(
                    fn=self.process_audio,
                    inputs=[audio_input, model_dropdown, language],
                    outputs=[result_output, spectrogram_plot, confidence_plot]
                )
                
                clear_btn.click(
                    fn=lambda: (None, None, None, None),
                    outputs=[audio_input, result_output, spectrogram_plot, confidence_plot]
                )
            
            return app
            
        except Exception as e:
            logger.error(f"Error creating interface: {e}")
            raise
    
    def launch(self, share: bool = False, server_name: str = "0.0.0.0", server_port: int = 7860):
        """Launch the Gradio app"""
        try:
            app = self.create_interface()
            logger.info(f"Launching PhinIsan-Recognizer app on {server_name}:{server_port}")
            
            app.launch(
                share=share,
                server_name=server_name,
                server_port=server_port,
                inbrowser=False
            )
            
        except Exception as e:
            logger.error(f"Error launching app: {e}")
            raise

def main():
    """Main function"""
    try:
        # Create app
        app = PhinRecognizerApp()
        
        # Launch
        app.launch(share=False)
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()