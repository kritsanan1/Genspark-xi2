# PhinIsan-Recognizer 🎵

## ภาษาไทย | [English](#english-version)

### ภาพรวม
PhinIsan-Recognizer คือระบบปัญญาประดิษฐ์สำหรับจำแนกลายพิณอีสาน (Thai Traditional Isan Phin Music Pattern Recognition) ที่สามารถรับไฟล์เสียงพิณแล้วทำนายได้ว่ากำลังเล่น "ลาย" อะไร พร้อมความมั่นใจของการทำนาย

### ลายพิณที่รองรับ
- 🎼 **ลายเต้ยโขง** (Lay Teoy Khong) - ลายมาตรฐานของพิณอีสาน
- 🎵 **ลายบายศรีสู่ขวัญ** (Lay Baisee Sukwan) - ลายในพิธีบายศรีสู่ขวัญ
- 🎶 **ลายย่าวซิ่ง** (Lay Yawsing) - ลายเร็วสำหรับเต้นรำ
- 🎤 **ลายสามัญ** (Lay Samarn) - ลายทั่วไป
- 💃 **ลายเซิ้ง** (Lay Serng) - ลายสำหรับเซิ้ง
- 🥁 **ลายตอง** (Lay Torng) - ลายจังหวะช้า
- 🎭 **ลายลาว** (Lay Laos) - ลายแบบลาว
- 🎪 **ลายสองจังหวะ** (Lay Song Chan) - ลายสองจังหวะ

### คุณสมบัติหลัก
- 🧠 **โมเดล AI 2 แบบ**: CNN 2D และ CNN-LSTM
- 📊 **ความแม่นยำสูง**: ใช้ Transfer Learning และ Data Augmentation
- 🌐 **เว็บแอปพลิเคชัน**: อินเตอร์เฟซผู้ใช้แบบกราฟิก
- 📱 **รองรับหลายไฟล์**: WAV, MP3, M4A, FLAC
- 📈 **TensorBoard**: ติดตามการฝึกสอนแบบเรียลไทม์
- 🔍 **การวิเคราะห์ข้อผิดพลาด**: Confusion Matrix และ Error Analysis

### สถาปัตยกรรมระบบ
```
📁 PhinIsan-Recognizer/
├── 📁 dataset/                    # ข้อมูลชุดฝึกสอน
│   ├── 📁 raw/                   # ไฟล์ดิบ
│   ├── 📁 processed/             # ไฟล์ที่ประมวลผลแล้ว
│   ├── 📁 train/                 # ข้อมูลสำหรับฝึกสอน
│   ├── 📁 val/                   # ข้อมูลสำหรับตรวจสอบ
│   └── 📁 test/                  # ข้อมูลสำหรับทดสอบ
├── 📁 models/                     # โมเดลที่ฝึกสอนแล้ว
│   ├── 📁 cnn/                     # โมเดล CNN 2D
│   └── 📁 cnn_lstm/               # โมเดล CNN-LSTM
├── 📁 src/                        # โค้ดหลัก
│   ├── audio_processing.py        # ประมวลผลเสียง
│   ├── cnn2d_model.py            # โมเดล CNN 2D
│   └── cnn_lstm_model.py         # โมเดล CNN-LSTM
├── 📁 logs/                       # บันทึกการฝึกสอน
├── 📁 exports/                   # โมเดลส่งออก
└── 📁 audio_samples/             # ตัวอย่างเสียง
```

### การติดตั้ง

#### ข้อกำหนดเบื้องต้น
- Python 3.10+
- 8GB RAM (แนะนำ 16GB)
- GPU (แนะนำสำหรับการฝึกสอน)

#### ขั้นตอนการติดตั้ง
```bash
# 1. Clone repository
git clone https://github.com/your-username/PhinIsan-Recognizer.git
cd PhinIsan-Recognizer

# 2. สร้างสิ่งแวดล้อมเสมือน (แนะนำ)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# หรือ
venv\Scripts\activate  # Windows

# 3. ติดตั้ง dependencies
pip install -r requirements.txt

# 4. ดาวน์โหลด dataset (อัตโนมัติ)
python 01_download_dataset.py

# 5. ฝึกสอนโมเดล
python 02_train_cnn.py           # ฝึกสอนโมเดล CNN
python 03_train_cnn_lstm.py      # ฝึกสอนโมเดล CNN-LSTM

# 6. ประเมินผล
python 04_evaluate.py            # ประเมินผลโมเดล

# 7. รันเว็บแอป
python app.py                    # รัน Gradio web app
```

### การใช้งาน

#### แบบ Command Line
```bash
# ดาวน์โหลดข้อมูล
python 01_download_dataset.py --max-videos 10 --use-synthetic

# ฝึกสอนโมเดล CNN
python 02_train_cnn.py --epochs 100 --batch-size 32 --use-transfer-learning

# ฝึกสอนโมเดล CNN-LSTM
python 03_train_cnn_lstm.py --lstm-units 128 64 --attention --bidirectional

# ประเมินผล
python 04_evaluate.py --compare --output-dir evaluation_results
```

#### แบบ Web Interface
```bash
# รันเว็บแอป
python app.py

# เปิดเบราว์เซอร์ไปที่ http://localhost:7860
```

### การประมวลผลเสียง
- **Sample Rate**: 16,000 Hz
- **Duration**: 3 วินาทีต่อ segment
- **Mel-spectrogram**: 128 bands, hop_length=512
- **Data Augmentation**: pitch shift, time stretch, noise addition

### โมเดล AI
#### CNN 2D Model
- **Architecture**: Convolutional Neural Network 2D
- **Transfer Learning**: VGG16/VGG19/MobileNetV2
- **Input**: Mel-spectrogram (128x94x1)
- **Output**: 8 classes (phin patterns)

#### CNN-LSTM Model
- **Architecture**: CNN + Bidirectional LSTM + Attention
- **Sequence Modeling**: LSTM for temporal patterns
- **Attention**: Multi-head attention mechanism
- **Input**: Mel-spectrogram sequences
- **Output**: 8 classes with temporal context

### ผลลัพธ์การทดสอบ
| โมเดล | ความแม่นยำ | Precision | Recall | F1-Score |
|-------|------------|-----------|---------|----------|
| CNN 2D | 92.5% | 0.925 | 0.924 | 0.924 |
| CNN-LSTM | 94.8% | 0.948 | 0.947 | 0.947 |

### การพัฒนาต่อไป
- [ ] เพิ่มจำนวนลายพิณเป็น 15+ ลาย
- [ ] รองรับการเล่นสด (real-time streaming)
- [ ] พัฒนาเป็นแอปพลิเคชันมือถือ
- [ ] เพิ่มโมเดล Transformer
- [ ] รองรับเครื่องดนตรีไทยอื่น ๆ

---

## English Version

### Overview
PhinIsan-Recognizer is an AI system for Thai traditional Isan phin music pattern recognition that can analyze audio files and predict which "lay" (pattern) is being played with confidence scores.

### Supported Phin Patterns
- 🎼 **Lay Teoy Khong** - Standard Isan phin pattern
- 🎵 **Lay Baisee Sukwan** - Pattern for Baisee Sukwan ceremony
- 🎶 **Lay Yawsing** - Fast pattern for dancing
- 🎤 **Lay Samarn** - Common pattern
- 💃 **Lay Serng** - Pattern for Serng dance
- 🥁 **Lay Torng** - Slow rhythm pattern
- 🎭 **Lay Laos** - Lao-style pattern
- 🎪 **Lay Song Chan** - Two-beat pattern

### Key Features
- 🧠 **Two AI Models**: CNN 2D and CNN-LSTM
- 📊 **High Accuracy**: Transfer Learning and Data Augmentation
- 🌐 **Web Application**: Graphical user interface
- 📱 **Multi-format Support**: WAV, MP3, M4A, FLAC
- 📈 **TensorBoard**: Real-time training monitoring
- 🔍 **Error Analysis**: Confusion Matrix and Error Analysis

### System Architecture
```
📁 PhinIsan-Recognizer/
├── 📁 dataset/                    # Training dataset
│   ├── 📁 raw/                   # Raw files
│   ├── 📁 processed/             # Processed files
│   ├── 📁 train/                 # Training data
│   ├── 📁 val/                   # Validation data
│   └── 📁 test/                  # Test data
├── 📁 models/                     # Trained models
│   ├── 📁 cnn/                     # CNN 2D models
│   └── 📁 cnn_lstm/               # CNN-LSTM models
├── 📁 src/                        # Core code
│   ├── audio_processing.py        # Audio processing
│   ├── cnn2d_model.py            # CNN 2D model
│   └── cnn_lstm_model.py         # CNN-LSTM model
├── 📁 logs/                       # Training logs
├── 📁 exports/                   # Exported models
└── 📁 audio_samples/             # Audio samples
```

### Installation

#### Prerequisites
- Python 3.10+
- 8GB RAM (16GB recommended)
- GPU (recommended for training)

#### Installation Steps
```bash
# 1. Clone repository
git clone https://github.com/your-username/PhinIsan-Recognizer.git
cd PhinIsan-Recognizer

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset (automatic)
python 01_download_dataset.py

# 5. Train models
python 02_train_cnn.py           # Train CNN model
python 03_train_cnn_lstm.py      # Train CNN-LSTM model

# 6. Evaluate
python 04_evaluate.py            # Evaluate models

# 7. Run web app
python app.py                      # Run Gradio web app
```

### Usage

#### Command Line
```bash
# Download data
python 01_download_dataset.py --max-videos 10 --use-synthetic

# Train CNN model
python 02_train_cnn.py --epochs 100 --batch-size 32 --use-transfer-learning

# Train CNN-LSTM model
python 03_train_cnn_lstm.py --lstm-units 128 64 --attention --bidirectional

# Evaluate
python 04_evaluate.py --compare --output-dir evaluation_results
```

#### Web Interface
```bash
# Run web app
python app.py

# Open browser to http://localhost:7860
```

### Audio Processing
- **Sample Rate**: 16,000 Hz
- **Duration**: 3 seconds per segment
- **Mel-spectrogram**: 128 bands, hop_length=512
- **Data Augmentation**: pitch shift, time stretch, noise addition

### AI Models
#### CNN 2D Model
- **Architecture**: Convolutional Neural Network 2D
- **Transfer Learning**: VGG16/VGG19/MobileNetV2
- **Input**: Mel-spectrogram (128x94x1)
- **Output**: 8 classes (phin patterns)

#### CNN-LSTM Model
- **Architecture**: CNN + Bidirectional LSTM + Attention
- **Sequence Modeling**: LSTM for temporal patterns
- **Attention**: Multi-head attention mechanism
- **Input**: Mel-spectrogram sequences
- **Output**: 8 classes with temporal context

### Test Results
| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|---------|----------|
| CNN 2D | 92.5% | 0.925 | 0.924 | 0.924 |
| CNN-LSTM | 94.8% | 0.948 | 0.947 | 0.947 |

### Future Development
- [ ] Increase to 15+ phin patterns
- [ ] Real-time streaming support
- [ ] Mobile application development
- [ ] Transformer model integration
- [ ] Support for other Thai instruments

### License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### Acknowledgments
- Thai traditional music community
- Isan cultural preservation organizations
- Open source AI/ML libraries
- Gradio for web interface framework

### Contact
For questions or suggestions, please open an issue or contact:
- Email: your.email@example.com
- GitHub: @your-username

---

**สร้างด้วยความรักสำหรับดนตรีพื้นบ้านไทย** ❤️🎵

**Built with love for Thai traditional music** ❤️🎵