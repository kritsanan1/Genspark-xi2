# Makefile for PhinIsan-Recognizer
# Thai Traditional Isan Phin Music Pattern Recognition

.PHONY: help install setup download train evaluate app clean test docker run-docker

# Default target
help:
	@echo "PhinIsan-Recognizer - Thai Traditional Phin Pattern Recognition"
	@echo ""
	@echo "Available commands:"
	@echo "  install      - Install Python dependencies"
	@echo "  setup        - Complete project setup"
	@echo "  download     - Download dataset"
	@echo "  train-cnn  - Train CNN model"
	@echo "  train-lstm - Train CNN-LSTM model"
	@echo "  evaluate     - Evaluate models"
	@echo "  app          - Run web application"
	@echo "  clean        - Clean generated files"
	@echo "  test         - Run tests"
	@echo "  docker       - Build Docker image"
	@echo "  run-docker   - Run with Docker"
	@echo "  tensorboard  - Launch TensorBoard"
	@echo ""

# Installation
install:
	@echo "Installing dependencies..."
	pip install --upgrade pip
	pip install -r requirements.txt
	@echo "✅ Installation completed"

# Complete setup
setup:
	@echo "Setting up PhinIsan-Recognizer..."
	python setup.py --all
	@echo "✅ Setup completed"

# Download dataset
download:
	@echo "Downloading dataset..."
	python 01_download_dataset.py --max-videos 10 --use-synthetic
	@echo "✅ Dataset download completed"

# Train CNN model
train-cnn:
	@echo "Training CNN model..."
	python 02_train_cnn.py --epochs 100 --batch-size 32 --use-transfer-learning
	@echo "✅ CNN training completed"

# Train CNN-LSTM model
train-lstm:
	@echo "Training CNN-LSTM model..."
	python 03_train_cnn_lstm.py --lstm-units 128 64 --attention --bidirectional
	@echo "✅ CNN-LSTM training completed"

# Train both models
train: train-cnn train-lstm
	@echo "✅ All models trained"

# Evaluate models
evaluate:
	@echo "Evaluating models..."
	python 04_evaluate.py --compare --output-dir evaluation_results
	@echo "✅ Evaluation completed"

# Run web application
app:
	@echo "Starting web application..."
	python app.py

# Run web application with Gradio
gradio:
	@echo "Starting Gradio interface..."
	GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860 python app.py

# Clean generated files
clean:
	@echo "Cleaning generated files..."
	rm -rf __pycache__
	rm -rf src/__pycache__
	rm -rf .pytest_cache
	rm -rf logs/*
	rm -rf exports/*
	rm -rf evaluation_results/*
	rm -rf audio_samples/correct_predictions/*
	rm -rf audio_samples/incorrect_predictions/*
	find . -name "*.pyc" -delete
	find . -name "*.pyo" -delete
	@echo "✅ Cleanup completed"

# Deep clean (including models and data)
clean-all: clean
	@echo "Deep cleaning..."
	rm -rf dataset/*
	rm -rf models/*
	@echo "⚠️  All data and models removed"

# Run tests
test:
	@echo "Running tests..."
	python -m pytest tests/ -v --cov=src --cov-report=html --cov-report=term
	@echo "✅ Tests completed"

# Build Docker image
docker:
	@echo "Building Docker image..."
	docker build -t phinisan-recognizer .
	@echo "✅ Docker image built"

# Run with Docker
run-docker:
	@echo "Running with Docker..."
	docker run -p 7860:7860 -v $$(pwd)/dataset:/app/dataset -v $$(pwd)/models:/app/models phinisan-recognizer

# Run with Docker Compose
docker-compose:
	@echo "Running with Docker Compose..."
	docker-compose up

# Launch TensorBoard
tensorboard:
	@echo "Launching TensorBoard..."
	tensorboard --logdir=logs --host=0.0.0.0 --port=6006

# Launch Jupyter notebook
jupyter:
	@echo "Starting Jupyter notebook..."
	jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root

# Format code
format:
	@echo "Formatting code..."
	black src/ *.py
	isort src/ *.py
	@echo "✅ Code formatted"

# Lint code
lint:
	@echo "Linting code..."
	flake8 src/ *.py
	mypy src/
	@echo "✅ Linting completed"

# Generate documentation
docs:
	@echo "Generating documentation..."
	cd docs && make html
	@echo "✅ Documentation generated"

# Package for deployment
package:
	@echo "Packaging application..."
	python -m zipapp -o phinisan-recognizer.pyz -m app:main .
	@echo "✅ Application packaged"

# Development setup
dev-setup:
	@echo "Setting up development environment..."
	pip install -r requirements.txt
	pip install -r requirements-dev.txt  # If exists
	pre-commit install  # If pre-commit config exists
	@echo "✅ Development environment ready"

# Quick start (for new users)
quick-start: install setup download
	@echo "🎉 Quick start completed!"
	@echo "Next steps:"
	@echo "1. Train models: make train"
	@echo "2. Run evaluation: make evaluate"
	@echo "3. Start web app: make app"

# Full pipeline
full-pipeline: setup download train evaluate
	@echo "🎉 Full pipeline completed!"
	@echo "You can now run: make app"

# Help for specific targets
help-install:
	@echo "Installation help:"
	@echo "1. Install Python 3.10+"
	@echo "2. Run: make install"
	@echo "3. Run: make setup"

help-training:
	@echo "Training help:"
	@echo "1. Download data: make download"
	@echo "2. Train CNN: make train-cnn"
	@echo "3. Train LSTM: make train-lstm"
	@echo "4. Evaluate: make evaluate"

help-docker:
	@echo "Docker help:"
	@echo "1. Build: make docker"
	@echo "2. Run: make run-docker"
	@echo "3. Compose: make docker-compose"

# System info
info:
	@echo "System Information:"
	@echo "Python: $$(python --version)"
	@echo "TensorFlow: $$(python -c 'import tensorflow as tf; print(tf.__version__)')"
	@echo "Available models:"
	@ls -la models/ 2>/dev/null || echo "No models found"
	@echo "Dataset info:"
	@ls -la dataset/ 2>/dev/null || echo "No dataset found"

# Backup
backup:
	@echo "Creating backup..."
	tar -czf backup_$(shell date +%Y%m%d_%H%M%S).tar.gz \
		--exclude='__pycache__' \
		--exclude='*.pyc' \
		--exclude='logs' \
		--exclude='exports' \
		--exclude='evaluation_results' \
		--exclude='backup_*.tar.gz' \
		.
	@echo "✅ Backup created"

# Restore from backup
restore:
	@echo "Restoring from backup..."
	@echo "Please specify backup file: make restore BACKUP_FILE=backup_xxx.tar.gz"

restore-specific:
	@if [ -z "$(BACKUP_FILE)" ]; then echo "Please specify BACKUP_FILE"; exit 1; fi
	tar -xzf $(BACKUP_FILE)
	@echo "✅ Restore completed from $(BACKUP_FILE)"

# Monitor system resources
monitor:
	@echo "System Resources:"
	@echo "CPU: $$(nproc) cores"
	@echo "Memory: $$(free -h | grep '^Mem:' | awk '{print $$2}')"
	@echo "Disk: $$(df -h . | tail -1 | awk '{print $$2}')"
	@echo "GPU: $$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'Not available')"