# FabGuard AI

Edge AI–Based Defect Classification System for Semiconductor Wafer/Die Images

## Problem Statement
Semiconductor manufacturing generates large volumes of wafer and die inspection images.
Manual or centralized inspection leads to high latency, bandwidth bottlenecks, and
scalability issues. This project explores an Edge AI–based approach for defect
classification directly at the inspection point.

## Phase
Phase-1: Idea & Feasibility

## Approach
- Lightweight CNN-based image classification
- Edge-first inference (no cloud dependency)
- Grayscale semiconductor inspection images
- Designed for future porting to NXP eIQ / i.MX RT series

## Defect Classes (Phase-1)
- Clean
- Crack
- Scratch
- Particle
- Other (expandable)

## Tech Stack
- Python 3
- TensorFlow / Keras
- OpenCV
- NumPy

## Project Structure
- `train.py` – Model training
- `predict.py` – Inference on test images
- `model_utils.py` – Model architecture
- `config.py` – Configuration
- `models/` – Trained model files

## Current Status
- Model trained and tested locally
- Prediction script working successfully
- Phase-1 feasibility demonstrated

## Future Scope
- Dataset expansion (8+ defect classes)
- Model optimization & quantization
- Porting using NXP eIQ
- Real-time camera-based inspection

## Note
Dataset and deployment artifacts will be shared in later hackathon phases.


 

