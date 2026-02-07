# FabGuard AI

Edge AI–Based Defect Classification System for Semiconductor Wafer/Die Images

## Phase

Phase 1 – Idea & Feasibility

## Problem Statement

Semiconductor manufacturing generates large volumes of wafer and die inspection images
using optical microscopes, SEM, and AFM tools. Manual or centralized inspection leads to
high latency, bandwidth bottlenecks, and scalability issues.

This project explores an Edge AI–based approach for defect classification directly at
the inspection point.

## Approach

- Lightweight CNN-based image classification
- Edge-first inference (no cloud dependency)
- Designed for future deployment using NXP eIQ

## Defect Classes (Phase 1 – Demo)

- Clean
- Crack
- Scratch
- Particle
- Other

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- OpenCV

## Current Status

- Model trained locally
- Inference working via `predict.py`
- Phase 1 feasibility demonstrated

## Future Scope

- Expand dataset to 8+ defect classes
- Model optimization & quantization
- Porting to NXP i.MX RT using eIQ
- Real-time inspection pipeline

## Note

Dataset and deployment artifacts will be shared in later hackathon phases.
