# Visual Entropy to Binary Mapping Protocol

This repository is part of a project that bridges the gap between human visual entropy and binary data. Utilizing an interactive visual memory sequence, the software captures human cognitive interaction and converts it into a distinct binary structure.

This repository contains a modular Python backend package that exposes core algorithmic functionalities for integration into arbitrary client-side application workflows.

⚠️ Disclaimer: This codebase is currently an early-stage academic proof of concept. While the underlying logic functions as intended, the implementation is research-grade, fragile, and not optimized for production environments.

---

## 🔬 Academic Abstract & Prior Art Record

### Core Methodology
The system maps human cognitive interaction with entropy into programmatic data structures. By presenting a user with a visual sequence, the software establishes a cognitive feedback loop. The user's recall performance and interaction patterns are then captured, normalized, and quantized into reproducible binary strings. 

### Key Architectural Mechanisms
* **Entropy Generation:** Prepare a segmentation of an image into approximately equally sized pieces. Each is encoded to it's own binary shape descriptor. An external UI allows the user to select specific seqments.
* **Cognitive Capture Interface:** A gamified memory sequence interface that monitors and records precise user input choices.
* **Binary Quantization Engine:** The algorithmic layer that translates the user's sequential interaction data into a finalized binary array output.

---

## 🚀 Getting Started (Non-Commercial Research)

### Prerequisites
* Python 3.8 onwards.

### Installation & Execution
```bash
# Clone the repository
git clone https://github.com/apadartha-code/keymaker-proto.git

# Navigate into the project folder
cd keymaker-proto/src

# Test the project
python -m imagegame.imagegame
```

---

## 📜 Legal Status & Licensing

* **Defensive Publication:** This repository serves as a formal defensive publication of an ongoing academic research project. The architectural concepts, algorithmic logic, and source code contained herein are copyrighted by the author(s) and establish public prior art as of the cryptographic repository commit timestamp.
* **Non-Commercial Use:** This project is licensed under the **PolyForm Noncommercial License 1.0.0**. You are free to view, copy, study, and modify this codebase strictly for educational, academic research, or hobbyist purposes.
* **Commercial Exploitation:** Any commercial, enterprise, or for-profit utilization, distribution, or derivative development of this codebase or its underlying architectural logic is strictly prohibited under the public license. 
* **Inquiries:** If your organization is interested in utilizing, scaling, or commercially licensing this work, please contact the **[author](mailto:arnob.second@gmail.com)** directly at to arrange a commercial contract or research partnership.