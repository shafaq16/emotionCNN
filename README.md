# Emotion classification: classical CNN vs CNN+VSSM vs hybrid quantum CNN

## Folder layout
```
emotion project/
├── train/                      # PUT YOUR 9 EMOTION FOLDERS HERE (images directly inside each)
├── train_classical_cnn.py      # Model 1: classical 5-block CNN
├── train_quantum_cnn.py        # Model 2/3: CNN + VSSM (+ quantum circuit)
├── requirements.txt
├── model/                      # created automatically (best checkpoints)
└── results/                    # created automatically (history, curves, confusion matrix, report)
```

## Setup (macOS, Python 3.10-3.12)
```bash
cd ~/Desktop/"emotion project"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run the three experiments
```bash
# 1. Classical CNN
python train_classical_cnn.py

# 2. CNN + VSSM baseline: set USE_QUANTUM = False near the top of train_quantum_cnn.py
python train_quantum_cnn.py

# 3. CNN + VSSM + quantum circuit: set USE_QUANTUM = True (default)
python train_quantum_cnn.py
```

## Data split
Total 8,000 images -> 4,000 train / 2,000 validation / 2,000 test (seed 42).
Validation drives early stopping, LR reduction and checkpointing; the test set is evaluated once at the end.

## Outputs
- `model/best_<run>.keras`
- `results/<run>/history.json, curves.png, confusion_matrix.csv, report.txt`
  where `<run>` is `classical_cnn`, `cnn_vssm_baseline` or `cnn_vssm_quantum`.

## Notes
- The quantum layer is an exact state-vector simulation in TensorFlow (8 qubits, 3 variational layers); no quantum hardware or extra libraries are needed.
- The cached dataset needs roughly 1.5 GB of RAM.
