# CNN vs MLP on CIFAR-10

Final project for the Artificial Neural Networks course (Computer Science).
We compare several CNN topologies and an MLP on CIFAR-10, using PyTorch.

## What it does

- Tests 6 CNN topologies (1 to 3 conv blocks, with and without BatchNorm/Dropout).
- Picks the **winner**: the fastest topology within 1 percentage point of the best accuracy.
- Runs a grid search (optimizer, learning rate, batch size, dropout) on the winner CNN and on the MLP.
- Trains the final models and compares the top-2 CNNs (confusion matrices, per-class accuracy, McNemar test).
- Compares the best CNN with the MLP (accuracy and number of parameters).

## Main results

| Model | Test accuracy | Parameters |
|-------|---------------|------------|
| CNN_5 (winner) | 87.99% | 0.82M |
| CNN_6 (runner-up) | +1.00 p.p. vs CNN_5 | 3.99x CNN_5 |
| MLP | 57.28% | 3.81M |

- The CNN beats the MLP by about 30.7 p.p. with 4.67x fewer parameters.
- CNN_5 vs CNN_6 is statistically significant (McNemar p = 0.0019), but the gain is small for the extra cost.
- The most common errors are dog <-> cat.

## Project structure

```
database/   download_dataset.py (downloads CIFAR-10 here)
src/        config.py, dados.py, modelos.py, treino.py, search.py, analise.py, tabelas.py
output/     models, figures and result tables (generated)
relatorio/  LaTeX report
main.py     entry point
```

All hyperparameters are in `src/config.py`.

## How to run

```bash
pip install torch numpy pandas matplotlib scipy

python database/download_dataset.py     # download CIFAR-10
python main.py                          # search + final training + analysis
```

Run only one step:

```bash
python main.py --etapa busca      # hyperparameter search
python main.py --etapa final      # final training
python main.py --etapa analise    # plots and tables
python main.py --mlp              # retrain only the MLP (more epochs)
```

The search is resumable: finished experiments are saved in a CSV and skipped on the next run.
The code uses the GPU (CUDA or Apple MPS) if available, and falls back to the CPU.

## Setup details

- Split: 45k train / 5k validation / 10k test.
- Augmentation (train only): random flip and random crop.
- Optimizers: AdamW or SGD with momentum; early stopping on validation accuracy.
- Fixed seed (42) for reproducibility.
