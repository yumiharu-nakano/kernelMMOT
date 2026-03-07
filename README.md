# kernelMMOT

A PyTorch implementation of the deep learning method for multi-marginal optimal transport proposed in the paper:

> **A deep learning approach to multi-marginal optimal transport via Hilbert space embeddings of probability measures**
> Yumiharu Nakano and Takafumi Saito
> arXiv:2507.09206, 2025

## Overview

This code learns two-stage distribution transport

$$\text{start} \sim \mathcal{N}(0, 1) \;\longrightarrow\; \text{middle} \sim \mathcal{N}(3, 1) \;\longrightarrow\; \text{target} \sim \mathcal{N}(10, 1)$$

using two neural networks (`net1`, `net2`).
The marginal constraints are enforced via a penalty based on the **Maximum Mean Discrepancy (MMD)** with a Gaussian kernel, following the Hilbert space embedding framework developed in the related works listed below.

## Requirements

- Python 3.8+
- PyTorch
- NumPy
- scikit-learn

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python mmot_gauss.py
```

Training progress (loss, mean, std of predicted samples) is printed every 100 epochs.
After training, the mean and standard deviation of the predicted samples on the test set are displayed.

## Related works

- **Solving Monge problem by Hilbert space embeddings of probability measures**
  Takafumi Saito and Yumiharu Nakano
  arXiv:2412.03478, 2024

- **A kernel-based method for Schrödinger bridges**
  Yumiharu Nakano
  arXiv:2310.14522, 2023

## Citation

If you use this code in your research, please cite:

```bibtex
@article{nakano2025mmot,
  title   = {A deep learning approach to multi-marginal optimal transport
             via {H}ilbert space embeddings of probability measures},
  author  = {Nakano, Yumiharu and Saito, Takafumi},
  journal = {arXiv preprint arXiv:2507.09206},
  year    = {2025}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
