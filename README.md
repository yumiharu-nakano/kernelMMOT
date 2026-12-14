# kernelMMOT

A simplified PyTorch demo of kernel-based multi-marginal optimal transport, based on the method in:

> **A deep learning approach to multi-marginal optimal transport via Hilbert space embeddings of probability measures**
> Yumiharu Nakano and Takafumi Saito
> arXiv:2507.09206, 2025

## Overview

The demo uses three two-dimensional Gaussian marginals with means
`(0, 0)`, `(3, 3)`, and `(10, 10)` and identity covariance. Two neural
networks take the same source sample `x` and predict the middle and final
samples, `y_pred = net1(x)` and `z_pred = net2(x)`.

The loss combines Gaussian-kernel **Maximum Mean Discrepancy (MMD)** penalties
for the two predicted marginals with the adjacent-leg transport cost
`mean((y_pred - x)**2) + mean((z_pred - y_pred)**2)`. The reference samples
are used only in the MMD penalties; no sample pairing is assumed.
The cost is weighted by `REG_WEIGHT` (default `3e-6` for this demo).

This standalone example is not intended to reproduce the paper's figures or
tables. In an earlier version of this demo, the transport term depended only
on reference data and did not contribute gradients to either network.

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
python KernelMMOT_gauss.py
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
