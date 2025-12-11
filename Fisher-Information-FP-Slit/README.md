# Fisher-Information-FP-Slit

Minimal Python code accompanying the manuscript:

> *Theoretical Fisher-Information Limits in Resonant Transmission Through a Single Subwavelength Aperture*

This repository provides a compact implementation of:
- A refined Fabry–Perot (FP) model for resonant transmission through a single metallic subwavelength slit.
- Fisher information (FI) calculations for:
  - Slit-width estimation, and
  - External refractive-index estimation.

The code is intentionally minimal and focused on reproducibility of the main trends and figures in the paper.

## Installation

```bash
git clone https://github.com/<your-username>/Fisher-Information-FP-Slit.git
cd Fisher-Information-FP-Slit
pip install -r requirements.txt
```

Replace `<your-username>` with your actual GitHub username.

## Structure

- `src/fp_fisher_model.py` – core FP transmission and FI functions.
- `examples/example_width_FI.py` – computes FI vs slit width.
- `examples/example_index_FI.py` – computes FI vs external refractive index.

## Usage

### 1. Fisher information vs slit width

```bash
python examples/example_width_FI.py
```

This script:
- Computes the normalized FI and Q-factor as a function of slit width,
- Prints basic numerical values to the terminal,
- Optionally shows a plot if `matplotlib` is available.

### 2. Fisher information vs external index

```bash
python examples/example_index_FI.py
```

This script evaluates FI for refractive-index estimation near a nominal external index.

## License

This project is released under the MIT License. See `LICENSE` for details.
