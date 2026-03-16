# Homework 3 – JIT Compilation and Operator Fusion Analysis
COMPSCI 790 – Domain-Specific Programming for AI Applications  
University of Wisconsin–Milwaukee  
Spring 2026  

Author: Aaron Michelson

---

## Overview

This repository contains the code and analysis for **Homework 3**, which explores performance optimization techniques used in modern machine learning frameworks. The assignment focuses on **Just-In-Time (JIT) compilation**, **operator fusion**, and **runtime performance analysis** using JAX and PyTorch.

Two main experiments are implemented:

1. **JAX JIT Deep Dive**
2. **PyTorch `torch.compile` Analysis**

Both notebooks investigate compilation behavior, runtime performance differences between eager execution and compiled execution, and how operator fusion improves GPU efficiency.

---

## Repository Structure

```
hwk3-jit-tracing
│
├── jax_jit_analysis.ipynb
├── torch_compile_analysis.ipynb
├── README.md
└── .gitignore
```

### Files

**jax_jit_analysis.ipynb**  
Explores JAX Just-In-Time compilation and its impact on execution performance.  
The notebook measures:

- eager execution time
- first JIT compilation time
- subsequent JIT execution time
- operator fusion behavior
- GPU kernel profiling

**torch_compile_analysis.ipynb**  
Investigates the behavior of `torch.compile()` in PyTorch.  
The notebook evaluates:

- eager execution vs compiled execution
- first-call compilation overhead
- runtime performance improvements
- graph compilation behavior

**README.md**  
Documentation describing the repository contents and how to run the code.

**.gitignore**  
Prevents unnecessary files (e.g., checkpoints and caches) from being tracked by Git.

---

## Requirements

The notebooks were developed using Python with the following major libraries:

- Python 3.10+
- JAX
- PyTorch
- NumPy
- Matplotlib

Example installation:

```
pip install jax jaxlib torch numpy matplotlib
```

If running on GPU, ensure CUDA is properly installed and compatible with your framework versions.

---

## Running the Notebooks

The notebooks can be run using:

- **Jupyter Notebook**
- **JupyterLab**
- **Google Colab**

Steps:

1. Clone the repository

```
git clone https://github.com/aaronmichelson/hwk3-jit-tracing.git
```

2. Navigate into the directory

```
cd hwk3-jit-tracing
```

3. Launch Jupyter

```
jupyter notebook
```

4. Open and run the notebooks:

- `jax_jit_analysis.ipynb`
- `torch_compile_analysis.ipynb`

Run all cells sequentially to reproduce the results.

---

## Key Concepts Explored

This project investigates several important concepts used in modern ML systems:

- Just-In-Time (JIT) compilation
- Graph tracing
- operator fusion
- GPU kernel launch overhead
- memory traffic reduction
- compilation latency

These techniques are used in frameworks such as **JAX, PyTorch, TensorFlow, and XLA** to significantly improve performance for machine learning workloads.

---

## Course Information

COMPSCI 790  
Domain-Specific Programming for AI Applications  
University of Wisconsin–Milwaukee  
Spring 2026

---

## License

This repository is provided for academic purposes.
