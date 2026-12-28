Constraint-Aware Federated Embodied Intelligent Wireless Network
Chenhao Ye, Jie Zheng, Biqing Cui, Tianmeng Feng, and Jie Ren
IEEE Transactions on Cognitive Communications and Networking, 2026.
https://doi.org/10.1109/TCCN.2026.3766032
Please cite this paper if you use the code.

Environment
Python 3.12.16, PyTorch 2.15.0, Ray RLlib 2.61.0,
Gymnasium 1.2.2, NumPy 2.3.5, Matplotlib 3.11.2.

Training
Run commands from this directory.

LCFE:
python train.py --methods LCFE --out results/lcfe

Baselines:
python train.py --methods LAC --out results/lac
python train.py --methods CIR --out results/cir
python train.py --methods DSO --out results/dso
python train.py --methods OSC --out results/osc
python train.py --methods single_RL --out results/single_rl
python train.py --methods Benchmark --out results/benchmark

All methods:
python train.py --out results/main

Custom seeds:
python train.py --seeds 201 202 203 204 205 206 207 208 209 210 --out results/custom

Figures
python plot_results.py results/main --out results/main/plots

Notes
All experiments average over 10 independent runs (fixed default seeds are provided for reproducibility and can be overridden via CLI). Due to the stochastic nature of RL exploration and fading wireless channels, as well as differences in random seed selection and software/hardware environments, reproduced curves and numerical values may exhibit minor fluctuations within a reasonable range compared to the figures in the paper. All overall convergence trends, constraint-handling behaviors, and relative rankings among methods remain consistent with the paper.
