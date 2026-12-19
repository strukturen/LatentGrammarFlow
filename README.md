# Latent Grammar Flow (LGF)

This repository contains the code for the journal paper 'Neuro-Symbolic ODE Discovery with Latent Grammar Flow' published in Mechanical Systems & Signal Processing by K. Yu, E. Chatzi and G. Kissas, available under [https://doi.org/10.1016/j.ymssp.2026.115370](https://doi.org/10.1016/j.ymssp.2026.115370).

Latent Grammar Flow (LGF) is a methodology for the end-to-end discovery of symbolic ordinary differential equations (ODEs) while inducing certain domain knowledge as prescribed properties. It combines formal grammars with dimensionality reduction and a flow model with guidance to efficiently search high-dimensional combinatorial spaces. Grammars allow us to embed domain knowledge and structure in both the generation of large pretrained libraries as well as the inference process. Thereby, it effectively reduces the exploration space. LGF further employs a discrete flow model with discrete guidance to induce domain knowledge (system order and stability) and guide the discovery process. LGF has been validated on first- and second-order linear and nonlinear ODEs with examples from structural dynamics.

## Folder structure

- LGF: contains the code to train LGF and discover equations with LGF.
- Plots: contains csv-files of the discovered equations by all models and jupyter notebooks to visualize the results

This repository uses [Git LFS](https://git-lfs.com) to store large files (denoising models). Files matching '*/denoising_model.pt' are managed by LFS, as configured in '.gitattributes'.

## Getting started
To test LGF, please install the requirements of the file 'requirements.txt' in the LGF folder. Other packages might be necessary to run the other methods of the benchmarks.

The paper presents three benchmarks: Benchmark 1 on one-dimensional explicit ODEs, Benchmark 2 on linear and nonlinear ODEs and Benchmark 3 on nonlinear ODEs from structural dynamics. 

For each benchmark, a separate model has been trained. Depending on the benchmark, different grammars with different maximum lengths of the rule sequence are used. To for instance test example ID 5 from Benchmark 1 with three runs, run in the command line:
```
python LGF/EquationDiscovery_FSQAE_DG_B1_pred.py 5 3
```
Depending on the example you might need to adapt the corresponding yaml-file and the parameters.

If you want to train a new dataset specified by another grammar, this is the process:
1. Create the grammar as a .grammar file
2. Generate the data based on your (data generation) grammar file (using 'LGF/parser/generate_data.py'), this creates a txt-file which lists all the generated expressions
3. Preprocess the equations via 'LGF/parser/preprocess_save_data_disgrete_guidance_vf.py'. This also samples the distribution of the vector fields, which can take quite some time.
4. Precompute the behavioural distances of the batches offline through 'LGF/parser/get_bahavioural_distance_vf.py'
5. Train the FSQ-AE model with 'LGF/train_fsqae_model_vf.py'
6. Train the static predictors and denoiser with 'LGF/train_fsqae_model_dg.py'
7. Discover the equations with 'LGF/EquationDiscovery_FSQAE_DG_BX_pred.py'

Some adjustments might be necessary due to the hyperparameters in 'LGF/src/model_vae_vf_bX.py'.

### Disclaimer
Some code are directly adapted or modified based on the code from the GODE paper by Yu et al. 2025 titled 'Grammar-based Ordinary Differential Equation Discovery' (Link: https://doi.org/10.1016/j.ymssp.2025.113395) as well as its GitHub repository (https://github.com/ETH-IBK-SMECH/GODE). The most direct adaptations include the files: 'LGF/parser/cfg_parser.py', 'LGF/parser/generate_data.py', 'LGF/loss_function.py', 'LGF/loss_function_fast.py', 'LGF/scipy_solver.py', 'LGF/scipy_solver_fast.py', as well as all grammars, all training datasets and the results of Benchmark 1 and 2.

Some code snippets from the files 'LGF/parser/cfg_parser.py', 'GODE/model/vae.py' are from the SDVAE implementation: https://github.com/Hanjun-Dai/sdvae.

The code of the discrete flow model with discrete (which includes the Python files 'LGF/src/config_handling.py', 'LGF/src/digress_utils.py', 'LGF/src/factory.py', 'LGF/src/fm_utils.py', 'LGF/src/logging.py', 'LGF/src/managers.py', 'LGF/src/model_training.py', 'LGF/src/models.py', 'LGF/src/utils.py') guidance is taken from the paper by Nisonoff et al. 2025 titled 'Unlocking Guidance for Discrete State-Space Diffusion and Flow Models' (Link: https://arxiv.org/abs/2406.01572) with the GitHub repository (https://github.com/hnisonoff/discrete_guidance). Some modifications were made for this code, which are denoted by "Adaptation by Karin Yu".

The code for the finite scalar quantisation ('LGF/src/finitescalarquantizer.py') is based on the paper by Mentzer et al. 2023 titled 'Finite Scalar Quantization: VQ-VAE Made Simple' (Link: https://doi.org/10.48550/arXiv.2309.15505) from the GitHub repository (https://github.com/duchenzhuang/FSQ-pytorch). A minor modification is denoted by "Adaptation by Karin Yu".

## Citing
If you are using the code or find it useful, please consider citing the preprint. The journal paper has been accepted and is currently in-press, once published we will update the citation below.
```
@article{yu_lgf_2027,
title = {Neuro-symbolic ODE discovery with Latent Grammar Flow},
journal = {Mechanical Systems and Signal Processing},
volume = {264},
pages = {115370},
year = {2027},
issn = {0888-3270},
doi = {https://doi.org/10.1016/j.ymssp.2026.115370},
url = {https://www.sciencedirect.com/science/article/pii/S088832702601527X},
author = {Karin Yu and Eleni Chatzi and Georgios Kissas},
keywords = {Deep generative models, Flow, Formal grammars, Dynamical systems, Symbolic regression, Equation discovery},
}
```