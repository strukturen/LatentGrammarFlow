# Equation Discovery with G-FSQ-VAE + Discrete Guidance
# ================================
# Karin Yu, 2025
# Using two types of predictors

__author__ = 'Karin Yu'

import random
import torch
import os
import copy
from pathlib import Path
import matplotlib.pyplot as plt
import sys
import symengine as spe
import sympy
import multiprocessing
import pickle
# specific modules
from parser.cfg_parser import *
from src import logging
from src import model_training
from src import models
from src import config_handling
from src import factory
from src import utils
from src import managers
from src import fm_utils
# B3
from src import model_vae_vf_b3 as model_vae_vf
import time

# modules for equation discovery
from scipy.optimize import minimize
from scipy.stats import norm
import csv
from utils import *
from loss_function_fast import *

# Suppress all warnings
import warnings
warnings.filterwarnings("ignore")

# checks encoder and decoder
random_seed = 0 # old 1230
np.random.seed(random_seed)
torch.manual_seed(random_seed)

# choose problem
if len(sys.argv) > 1:
    num_run = int(sys.argv[1]) # number of runs
    file_name = sys.argv[2]
else:
    num_run = 1
    file_name = 'pendulum'

# Configuration
BATCH = 512
# B3
fsqvae_modelname = 'fsqae_vf_b3_bigru_2h80_c789_rh60_L17_FSQ4L9_B3_W1_ELU_GC0_bs512_ES2000_41k.model'
num_data = '_41k'
grammar_file ='grammar/nlode_b3_gvae.grammar'
MAX_LEN = 65
LATENT = 17
FSQ_LEVELS = 9

yaml_file_name_train = 'training_cfg_b3_3pred.yaml'
yaml_file_name_generate = 'generation_cfg.yaml'
DATA_TYPE = 'data_noisy'  # 'data' or 'data_noisy'

MODE = 'cpu'
Encoder_type = 'conv'
RES_HIDDEN = 60
CONV1 = 7
rnn_type = 'bigru'
decoder_activation = 'ELU'
HIDDEN = 80
num_hidden = 2
BETA = 0.0001
W_scale = 0.01
# FSQ-VAE model data
params = {'hidden': HIDDEN, 'conv1': CONV1, 'conv2': CONV1 + 1, 'conv3': CONV1 + 2, 'rnn': rnn_type,
          'num_hidden': num_hidden, 'encoder_type': Encoder_type, 'decoder_act': decoder_activation, 'mode': MODE,
          'levels': FSQ_LEVELS, 'res_hidden': RES_HIDDEN, 'beta': BETA, 'W_scale': W_scale}

FSQ_scale_factor = int(FSQ_LEVELS / 2)

example_directory = 'examples/'
prediction_type = 3 # 1 = only using optimization objective, 2 = using order + optimization objective, 3 = using order + optimization objective + stability, 4 = optimization objective + stability

# load common arguments
#exec(open('../grammar/data_args_vf.py').read())

# 2. load grammar file
grammar = Grammar(grammar_file)
dimensions = len(grammar.productions)

# 3. create grammar model
grammar_model = model_vae_vf.GrammarModel(grammar, fsqvae_modelname, latent_dim=LATENT, modeltype='FSQVAE',
                                       hypers=params, mode=MODE, max_length=MAX_LEN)
# set to training
grammar_model.vae.encoder.eval()
grammar_model.vae.decoder.eval()

# create configuration file
cfg_train = config_handling.load_cfg_from_yaml_file(yaml_file_name_train)
# Deepcopy the original cfg
original_cfg_train = copy.deepcopy(cfg_train)

# create configuration file
cfg_generate = config_handling.load_cfg_from_yaml_file(yaml_file_name_generate)
# Deepcopy the original cfg
original_cfg_generate = copy.deepcopy(cfg_generate)

cfg_generate.update(cfg_train)

# Define a logger
log_file_path = str(Path(original_cfg_train.outputs_dir, 'log_'+file_name+'_'+str(prediction_type)+'Pred.txt'))
logger = logging.define_logger(log_file_path, file_logging_level='INFO', stream_logging_level='DEBUG')

# Set the logging level of matplotlib to 'info' (to avoid a plethora of irrelevant matplotlib DEBUG logs)
plt.set_loglevel('info')

# assemble denoising model
time_encoder = factory.DummyTimeEncoder()
denoising_model = models.DenoisingModel(original_cfg_train, time_encoder=time_encoder, logger=logger)
#print('Loaded denoising model')

# assemble predictor model
if prediction_type > 1 and cfg_train.order_predictor_model.type == 'categorical':
    order_predictor_model = models.CategoricalPredictorGuideModel(num_categories=3,
                                                                  model_cfg=original_cfg_train.order_predictor_model,
                                                                  general_cfg=original_cfg_train,
                                                                  time_encoder=time_encoder, logger=logger)
if cfg_train.optimizer_predictor_model_TAG.type == 'dynamic_continuous':
    optimizer_predictor_model_TAG = models.OptimizerPredictorGuideModel(output_layer_dim = 1, model_cfg = original_cfg_train.optimizer_predictor_model_TAG,general_cfg = original_cfg_train, time_encoder = time_encoder, logger = logger)
if prediction_type > 2 and cfg_train.stability_predictor_model_TAG.type == 'categorical':
    stability_predictor_model_TAG = models.CategoricalPredictorGuideModel(num_categories=2,model_cfg=original_cfg_train.stability_predictor_model_TAG,general_cfg=original_cfg_train,time_encoder=time_encoder, logger=logger)
#print('Loaded predictor model')
optimizer_handle = getattr(torch.optim, cfg_train.training.optimizer_predictor_model_TAG.optimizer)
optimizer_predictor_optimizer = optimizer_handle(optimizer_predictor_model_TAG.parameters(),lr=cfg_train.training.optimizer_predictor_model_TAG.lr)

if prediction_type == 2:
    predictor_models_dict = {'order_predictor_model': {
        'model': order_predictor_model}, 'optimizer_predictor_model_TAG': {'model': optimizer_predictor_model_TAG, 'optimizer': optimizer_predictor_optimizer}}
elif prediction_type == 1:
    predictor_models_dict = {'optimizer_predictor_model_TAG': {'model': optimizer_predictor_model_TAG, 'optimizer': optimizer_predictor_optimizer}}
elif prediction_type == 3:
    stability_handle = getattr(torch.optim, cfg_train.training.stability_predictor_model_TAG.optimizer)
    stability_predictor_optimizer = stability_handle(stability_predictor_model_TAG.parameters(),
                                                         lr=cfg_train.training.stability_predictor_model_TAG.lr)
    predictor_models_dict = {'order_predictor_model': {
        'model': order_predictor_model}, 'optimizer_predictor_model_TAG': {'model': optimizer_predictor_model_TAG, 'optimizer': optimizer_predictor_optimizer}, 'stability_predictor_model_TAG': {'model': stability_predictor_model_TAG, 'optimizer': stability_predictor_optimizer}}
elif prediction_type == 4:
    stability_handle = getattr(torch.optim, cfg_train.training.stability_predictor_model_TAG.optimizer)
    stability_predictor_optimizer = stability_handle(stability_predictor_model_TAG.parameters(),
                                                     lr=cfg_train.training.stability_predictor_model_TAG.lr)
    predictor_models_dict = {'optimizer_predictor_model_TAG': {'model': optimizer_predictor_model_TAG,
                                                                           'optimizer': optimizer_predictor_optimizer},
        'stability_predictor_model_TAG': {'model': stability_predictor_model_TAG,
                                          'optimizer': stability_predictor_optimizer}}

eval_manager = managers.DFMManager(cfg_generate, denoising_model=denoising_model, predictor_models_dict=predictor_models_dict)
eval_manager.load_all_models()

# Dataset-specific stuff
# 1. Real Life Cases
if DATA_TYPE == 'data':
    noise_sigma = 0
elif DATA_TYPE == 'data_noisy':
    #print('Noisy case')
    noise_sigma = 0.05
NN_LOSS_DEFINED = False
FOURIER = False
LOSS_PRINT_THRESHOLD = 10.
sigma_mse = 1.0
ALPHAIC = 0.1  # usually 0.1
alpha_ic = ALPHAIC
min_alpha, max_alpha = 0.1, 0.9
ode_solve_threshold = 200.  # initial threshold for ODE solving
POPSIZE = 250
MAXITER = 9
POPSIZE_INIT = 250
UNIQ_TOLERANCE = 0.1
TOP_K = int(0.1*POPSIZE)
TOP_K_TOLERANCE = 0.01
#print('Alpha IC:', alpha_ic)

exec(open(example_directory + file_name+".py").read())

# 2. define differential equation and boundary conditions
t = spe.symbols('t')

"""if DATA_TYPE == 'analytical solution':
    n_sample = 50
elif DATA_TYPE == 'data':
    n_sample = 100
elif DATA_TYPE == 'data_noisy':
    n_sample = 200

if not 't_val' in globals():
    t_val = np.linspace(t_low, t_high + 1 / fs, int((t_high - t_low) * fs + 1))

# choose type of data
if DATA_TYPE == 'analytical solution':
    exec(open("../examples/de_base_analytical.py").read())
elif DATA_TYPE == 'data':
    exec(open("../examples/de_base_data.py").read())
elif DATA_TYPE == 'data_noisy':
    exec(open("../examples/de_base_data.py").read())"""

with open(example_directory+'data_'+file_name+'.pkl', 'rb') as f:
    data = pickle.load(f)

if ORDER == 1:
    input_val = np.vstack((t_val.squeeze().numpy(), data[:, 0], data[:, 1], np.zeros_like(data[:, 0]))).T
elif ORDER == 2:
    input_val = np.vstack((t_val.squeeze().numpy(), data[:, 0], data[:, 1], data[:, 2])).T

t_val = t_val.squeeze()

class OptimModel_Dataset(torch.utils.data.Dataset):
    def __init__(self, quantized_data, order_data = None, optim_data = None, stab_data = None):
        if optim_data is not None:
            self.optim_data = torch.tensor(optim_data)
        if stab_data is not None:
            self.stab_data = torch.tensor(stab_data)
        if order_data is not None:
            self.order_data = torch.tensor(order_data)
        self.quantized_latent_data = quantized_data
        if MODE == 'cuda':
            self.quantized_latent_data = self.quantized_latent_data.cuda()
            if hasattr(self, 'optim_data'):
                self.optim_data = self.optim_data.cuda()
            if hasattr(self, 'stab_data'):
                self.stab_data = self.stab_data.cuda()
            if hasattr(self, 'order_data'):
                self.order_data = self.order_data.cuda()

    def __len__(self):
        return self.quantized_latent_data.shape[0]

    def __getitem__(self, idx):
        """
        Args:
            idx (int): The index of the sample to fetch.
        Returns:
            tuple: (data, target) pair for the given index.
        """
        sample_quantized = self.quantized_latent_data[idx]
        sample_dict = {'x': sample_quantized}
        if hasattr(self, 'optim_data'):
            sample_dict['optim'] = self.optim_data[idx]
        if hasattr(self, 'stab_data'):
            sample_dict['stab'] = self.stab_data[idx]
        if hasattr(self, 'order_data'):
            sample_dict['order'] = self.order_data[idx]

        return sample_dict

    def extend(self, quantized_data, order_data = None, optim_data = None, stab_data = None):
        if optim_data is not None:
            self.optim_data = torch.concat((self.optim_data, torch.tensor(optim_data)), dim=0)
        if order_data is not None:
            self.order_data = torch.concat((self.order_data, torch.tensor(order_data)), dim=0)
        self.quantized_latent_data = torch.concat((self.quantized_latent_data, quantized_data), dim=0)
        if stab_data is not None:
            self.stab_data = torch.concat((self.stab_data, torch.tensor(stab_data)), dim = 0)

u_t = spe.symbols('u_t')
du_dt = spe.symbols('du_dt')
d2u_dt2 = spe.symbols('d2u_dt2')
t = spe.symbols('t')
class OptimisationWrapper:
    def __init__(self, skeleton_expr_eq, ORDER, ode_solve_threshold, term_dict):
        self.skeleton_expr = skeleton_expr_eq
        self.order = ORDER
        self.ode_solve_threshold = ode_solve_threshold
        self.elimination_check_tolerance = 50#10.
        self.elimination_tolerance = 1e-2
        self.term_dictionary = term_dict
        self.obj_last_red = 1e5
        self.obj_diff_tolerance = 0.5


    def evaluate_C(self, C):
        obj = find_C_values(C, self.skeleton_expr, self.order, self.ode_solve_threshold)
        if obj >= self.elimination_check_tolerance or abs(obj/self.obj_last_red) > self.obj_diff_tolerance:
            return obj
        else:
            modified = False
            # eliminate terms
            C_torch = torch.from_numpy(C).unsqueeze(0)
            eq = replace_C_with_values(self.skeleton_expr, C_torch)
            eq_parts = eq.split('-')
            # break skeleton expression
            skel_expr_parts = self.skeleton_expr.split('-')
            skel_expr_terms = skel_expr_parts[0].split('+')
            # first check summed terms
            eq_summation_terms = '-'.join(eq_parts[:-1]).split('+')
            eq_eliminate_idx = []
            for j in range(len(eq_summation_terms)):
                if len(eq_summation_terms[j]) == 0:
                    continue
                try:
                    expr_num = convert_to_numerical(eq_summation_terms[j])
                    eq_term = spe.sympify(expr_num)
                    eq_term_func = spe.lambdify((t, u_t, du_dt, d2u_dt2), [eq_term])
                except:
                    continue
                d_val = eq_term_func(input_val)
                err = np.sum(d_val ** 2)
                if err <= self.elimination_tolerance:  # check if term is too small and can be eliminated
                    eq_eliminate_idx.append(j)
                    modified = True
                else:  # check multiplied terms
                    eq_multi_split = split_skeleton_expression(eq_summation_terms[j], '*')
                    # eq_multi_constant = eq_multi_split[0]
                    eq_multi_terms = eq_multi_split[1:]
                    # if only one term then it won't be eliminated as it would've already been eliminated
                    if len(eq_multi_terms) <= 1:
                        continue
                    eq_multi_eliminate_idx = []
                    try:
                        for k in range(len(eq_multi_terms)):
                            key = str(eq_multi_terms[k])
                            if key in self.term_dictionary:
                                err_multi = self.term_dictionary[key]
                            else:
                                expr_num = convert_to_numerical(eq_multi_terms[k])
                                eq_term = spe.sympify(expr_num)
                                eq_term_func_multi = spe.lambdify((t, u_t, du_dt, d2u_dt2), [eq_term])
                                d_multi_val = eq_term_func_multi(input_val)
                                err_multi = np.sum(np.abs(1 - d_multi_val))
                                self.term_dictionary[key] = err_multi
                            if abs(err_multi) <= self.elimination_tolerance:
                                eq_multi_eliminate_idx.append(k)
                                modified = True
                        if len(eq_multi_eliminate_idx) > 0:
                            # eq_summation_terms[j] = eq_multi_constant+'*'+'*'.join([eq_multi_terms[k] for k in range(len(eq_multi_terms)) if k not in eq_multi_eliminate_idx])
                            # eliminate in skeleton expression
                            skel_expr_multi_terms = split_skeleton_expression(skel_expr_terms[j], '*')[1:]
                            skel_expr_terms[j] = 'C*' + '*'.join(
                                [skel_expr_multi_terms[k] for k in range(len(eq_multi_terms)) if
                                 k not in eq_multi_eliminate_idx])
                    except:
                        continue
            self.obj_last_red = obj
            if not modified:  # no terms eliminated
                return obj
            # eliminate terms
            # eliminate it in equation, but currently not needed
            # eq_summation_terms_red = [eq_summation_terms[i] for i in range(len(eq_summation_terms)) if i not in eq_eliminate_idx]
            # eq_reduced = '+'.join(eq_summation_terms_red) + '-' + eq_parts[1]
            # eliminate it in skeleton expression
            skel_expr_terms_red = [skel_expr_terms[i] for i in range(len(skel_expr_terms)) if i not in eq_eliminate_idx]
            self.skeleton_expr = '+'.join(skel_expr_terms_red) + '-' + skel_expr_parts[1]
            new_C = np.array([C[i] for i in range(len(skel_expr_terms)) if i not in eq_eliminate_idx])
            while new_C.shape[0] != self.skeleton_expr.count('C'):
                new_C = np.concatenate((new_C,np.array([1])))
            obj = find_C_values(new_C, self.skeleton_expr, self.order, self.ode_solve_threshold)
            return obj


# functions needed for optimization
def find_C_values(C, skeleton_expr_eq, ORDER, ode_solve_threshold, DE_loss=False):
    C_torch = torch.from_numpy(C).unsqueeze(0)
    eq = replace_C_with_values(skeleton_expr_eq, C_torch)
    if len(eq) == 0:
        return 1e10
    try:
        # get residual loss of differential equation
        loss = get_DE_loss(eq, data, t_val, order=ORDER)
        if DE_loss:
            return loss
        if loss == np.nan or loss == np.inf or loss == -np.inf:
            return 1e10
        # if below a certain threshold, solve ODE
        if loss < ode_solve_threshold:
            more_accurate_loss = solve_smse_DE(eq, data, t_val, order=ORDER, y0=y0) #, norm_expr=norm_eq
            if more_accurate_loss == np.nan or more_accurate_loss == np.inf or more_accurate_loss == -np.inf:
                return 1e10
            return more_accurate_loss
    except:
        return 1e10
    return loss

def optimize_constants(find_C_wrapper, C_INPUT = 10, obj_tol = 25):
    find_C = lambda C: find_C_wrapper.evaluate_C(C)
    # initialise C
    C_initial = np.ones(C_INPUT)
    # initial evaluation
    C_optim = minimize(find_C, C_initial, method = 'Nelder-Mead',options={'fatol': 1e-1, 'maxiter': 50, 'xatol': 5e-1})
    if find_C(C_optim.x) < obj_tol: # complex
        C_optim = minimize(find_C, C_optim.x, method = 'Nelder-Mead', options = {'fatol': 1e-3, 'maxiter': 250, 'xatol': 1e-1}) # 450
    return C_optim.x


# 3. objective function
def obj_func(z_q, grammar_model, skeleton_dict, term_dict, sorted_loss = None, eval = False, criterion = 'AIC'): #eval_manager,
    # 3. Skeleton expression through decoding GVAE
    skeleton_decoded = grammar_model.decode(torch.from_numpy(z_q).float().unsqueeze(0)/ FSQ_scale_factor, loss = False)
    if len(skeleton_decoded[0]) == 0:
        if eval:
            return [1e10, '']
        return 1e10
    # adjusted due to force_term
    if force_term == '0':
        skeleton_expr_eq = replace_eq_with_1(skeleton_decoded[0])
        if skeleton_expr_eq.count('+') < 1:
            skeleton_dict[skeleton_expr_eq] = (1e10, '', 1e3)
            if eval:
                return [1e10, '']
            return 1e10
    else:
        skeleton_expr_eq = skeleton_decoded[0]+'-'+force_term
    if skeleton_expr_eq in skeleton_dict:# and np.random.randn() < 0.1: # 25% chance of recalc.
        mse_loss, eq, complexity = skeleton_dict[skeleton_expr_eq]
        if mse_loss < 1e10:
            loss = alpha_ic * complexity + (1 - alpha_ic) * data.shape[0] / sigma_mse ** 2 * mse_loss
            if eval:
                return [loss, eq]
            return loss
        else:
            if eval:
                return [1e10, '']
            return 1e10
    else:
        # check skeleton expression and order
        if not check_order(str(skeleton_expr_eq), order = ORDER, type = 'symbolic'):
            skeleton_dict[skeleton_expr_eq] = (1e10, '', 1e3)
            if eval:
                return [1e10, '']
            return 1e10
        # 2. find C values
        Num_C = skeleton_expr_eq.count('C')
        C_wrapper = OptimisationWrapper(skeleton_expr_eq, ORDER, ode_solve_threshold, term_dict)
        C_optim = optimize_constants(C_wrapper,Num_C)
        mse_loss = find_C_values(C_optim, C_wrapper.skeleton_expr, ORDER, ode_solve_threshold)
        if mse_loss < 1e10:
            sorted_loss.append(find_C_values(C_optim, C_wrapper.skeleton_expr, ORDER, ode_solve_threshold, DE_loss = True))
        eq = replace_C_with_values(C_wrapper.skeleton_expr, torch.from_numpy(C_optim).unsqueeze(0))
    if mse_loss < 1e10:
        num_eq = convert_to_numerical(eq)
        norm_eq = spe.sympify(num_eq).expand()#normalize_expr()
        sym_norm_eq = convert_to_symbolic(norm_eq, u_t=True)
        norm_eq = sympy.sympify(sym_norm_eq)
        complexity = compute_complexity(norm_eq)
        #AIC criterion = 2*complexity + n/sigma^2 * MSE
        # adapted IC criterion = alpha*complexity + (1-alpha)*n/sigma^2 * MSE
        loss = alpha_ic*complexity + (1-alpha_ic)*data.shape[0]/sigma_mse**2*mse_loss
        skeleton_dict[skeleton_expr_eq] = (mse_loss,eq, complexity)
    else:
        loss = 1e10
        skeleton_dict[skeleton_expr_eq] = (1e10, '', 1e3)
    if loss < 25*LOSS_PRINT_THRESHOLD:
        print('Loss:', loss, eq)
    sys.stdout.flush()
    if eval:
        return [loss, eq]
    return loss

def obj_func_single(z, skeleton_dict, term_dict, sorted_loss):
    return obj_func(z, grammar_model, skeleton_dict, term_dict, sorted_loss, eval=True)

def obj_func_parallel(z_q, skeleton_dict, term_dict, sorted_loss, pool):
    # check lookups before
    tasks, cached_results = [], {}
    for i in range(z_q.shape[0]):
        skeleton = grammar_model.decode(torch.from_numpy(z_q[i,:]).float().unsqueeze(0) / FSQ_scale_factor, loss=False)[0]
        key = skeleton + '-' + force_term if skeleton else None
        if key and key in skeleton_dict:
            mse_loss, eq, complexity = skeleton_dict[key]
            loss = alpha_ic * complexity + (1 - alpha_ic) * data.shape[0] / sigma_mse ** 2 * mse_loss
            cached_results[i] = [loss, eq]
        else: tasks.append(i)
    args = [(z_q[i,:], skeleton_dict, term_dict, sorted_loss) for i in tasks]#range(z_q.shape[0])]#range(z_q.shape[0])]
    results_mp = pool.starmap(obj_func_single, args)#[(z_q[i,:], skeleton_dict, sorted_loss) for i in range(z_q.shape[0])])
    results = []
    j = 0
    for i in range(z_q.shape[0]):
        if i in tasks:
            results.append(results_mp[j])
            j += 1
        else:
            results.append(cached_results[i])
    return results

def main(skeleton_dict, sorted_loss, term_dict, seed = 0):
    global alpha_ic, ode_solve_threshold #complexity_list, mse_list, sorted_loss
    start_time = time.time()
    print('Starting run: 0 s')
    print('Uses TAG:', cfg_generate.sampler.grad_approx)
    sorted_loss[:] = []
    alpha_ic = ALPHAIC
    # new initialization point:
    ode_solve_threshold = 200
    # update output
    sys.stdout.flush()
    with multiprocessing.Pool() as pool:  # created ONCE here
        # 1. Initialize population by guiding with only static predictor
        if prediction_type in (2,3):
            z_q_logits = eval_manager.generate(POPSIZE_INIT, stochasticity=cfg_generate.sampler.noise,
                                               predictor_y_dict={'order_predictor_model': ORDER}, dt=cfg_generate.sampler.dt,
                                               guide_temp=cfg_generate.sampler.guide_temp,
                                               grad_approx=cfg_generate.sampler.grad_approx,
                                               batch_size=cfg_generate.sampler.batch_size,
                                               seed=cfg_generate.sampler.seed + seed)
        else:
            z_q_logits = eval_manager.generate(POPSIZE_INIT, stochasticity=cfg_generate.sampler.noise,
                                               predictor_y_dict={}, dt=cfg_generate.sampler.dt,
                                               guide_temp=cfg_generate.sampler.guide_temp,
                                               grad_approx=cfg_generate.sampler.grad_approx,
                                               batch_size=cfg_generate.sampler.batch_size, seed = cfg_generate.sampler.seed + seed)
        print('Iteration: 0')
        print('Finished sampling at ', time.time() - start_time, 's')
        z_q = np.argmax(z_q_logits, axis=2)
        solutions = obj_func_parallel(z_q,skeleton_dict, term_dict, sorted_loss, pool)
        print('Finished evaluating initial population', time.time() - start_time, 's')
        # no multiprocessing
        #solutions = [obj_func_single(z_q[i,:],skeleton_dict, sorted_loss) for i in range(z_q.shape[0])]
        # create initial dataset to train optimizer predictor, condition on order
        indices = [i for i in range(len(solutions)) if len(solutions[i][1]) > 1 + len(force_term) and not 'diff(diff(diff(u,t),t),t)' in solutions[i][1]]
        obj_values = [np.log(solutions[i][0]) for i in indices]
        obj_values_all = obj_values.copy()
        order_ls = [get_order(solutions[i][1], type='symbolic') for i in indices]
        validation_split = 0.1
        # check stability
        stab_bools = []
        for i in indices:
            try:
                stab_bools.append(int(check_stability(solutions[i][1][:-1 * int(1 + len(force_term))], order=ORDER, t1=t_val[-1])))
            except:
                stab_bools.append(0)
        print('Stability assessment:', sum(stab_bools))
        if prediction_type >= 3:
            pred_dataset = OptimModel_Dataset(torch.from_numpy(z_q[indices,:]), order_data = order_ls, optim_data=obj_values,
                                          stab_data=stab_bools)
        elif prediction_type == 2:
            pred_dataset = OptimModel_Dataset(torch.from_numpy(z_q[indices, :]), order_data=order_ls, optim_data=obj_values)
        elif prediction_type == 1:
            pred_dataset = OptimModel_Dataset(torch.from_numpy(z_q[indices, :]), optim_data=obj_values)
        print('Number of correct order solutions:', sum([1 for i in range(len(order_ls)) if order_ls[i] == ORDER]))
        print('Number of new solutions with loss < 1e4:', len([sol for sol in solutions if sol[0] < 1e4]))
        top_k_obj_mean_old = np.mean(sorted(obj_values)[:TOP_K])
        print('Top K loss mean: {:.3f}'.format(top_k_obj_mean_old))
        num_uniq_all_old = len(list(set([solutions[i][1] for i in range(len(solutions)) if
                                                                 len(solutions[i][1]) > 1 + len(force_term) and not 'diff(diff(diff(u,t),t),t)' in solutions[i][1]])))
        print('Number of unique solutions:', num_uniq_all_old)
        print('Total number of unique solutions:', num_uniq_all_old)
        print('Starting active learning')
        # 2. run iterations
        for it in range(MAXITER):
            print('Iteration: ', it+1, 'at ', time.time() - start_time, 's')
            # create new datasets and train optimizer predictor model
            dataset_size = len(pred_dataset)
            train_size = int((1 - validation_split) * dataset_size)
            valid_size = int(dataset_size - train_size)
            pred_train_dataset, pred_val_dataset = torch.utils.data.random_split(pred_dataset, [train_size, valid_size])
            pred_train_loader = torch.utils.data.DataLoader(pred_train_dataset, batch_size=BATCH, shuffle=True)
            pred_valid_loader = torch.utils.data.DataLoader(pred_val_dataset, batch_size=BATCH, shuffle=True)
            # train optimization objective predictor
            if prediction_type == 1:
                model_training.train_model(eval_manager, pred_train_loader, which_model='optimizer_predictor_model_TAG',
                                           num_epochs=cfg_train.training['optimizer_predictor_model_TAG'].num_epochs,
                                           validation_dataloader=pred_valid_loader, random_seed=cfg_train.training['optimizer_predictor_model_TAG'].seed+seed,
                                           logger=logger)
            # train optimization objective predictor
            if prediction_type >= 2:
                model_training.train_model(eval_manager, pred_train_loader, which_model='optimizer_predictor_model_TAG',
                                           num_epochs=cfg_train.training['optimizer_predictor_model_TAG'].num_epochs,
                                           validation_dataloader=pred_valid_loader, random_seed=cfg_train.training['optimizer_predictor_model_TAG'].seed + seed,
                                           logger=logger)
            #eval_manager.save_model('optimizer_predictor_model_TAG', overwrite=True)#, model_save_name_addon = '_'+file_name+'')
            if prediction_type >= 3:
                # train stability model
                model_training.train_model(eval_manager, pred_train_loader, which_model='stability_predictor_model_TAG',
                                       num_epochs=cfg_train.training['stability_predictor_model_TAG'].num_epochs,
                                       validation_dataloader=pred_valid_loader, random_seed=cfg_train.training['stability_predictor_model_TAG'].seed+seed,
                                       logger=logger)
                #eval_manager.save_model('stability_predictor_model_TAG', overwrite=True)  # , model_save_name_addon = '_'+file_name+''
            print('# finished training optimizer predictor model at ', time.time() - start_time, 's')
            sys.stdout.flush()
            if prediction_type == 2:
                z_q_logits = eval_manager.generate(POPSIZE, stochasticity=cfg_generate.sampler.noise,
                                                   predictor_y_dict={'order_predictor_model': ORDER,
                                                                     'optimizer_predictor_model_TAG': -1.0}, dt=cfg_generate.sampler.dt,
                                                                       guide_temp=cfg_generate.sampler.guide_temp,
                                                                       grad_approx=cfg_generate.sampler.grad_approx,
                                                                       batch_size=cfg_generate.sampler.batch_size, seed = cfg_generate.sampler.seed + seed + it)
            elif prediction_type == 1:
                z_q_logits = eval_manager.generate(POPSIZE, stochasticity=cfg_generate.sampler.noise,
                                                   predictor_y_dict={'optimizer_predictor_model_TAG': -1.0}, dt=cfg_generate.sampler.dt,
                                                   guide_temp=cfg_generate.sampler.guide_temp,
                                                   grad_approx=cfg_generate.sampler.grad_approx,
                                                   batch_size=cfg_generate.sampler.batch_size, seed = cfg_generate.sampler.seed + seed + it)
            elif prediction_type == 3:
                z_q_logits = eval_manager.generate(POPSIZE, stochasticity=cfg_generate.sampler.noise,
                                                   predictor_y_dict={'order_predictor_model': ORDER,
                                                                     'optimizer_predictor_model_TAG': -1.0,
                                                                     'stability_predictor_model_TAG': 1}, dt=cfg_generate.sampler.dt,
                                                                       guide_temp=cfg_generate.sampler.guide_temp,
                                                                       grad_approx=cfg_generate.sampler.grad_approx,
                                                                       batch_size=cfg_generate.sampler.batch_size, seed = cfg_generate.sampler.seed + seed + it, weights = {'order_predictor_model': 0.25, 'optimizer_predictor_model_TAG': 0.5,'stability_predictor_model_TAG': 0.25})
            elif prediction_type == 4:
                z_q_logits = eval_manager.generate(POPSIZE, stochasticity=cfg_generate.sampler.noise,
                                                   predictor_y_dict={'optimizer_predictor_model_TAG': -1.0,
                                                                     'stability_predictor_model_TAG': 1},
                                                   dt=cfg_generate.sampler.dt,
                                                   guide_temp=cfg_generate.sampler.guide_temp,
                                                   grad_approx=cfg_generate.sampler.grad_approx,
                                                   batch_size=cfg_generate.sampler.batch_size,
                                                   seed=cfg_generate.sampler.seed + seed + it, weights = {'optimizer_predictor_model_TAG': 1,'stability_predictor_model_TAG': 1})
            z_q = np.argmax(z_q_logits, axis=2)
            print('# finished generating samples at ', time.time() - start_time, 's')
            sys.stdout.flush()
            new_solutions = obj_func_parallel(z_q, skeleton_dict,term_dict, sorted_loss, pool)
            # no multiprocessing
            #new_solutions = [obj_func_single(z_q[i, :], skeleton_dict, sorted_loss) for i in range(z_q.shape[0])]
            print('# finished evaluating samples at ', time.time() - start_time, 's')
            # add new population to existing dataset
            solutions.extend(new_solutions)
            indices = [i for i in range(len(new_solutions)) if
                       len(new_solutions[i][1]) > 1 + len(force_term) and not 'diff(diff(diff(u,t),t),t)' in new_solutions[i][1]]
            obj_values = [np.log(new_solutions[i][0]) for i in indices]
            obj_values_all = list(set(obj_values_all)) + obj_values
            print('Number of correct order solutions:', sum([1 for i in range(len(order_ls)) if order_ls[i] == ORDER]))
            print('Number of new solutions with loss < 1e4:', len([sol for sol in new_solutions if sol[0] < 1e4]))
            num_uniq_curr =  len(list(set([new_solutions[i][1] for i in range(len(new_solutions)) if
                       len(new_solutions[i][1]) > 1 + len(force_term) and not 'diff(diff(diff(u,t),t),t)' in new_solutions[i][1]])))
            print('Number of unique solutions:', num_uniq_curr)
            top_k_obj_mean = np.mean(sorted(obj_values_all)[:TOP_K])
            print('Top K loss mean: {:.3f}'.format(top_k_obj_mean))
            order_ls = [get_order(new_solutions[i][1], type='symbolic') for i in indices]
            # Check stability
            stab_bools = []
            for i in indices:
                stab_bools.append(
                    int(check_stability(new_solutions[i][1][:-1 * int(1 + len(force_term))], order=ORDER,
                                        t1=t_val[-1])))
            print('Stability assessment:', sum(stab_bools))
            if prediction_type >= 3:
                pred_dataset.extend(torch.from_numpy(z_q[indices, :]), order_data = order_ls,  optim_data=obj_values, stab_data = stab_bools)
            elif prediction_type == 2:
                pred_dataset.extend(torch.from_numpy(z_q[indices, :]), order_data=order_ls, optim_data=obj_values)
            elif prediction_type == 1:
                pred_dataset.extend(torch.from_numpy(z_q[indices, :]),optim_data=obj_values)
            num_uniq_all = len(list(set([solutions[i][1] for i in range(len(solutions)) if
                                             len(solutions[i][1]) > 1 + len(force_term) and not 'diff(diff(diff(u,t),t),t)' in solutions[i][1]])))
            print('Total number of unique solutions:', num_uniq_all)
            #if num_uniq_all <= (1+UNIQ_TOLERANCE)*num_uniq_all_old and top_k_obj_mean >= (1-TOP_K_TOLERANCE)*top_k_obj_mean_old:
            if (num_uniq_all-num_uniq_all_old) <= UNIQ_TOLERANCE * POPSIZE and top_k_obj_mean >= (1 - TOP_K_TOLERANCE) * top_k_obj_mean_old:
                print('Only few additional solutions found')
                break
            num_uniq_all_old = num_uniq_all
            top_k_obj_mean_old = top_k_obj_mean
            sys.stdout.flush()

    print('Finished evaluating at ', time.time() - start_time, 's')
    sorted_indices = [i[0] for i in sorted(enumerate(solutions), key=lambda x: x[1])]
    sys.stdout.flush()
    sorted_sol = [solutions[i][1] for i in sorted_indices]
    sorted_ic_values = [solutions[i][0] for i in sorted_indices]
    loss, decoded_sol = sorted_ic_values[0], sorted_sol[0]
    print('Predicted loss: ', loss, ' ', decoded_sol)

    print('Solution:', decoded_sol)
    decoded_changed = decoded_sol.replace('Derivative', 'diff')
    decoded_eq = 1e10
    try:
        mse_loss = solve_smse_DE(decoded_changed, data, t_val, order=ORDER, y0=y0)
        print('Equations - Prediction loss: {:.3f}'.format(mse_loss))
        sym_norm_eq = convert_to_symbolic(decoded_changed, u_t=True)
        norm_eq = sympy.sympify(sym_norm_eq)
        complexity = compute_complexity(norm_eq)
        decoded_eq = alpha_ic * complexity + (1 - alpha_ic) * data.shape[0] / sigma_mse ** 2 * mse_loss
        print('Criterion: {:.3f} with complexity {:.1f}'.format(decoded_eq, complexity))
    except:
        pass

    print('True equation:', true_eq)
    true_loss = solve_smse_DE(true_eq, data, t_val, order=ORDER, y0=y0)
    print('Equation - True loss: {:.3f}'.format(true_loss))
    return decoded_sol, decoded_eq


if __name__ == '__main__':
    print(file_name)
    print('Iterations per round: ', MAXITER)
    print('Number of production rules: ', grammar_model._grammar.dim)
    print('Maximum rule length: ', MAX_LEN)
    print('FSQ VAE Model file:', fsqvae_modelname)
    print('FSQ scale factor:', FSQ_scale_factor)
    manager = multiprocessing.Manager()
    skeleton_dict = manager.dict()  # shared dictionary for skeletons, MSE_loss, optimised equation and complexity
    term_dict = manager.dict() # shared dictionary for evaluated product terms
    sorted_loss = manager.list()  # shared list for sorted losses
    # no multiprocessing
    # skeleton_dict, sorted_loss = dict(), list()
    save_name = (cfg_train.outputs_dir+'/Output_B3_vf_'+file_name+'_'+str(prediction_type)+'Pred_TAG_'+str(POPSIZE_INIT)+'+'+str(MAXITER)+'iter'+str(POPSIZE)+'.csv')
    print(save_name)
    print('True equation: ', true_eq)
    true_loss = solve_smse_DE(true_eq, data, t_val, order=ORDER, y0=y0)
    print('Equation - True loss: {:.3f}'.format(true_loss))

    if save_name in os.listdir():
        with open(save_name, mode='r') as csvfile:
            csv_read = csv.reader(csvfile)
            i = 0
            for _ in csv_read:
                i += 1
        with open(save_name, mode='a', newline='') as csvfile:
            csvwriter = csv.writer(csvfile)
            while i <= num_run:
                print('### Run: ', i)
                pred_sol, pred_eq = main(skeleton_dict, sorted_loss, term_dict, seed = i+2)
                csvwriter.writerow([i, pred_sol, pred_eq])
                i += 1
    else:
        # Save results in a CSV file
        with open(save_name, 'w', newline='') as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(['Run', 'Predicted solution', 'Loss equation'])
            for i in range(1, num_run + 1):
                print('### Run: ', i)
                pred_sol, pred_eq = main(skeleton_dict, sorted_loss, term_dict, seed = i+2)
                csvwriter.writerow([i, pred_sol, pred_eq])