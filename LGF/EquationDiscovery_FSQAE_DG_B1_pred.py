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
from src import model_vae_vf_b1 as model_vae_vf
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
random_seed = 0
np.random.seed(random_seed)
torch.manual_seed(random_seed)

# choose problem
if len(sys.argv) > 1:
    case = str(sys.argv[1]) # defined in command line (e.g. python3 SolutionSolver.py 3) for case = '3'
    print('Case ', case)
    num_run = int(sys.argv[2]) # number of runs
else:
    case = '2' # self defined
    num_run = 1

# Configuration
BATCH = 512
fsqae_modelname = 'fsqae_vf_b1_bigru_2h80_c789_rh60_L17_FSQ4L9_B3_W1_ELU_GC0_bs512_ES2000_11k.model'
num_data = '_11k'
grammar_file = 'grammar/nlode_b1.grammar'
yaml_file_name_train = 'training_cfg_b1.yaml'
yaml_file_name_generate = 'generation_cfg.yaml'
DATA_TYPE = 'data_noisy'  # 'data' or 'data_noisy'

LATENT = 17
MODE = 'cpu'
Encoder_type = 'conv'
RES_HIDDEN = 60
CONV1 = 7
FSQ_LEVELS = 9
rnn_type = 'bigru'
decoder_activation = 'ELU'
HIDDEN = 80
num_hidden = 2
BETA = 0.0001
W_scale = 0.01
MAX_LEN = 40
# FSQ-VAE model data
params = {'hidden': HIDDEN, 'conv1': CONV1, 'conv2': CONV1 + 1, 'conv3': CONV1 + 2, 'rnn': rnn_type,
          'num_hidden': num_hidden, 'encoder_type': Encoder_type, 'decoder_act': decoder_activation, 'mode': MODE,
          'levels': FSQ_LEVELS, 'res_hidden': RES_HIDDEN, 'beta': BETA, 'W_scale': W_scale}

FSQ_scale_factor = int(FSQ_LEVELS / 2)

example_directory = 'examples/'
filename = 'odeformer_add' # 'odeformer' or 'odeformer_add'

# 2. load grammar file
grammar = Grammar(grammar_file)
dimensions = len(grammar.productions)

# 3. create grammar model
grammar_model = model_vae_vf.GrammarModel(grammar, fsqae_modelname, latent_dim=LATENT, modeltype='FSQVAE',
                                       hypers=params, mode=MODE, max_length=MAX_LEN)
grammar_model._grammar.add_disallowed(dict())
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
log_file_path = str(Path(original_cfg_train.outputs_dir, 'log_'+filename+str(case)+'.txt'))
logger = logging.define_logger(log_file_path, file_logging_level='INFO', stream_logging_level='DEBUG')

# Set the logging level of matplotlib to 'info' (to avoid a plethora of irrelevant matplotlib DEBUG logs)
plt.set_loglevel('info')

# assemble denoising model
time_encoder = factory.DummyTimeEncoder()
denoising_model = models.DenoisingModel(original_cfg_train, time_encoder=time_encoder, logger=logger)
#print('Loaded denoising model')

# assemble predictor model
if cfg_train.optimizer_predictor_model_TAG.type == 'dynamic_continuous':
    optimizer_predictor_model_TAG = models.OptimizerPredictorGuideModel(output_layer_dim = 1, model_cfg = original_cfg_train.optimizer_predictor_model_TAG,general_cfg = original_cfg_train, time_encoder = time_encoder, logger = logger)

optimizer_handle = getattr(torch.optim, cfg_train.training.optimizer_predictor_model_TAG.optimizer)
optimizer_predictor_optimizer = optimizer_handle(optimizer_predictor_model_TAG.parameters(), lr=cfg_train.training.optimizer_predictor_model_TAG.lr)
predictor_models_dict = {'optimizer_predictor_model_TAG': {'model': optimizer_predictor_model_TAG, 'optimizer': optimizer_predictor_optimizer}}

eval_manager = managers.DFMManager(cfg_generate, denoising_model=denoising_model,
                                   predictor_models_dict=predictor_models_dict)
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
LOSS_PRINT_THRESHOLD = 2.
sigma_mse = 1.0
ALPHAIC = 0.1  # usually 0.1
alpha_ic = ALPHAIC
min_alpha, max_alpha = 0.1, 0.9
POPSIZE = 100
MAXITER = 9
POPSIZE_INIT = 100
UNIQ_TOLERANCE = 0.1
TOP_K = int(0.1*POPSIZE)
TOP_K_TOLERANCE = 0.01
#print('Alpha IC:', alpha_ic)

exec(open(example_directory+filename+case+".py").read())
exec(open(example_directory+"odeformer_basic.py").read())

# 2. define differential equation and boundary conditions
t = spe.symbols('t')

# if DATA_TYPE == 'analytical solution':
#     exec(open(example_directory+"de_base_analytical.py").read())
# elif DATA_TYPE == 'data':
#     exec(open(example_directory+"de_base_data.py").read())
# elif DATA_TYPE == 'data_noisy':
#     exec(open(example_directory+"de_base_data.py").read())
#
# data = torch.concat((u_t_NN, du_dt_NN), dim=1).detach().numpy()

with open(example_directory+'data_'+filename+case+'.pkl', 'rb') as f:
    data = pickle.load(f)

input_val = np.vstack((t_val.squeeze().numpy(), data[:, 0], data[:, 1], np.zeros_like(data[:, 0]))).T

class OptimModel_Dataset(torch.utils.data.Dataset):
    def __init__(self, quantized_data, optim_data = None):
        if optim_data is not None:
            self.optim_data = torch.tensor(optim_data)
        self.quantized_latent_data = quantized_data
        if MODE == 'cuda':
            self.quantized_latent_data = self.quantized_latent_data.cuda()
            if hasattr(self, 'optim_data'):
                self.optim_data = self.optim_data.cuda()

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

        return sample_dict

    def extend(self, quantized_data, optim_data = None):
        if optim_data is not None:
            self.optim_data = torch.concat((self.optim_data, torch.tensor(optim_data)), dim=0)
        self.quantized_latent_data = torch.concat((self.quantized_latent_data, quantized_data), dim=0)

u_t = spe.symbols('u_t')
du_dt = spe.symbols('du_dt')
d2u_dt2 = spe.symbols('d2u_dt2')
t = spe.symbols('t')

class OptimisationWrapper:
    def __init__(self, skeleton_expr_eq, ORDER, term_dict = dict()):
        self.skeleton_expr = skeleton_expr_eq
        self.order = ORDER
        self.elimination_check_tolerance = 10#10.
        self.elimination_tolerance = 1e-2
        self.term_dictionary = term_dict
        self.obj_last_red = 1e5
        self.obj_diff_tolerance = 0.5


    def evaluate_C(self, C):
        obj = find_C_values(C, self.skeleton_expr, self.order)
        if obj >= self.elimination_check_tolerance or abs(obj/self.obj_last_red) > self.obj_diff_tolerance:
            return obj
        else:
            modified = False
            # eliminate terms
            C_torch = torch.from_numpy(C).unsqueeze(0)
            eq = replace_C_with_values(self.skeleton_expr, C_torch)
            eq_summation_terms = split_skeleton_expression(eq, '+')
            # break skeleton expression
            skel_expr_terms = split_skeleton_expression(self.skeleton_expr, '+')
            if len(skel_expr_terms) <= 1:
                return obj
            # first check summed terms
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
                # else:  # check multiplied terms
                #     eq_multi_split = split_skeleton_expression(eq_summation_terms[j], '*')
                #     # eq_multi_constant = eq_multi_split[0]
                #     eq_multi_terms = eq_multi_split[1:]
                #     # if only one term then it won't be eliminated as it would've already been eliminated
                #     if len(eq_multi_terms) <= 1:
                #         continue
                #     eq_multi_eliminate_idx = []
                #     try:
                #         for k in range(len(eq_multi_terms)):
                #             key = str(eq_multi_terms[k])
                #             if key in self.term_dictionary:
                #                 err_multi = self.term_dictionary[key]
                #             else:
                #                 expr_num = convert_to_numerical(eq_multi_terms[k])
                #                 eq_term = spe.sympify(expr_num)
                #                 eq_term_func_multi = spe.lambdify((t, u_t, du_dt, d2u_dt2), [eq_term])
                #                 d_multi_val = eq_term_func_multi(input_val)
                #                 err_multi = np.sum(np.abs(1 - d_multi_val))
                #                 self.term_dictionary[key] = err_multi
                #             if abs(err_multi) <= self.elimination_tolerance:
                #                 eq_multi_eliminate_idx.append(k)
                #                 modified = True
                #         if len(eq_multi_eliminate_idx) > 0:
                #             # eq_summation_terms[j] = eq_multi_constant+'*'+'*'.join([eq_multi_terms[k] for k in range(len(eq_multi_terms)) if k not in eq_multi_eliminate_idx])
                #             # eliminate in skeleton expression
                #             skel_expr_multi_terms = split_skeleton_expression(skel_expr_terms[j], '*')[1:]
                #             skel_expr_terms[j] = 'C*' + '*'.join(
                #                 [skel_expr_multi_terms[k] for k in range(len(eq_multi_terms)) if
                #                  k not in eq_multi_eliminate_idx])
                #     except:
                #         continue
            self.obj_last_red = obj
            if not modified:  # no terms eliminated
                return obj
            # eliminate it in skeleton expression
            skel_expr_terms_red = [skel_expr_terms[i] for i in range(len(skel_expr_terms)) if i not in eq_eliminate_idx]
            self.skeleton_expr = '+'.join(skel_expr_terms_red)
            new_C = np.array([C[i] for i in range(len(skel_expr_terms)) if i not in eq_eliminate_idx])
            #print('Skeleton: ', self.skeleton_expr)
            while new_C.shape[0] != self.skeleton_expr.count('C'):
                new_C = np.concatenate((new_C,np.array([1])))
            obj = find_C_values(new_C, self.skeleton_expr, self.order)
            return obj


# functions needed for optimization
def find_C_values(C, skeleton_expr_eq, ORDER):
    C_torch = torch.from_numpy(C).unsqueeze(0)
    eq = replace_C_with_values('-diff(u,t)+'+skeleton_expr_eq, C_torch)
    if len(eq) == 0:
        return 1e10
    try:
        # get residual loss of differential equation
        loss = get_DE_loss(eq, data, t_val, order=ORDER)
        if loss == np.nan or loss == np.inf or loss == -np.inf:
            return 1e10
    except:
        return 1e10
    return loss

def optimize_constants(find_C_wrapper, C_INPUT = 10, obj_tol = 25): #skeleton_expr_eq, ORDER
    find_C = lambda C: find_C_wrapper.evaluate_C(C)
    #find_C = lambda C: find_C_values(C, skeleton_expr_eq, ORDER)
    # C_initial = np.random.uniform(-10, 10, size=(C_INPUT))
    C_initial = np.ones(C_INPUT)
    # initial evaluation
    C_optim = minimize(find_C, C_initial, method='Nelder-Mead', options={'fatol': 1e-1, 'maxiter': 50, 'xatol': 5e-1})
    if find_C(C_optim.x) < obj_tol:  # complex
        C_optim = minimize(find_C, C_optim.x, method='Nelder-Mead',
                           options={'fatol': 1e-3, 'maxiter': 150, 'xatol': 1e-1})  # 450
    return C_optim.x

#@with_timeout(2) # throw exception after 1 second
def obj_func(z, grammar_model, skeleton_dict, eval = False):
    if len(z.shape) == 1:
        z = torch.from_numpy(z).float().unsqueeze(0)
    else:
        z = torch.from_numpy(z).float()
    decoded = grammar_model.decode(z, with_attr = True, loss = False)
    if len(decoded[0]) == 0:
        if eval:
            return [1e10, '']
        return 1e10
    if decoded[0] in skeleton_dict:# and np.random.randn() < 0.1: # 25% chance of recalc.
        mse_loss, eq, complexity = skeleton_dict[decoded[0]]
    else:
        #C_optim = optimize_constants(decoded[0], ORDER)
        C_wrapper = OptimisationWrapper(decoded[0], ORDER)
        num_C = C_wrapper.skeleton_expr.count('C')
        C_optim = optimize_constants(C_wrapper, num_C)
        mse_loss = find_C_values(C_optim, decoded[0], ORDER)
        eq = replace_C_with_values('-diff(u,t)+'+decoded[0], torch.from_numpy(C_optim).unsqueeze(0))
    if mse_loss >= 9e9:
        if eval:
            return [mse_loss, eq]
        return mse_loss
    norm_eq = sympy.sympify(eq)
    complexity = compute_complexity(norm_eq)
    loss = alpha_ic*complexity + (1-alpha_ic)*data.shape[0]/sigma_mse**2*mse_loss
    skeleton_dict[decoded[0]] = (mse_loss, eq, complexity)
    if loss < LOSS_PRINT_THRESHOLD:
        print('Loss:', loss, eq)
    if eval:
        return [loss, eq]
    return loss

def obj_func_single(z, skeleton_dict):
    return obj_func(z, grammar_model, skeleton_dict, eval=True)

def obj_func_parallel(z_q, skeleton_dict, pool):
    # check lookups before
    tasks, cached_results = [], {}
    for i in range(z_q.shape[0]):
        skeleton = grammar_model.decode(torch.from_numpy(z_q[i,:]).float().unsqueeze(0) / FSQ_scale_factor, loss=False)[0]
        key = skeleton# + '-' + force_term if skeleton else None
        if key and key in skeleton_dict:
            mse_loss, eq, complexity = skeleton_dict[key]
            loss = alpha_ic * complexity + (1 - alpha_ic) * data.shape[0] / sigma_mse ** 2 * mse_loss
            cached_results[i] = [loss, eq]
        else: tasks.append(i)
    args = [(z_q[i,:], skeleton_dict) for i in tasks]
    results_mp = pool.starmap(obj_func_single, args)
    results = []
    j = 0
    for i in range(z_q.shape[0]):
        if i in tasks:
            results.append(results_mp[j])
            j += 1
        else:
            results.append(cached_results[i])
    return results

def main(skeleton_dict,  seed = 0):
    global alpha_ic
    start_time = time.time()
    print('Starting run: 0 s')
    print('Uses TAG:', cfg_generate.sampler.grad_approx)
    alpha_ic = ALPHAIC
    # update output
    sys.stdout.flush()
    with multiprocessing.Pool() as pool:  # created ONCE here
        # 1. Initialize population by guiding with only static predictor
        z_q_logits = eval_manager.generate(POPSIZE_INIT, stochasticity=cfg_generate.sampler.noise,
                                           predictor_y_dict={}, dt=cfg_generate.sampler.dt,
                                           guide_temp=cfg_generate.sampler.guide_temp,
                                           grad_approx=cfg_generate.sampler.grad_approx,
                                           batch_size=cfg_generate.sampler.batch_size, seed = cfg_generate.sampler.seed + seed)
        print('Finished sampling at ', time.time() - start_time, 's')
        z_q = np.argmax(z_q_logits, axis=2)
        solutions = obj_func_parallel(z_q,skeleton_dict, pool)
        print('Finished evaluating initial population', time.time() - start_time, 's')
        # create initial dataset to train optimizer predictor, condition on order
        indices = list(range(len(solutions)))
        obj_values = [np.log(solutions[i][0]) for i in indices]
        obj_values_all = obj_values.copy()
        pred_dataset = OptimModel_Dataset(torch.from_numpy(z_q[indices,:]), optim_data=obj_values)
        validation_split = 0.1
        print('Number of new solutions with loss < 1e4:', len([sol for sol in solutions if sol[0] < 1e4]))
        top_k_obj_mean_old = np.mean(sorted(obj_values)[:TOP_K])
        print('Top K loss mean: {:.3f}'.format(top_k_obj_mean_old))
        num_uniq_all_old = len(list(set([solutions[i][1] for i in range(len(solutions))])))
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
            model_training.train_model(eval_manager, pred_train_loader, which_model='optimizer_predictor_model_TAG',
                                       num_epochs=cfg_train.training['optimizer_predictor_model_TAG'].num_epochs,
                                       validation_dataloader=pred_valid_loader, random_seed=cfg_train.training['optimizer_predictor_model_TAG'].seed+seed,
                                       logger=logger)
            #eval_manager.save_model('optimizer_predictor_model_TAG', overwrite=True)#, model_save_name_addon = '_'+file_name+'')
            print('# finished training optimizer predictor model at ', time.time() - start_time, 's')
            z_q_logits = eval_manager.generate(POPSIZE, stochasticity=cfg_generate.sampler.noise,
                                                   predictor_y_dict={'optimizer_predictor_model_TAG': -1.0}, dt=cfg_generate.sampler.dt,
                                                   guide_temp=cfg_generate.sampler.guide_temp,
                                                   grad_approx=cfg_generate.sampler.grad_approx,
                                                   batch_size=cfg_generate.sampler.batch_size, seed = cfg_generate.sampler.seed + seed + it) # 09.08.2025: +it
            z_q = np.argmax(z_q_logits, axis=2)
            print('# finished generating samples at ', time.time() - start_time, 's')
            sys.stdout.flush()
            new_solutions = obj_func_parallel(z_q, skeleton_dict, pool)
            print('# finished evaluating samples at ', time.time() - start_time, 's')
            # add new population to existing dataset
            solutions.extend(new_solutions)
            indices = list(range(len(new_solutions)))
            obj_values = [np.log(new_solutions[i][0]) for i in indices]
            obj_values_all = list(set(obj_values_all)) + obj_values
            print('Number of new solutions with loss < 1e4:', len([sol for sol in new_solutions if sol[0] < 1e4]))
            num_uniq_curr =  len(list(set([new_solutions[i][1] for i in range(len(new_solutions))])))
            print('Number of unique solutions:', num_uniq_curr)
            top_k_obj_mean = np.mean(sorted(obj_values_all)[:TOP_K])
            print('Top K loss mean: {:.3f}'.format(top_k_obj_mean))
            pred_dataset.extend(torch.from_numpy(z_q[indices, :]), optim_data=obj_values)
            num_uniq_all = len(list(set([solutions[i][1] for i in range(len(solutions))])))
            print('Total number of unique solutions:', num_uniq_all)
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
    decoded_eq = get_DE_loss(decoded_changed, data, t_val, order=ORDER)
    print('Equations - Prediction loss: {:.3f}'.format(decoded_eq))

    print('True equation:', true_eq)
    print('Equation - True loss: {:.3f}'.format(get_DE_loss(true_eq, data, t_val, order=ORDER)))
    return decoded_sol, decoded_eq


if __name__ == '__main__':
    print('ODEFormer Case', case)
    print('Iterations per round: ', MAXITER)
    print('Number of production rules: ', grammar_model._grammar.dim)
    print('Maximum rule length: ', MAX_LEN)
    print('FSQ VAE Model file:', fsqae_modelname)
    print('FSQ scale factor:', FSQ_scale_factor)
    manager = multiprocessing.Manager()
    skeleton_dict = manager.dict()  # shared dictionary for skeletons, MSE_loss, optimised equation and complexity
    # no multiprocessing

    save_name = (cfg_train.outputs_dir+'/Output_B1_vf_'+filename+case+'_TAG_'+str(POPSIZE_INIT)+'_'+str(MAXITER)+'iter'+str(POPSIZE)+'.csv')
    print(save_name)
    print(true_eq)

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
                pred_sol, pred_eq = main(skeleton_dict, seed = i)
                csvwriter.writerow([i, pred_sol, pred_eq])
                i += 1
    else:
        # Save results in a CSV file
        with open(save_name, 'w', newline='') as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(['Run', 'Predicted solution', 'Loss equation'])
            for i in range(1, num_run + 1):
                print('### Run: ', i)
                pred_sol, pred_eq = main(skeleton_dict, seed = i)
                csvwriter.writerow([i, pred_sol, pred_eq])