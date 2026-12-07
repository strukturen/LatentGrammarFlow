# file to save parser trees and preprocess data by calculating vector fields
# ================================
# Karin Yu, 2026
# for B2 and B3
# perform this on cluster

from cfg_parser import *
from tqdm import tqdm
import numpy as np
import random
import h5py
import sympy
import sys
import time
sys.path.append('../')
from utils import *
# Suppress all warnings
import warnings
warnings.filterwarnings("ignore")

# define the following parameters
# benchmark B2
# cfg_grammar_file = 'grammar/nlode_b2_gvae.grammar'
# data_file = 'data/data_nlode_b2_datagen_51k_test.txt'
# dump_data_file = 'data/data_nlode_b2_datagen_51k_vf_test.h5'
cfg_grammar_file = '../grammar/nlode_b2_gvae.grammar'
data_file = '../data/data_b2_2k_test.txt'
dump_data_file = '../data/data_b2_2k_vf_test.h5'
# benchmark B3
# cfg_grammar_file = 'grammar/nlode_b3_gvae.grammar'
# data_file = 'data/data_b3_datagen_41k_train.txt'
# dump_data_file = 'data/data_b3_datagen_41k_vf_train.h5'
dump_data_file_bool = True
INCLUDES_FORCETERM = True # True for B2
#exec(open('../grammar/data_args_vf.py').read())
MAX_LEN = 70 # B2: 70, B3: 65
C_span = (-10,10)
num_coeff_samples = 25
u_low, u_high, n_u = 0, 100, 16
du_low, du_high, n_du = 0, 500, 16
t_low, t_high, n_t = 0, 10, 8

seed = 11
np.random.seed(seed)

# generate grid points
u_val = np.linspace(u_low,u_high,n_u)
du_val = np.linspace(du_low, du_high, n_du)
t_val = np.linspace(t_low, t_high, n_t)
val_grid = np.meshgrid(t_val,u_val,du_val, indexing="ij")

# find RHS
v = sympy.Symbol('v')
t = sympy.Symbol('t')
u = sympy.Symbol('u')
w = sympy.Symbol('w')
C = sympy.Symbol('C')
symbols = {"t": t, "u": u, "v": v, "C": C}

@with_timeout(5)
def get_rhs(expr, order): # for B2 + B3
    if order == 2:
        symbols["w"] = w
    # replace derivatives
    if order == 1:
        expr = expr.replace("diff(u,t)", "v")
    elif order == 2:
        expr = expr.replace("diff(diff(u,t),t)", "w")
        expr = expr.replace("diff(u,t)", "v")
    # makes equation explicit / RHS
    eq = sympy.sympify(expr) #, locals=symbols
    if order == 1:
        target = v
    elif order == 2:
        target = w
    sol = sympy.solve(eq, target, simplify=False)
    rhs_expr = sol[0]
    # Build SymPy module (torch-compatible)
    func_ = sympy.lambdify([t, u, v], sympy.sympify(rhs_expr))
    return func_

@with_timeout(5)
def func_eval(expr): # for B1
    eq = sympy.sympify(expr)  # , locals=symbols
    func_ = sympy.lambdify([t,u], eq)
    return func_

def generate_data_for_ode(ode_structure, order = 1,  num_coeff_samples=50):
    Num_C = ode_structure.count('C')
    C_dataset = C_span[0] + np.random.rand(num_coeff_samples,Num_C)*(C_span[1]-C_span[0])
    VF_dataset = []
    for i in range(num_coeff_samples):
        ode_expr = replace_C_with_values(ode_structure, np.expand_dims(C_dataset[i,:],0))
        VF_dataset.append(get_rhs(ode_expr, order)(val_grid[0], val_grid[1], val_grid[2])) # for B2 and B3
    VF_dataset_np = np.array(VF_dataset)
    return np.nanmean(VF_dataset_np,0), np.nanstd(VF_dataset_np,0)

# load grammar
grammar = Grammar(cfg_grammar_file)

# Check parser for all data
with open(data_file, 'r') as f:
    equations = f.readlines()
for i in range(len(equations)):
    equations[i] = equations[i].strip()

print('Number of equations:', len(equations))

if dump_data_file_bool:
    print('### Now generating one-hot encoding for the parsed trees')
    start_time = time.time()
    # save order, onehot_X, mean and std
    order_list = []
    onehot_list = []
    mean_list = []
    std_list = []
    num_invalid = 0
    for eq in tqdm(equations):
        onehot_list.append(grammar.create_one_hot(eq, MAX_LEN))
        if 'diff(diff(u,t),t)' in eq:
            order_list.append(2)
        elif 'diff(u,t)' in eq:
            order_list.append(1)
        if INCLUDES_FORCETERM:
            eq = eq.split('_')[0]
        try:
            m, s = generate_data_for_ode(eq, num_coeff_samples=num_coeff_samples,order=order_list[-1])
            if m.shape != (n_t, n_u,n_du): #
                raise ValueError
        except:
            m = np.zeros_like(mean_list[-1])
            s = np.ones_like(std_list[-1])*1e10
            num_invalid += 1
        m = np.clip(m, -1e10, 1e10)
        s = np.clip(s, 0, 1e10)
        m = np.nan_to_num(m, nan=0.0, posinf=1e10, neginf=-1e10)
        s = np.nan_to_num(s, nan=1e10, posinf=1e10, neginf=1e10)
        mean_list.append(m)
        std_list.append(s)
    end_time = time.time()
    print('# Time taken: {:.2f} s'.format(end_time - start_time))#
    print('# Number of invalid samples: ', num_invalid)
    all_order = np.array(order_list)
    all_onehot = np.vstack(onehot_list)
    all_mean = np.stack(mean_list, axis = 0)
    all_std = np.stack(std_list, axis = 0)
    print(all_onehot.shape, all_mean.shape, all_std.shape)
    # shuffle training set
    idxes = list(range(all_onehot.shape[0]))
    random.shuffle(idxes) # turn off for test dataset
    idxes = np.array(idxes, dtype=np.int32)
    all_onehot = all_onehot[idxes, :, :]
    all_order = all_order[idxes]
    all_mean = all_mean[idxes, :, :, :]
    all_std = all_std[idxes, :, :, :]
    h5f = h5py.File(dump_data_file, 'w')
    h5f.create_dataset('onehot', data=all_onehot)
    h5f.create_dataset('order', data=all_order)
    h5f.create_dataset('mean', data=all_mean)
    h5f.create_dataset('std', data=all_std)
    h5f.create_dataset('idx', data=idxes)
    h5f.close()