# This is directly taken from the GODE paper by Yu et al. 2025 titled 'Grammar-based Ordinary Differential Equation Discovery' (Link: https://doi.org/10.1016/j.ymssp.2025.113395) as well as its GitHub repository (https://github.com/ETH-IBK-SMECH/GODE).
# The parameters might have been adapted
# ================================
# File to generate parser trees
# ================================
# Karin Yu, 2024

from cfg_parser import *
import numpy as np
import random
import h5py
import torch

#define the following parameters
cfg_grammar_file = '../grammar/nlode_b2_datagen.grammar'
#exec(open('../grammar/data_args_vf.py').read())
MAX_LEN = 50
data_file_train = '../data/data_b2_2k_train.txt'
data_file_test = '../data/data_b2_2k_test.txt'
n_grammar = 2000

# function for preprocessing for CONT5 and CONT6
def preprocess_eq(eq):
    eq_ = eq.split('+')
    for i in range(len(eq_)):
        if eq_[i][0] != 'C':
            eq_[i] = eq_[i][1:]
    #eq_ = eq_[:-1]+eq_[-1].split('-(',1) # How to solve this!
    #eq_[-1] = '-'+eq_[-1][:-1]
    #eq_list = list(set(eq_[:-1]))
    #eq_list = sorted(eq_list, key=lambda x: len(x))[::-1]
    eq_list = list(set(eq_))
    eq_list = sorted(eq_list, key=lambda x: len(x))
    return "+".join(eq_list)

# load grammar
grammar = Grammar(cfg_grammar_file, pcfg = True) # turn on or off if PCFG

# add attributes
disallowed_dict = {
    #'log': ['log', 'exp'],
    #'exp': ['log', 'exp'],
    #'sin': ['exp', 'log', 'sin', 'cos'],
    #'cos': ['exp', 'log', 'sin', 'cos'],
}

grammar.add_disallowed(disallowed_dict)

# Check parser for all data
#with open(rtg_data_file_train, 'r') as f:
#    all_data = f.readlines()
#with open(rtg_data_file_test, 'r') as f:
#    equations_test = f.readlines()
#for i in range(len(all_data)):
#    all_data[i] = all_data[i].strip()
#for i in range(len(equations_test)):
#    all_data.append(equations_test[i].strip())
all_data = set()
n_rtgae = len(all_data)
torch.manual_seed(11)

# 3. Sobol sampling
soboleng = torch.quasirandom.SobolEngine(dimension=grammar.dim, scramble=True, seed=11)

"""# function to check for trivial solutions
solutions_check_trivial = ['t', '-t', 'sin(3*t)', 'cos(t/4)+t/3']
tol_trivial_DE = 0.1
t_val = np.linspace(1e-15, 3, 100)

def check_trivial_eq(expr):
    # computes the loss of the equation = 0
    if expr.count('diff') == 0 or expr.count('diff(diff(diff') > 0:
        return False
    t = spe.symbols('t')
    expr1 = expr.replace('diff', 'spe.diff')
    expr1 = expr1.replace('exp', 'spe.exp')
    expr1 = expr1.replace('cos', 'spe.cos')
    expr1 = expr1.replace('sin', 'spe.sin')
    expr1 = expr1.replace('log', 'spe.log')
    expr1 = expr1.replace('^', '**')
    means = []
    for s in solutions_check_trivial:
        u = spe.sympify(s)
        eq = eval(expr1)
        d_check = spe.lambdify(t, [eq])
        d_val_check = d_check(t_val)[0]
        means.append(abs(np.mean(d_val_check)))
    if np.mean(means) < tol_trivial_DE or np.isnan(np.mean(means)):
        return False
    return True"""

failed = 0
while len(all_data)-n_rtgae < n_grammar:
    uniform = soboleng.draw(MAX_LEN)
    z = (torch.erfinv(2 * uniform-1) * (2 ** 0.5)) * 2
    z = z.unsqueeze(0)
    try:
        X_hat = grammar.sample_using_masks(z.numpy(), True)  # check here there are many random things
        seq = grammar.generate_sequence(X_hat)[0]
        #seq = preprocess_eq(seq[0]) # B1 and B3 on, B2 turn off!
        if X_hat.shape[1] <= MAX_LEN and len(seq) > 0 and not seq in all_data and 'diff' in seq and not 'diff(diff(diff(u,t),t),t)' in seq:# and (not seq[0].count('diff') == 1 and '0' in seq[0]): #and check_trivial_eq(seq[0]): #exclude order 3 derivatives
            all_data.add(seq)
            #print('Generated data:', seq[0])
    except:
        #print('Random generation failed')
        failed += 1
        #break
    if (len(all_data)-n_rtgae) % 200 == 0:
        print('Generated', len(all_data)-n_rtgae, 'equations')
print('Number of failed generations:', failed)
print('Random shuffle...')

np.random.seed(11)
all_data = list(all_data)
np.random.shuffle(all_data)

print('Total number of data:', len(all_data))

n_train = n_grammar-1000
training_data = all_data[:n_train]
test_data = all_data[n_train:]

with open(data_file_train, 'w') as file:
    for string in training_data:
        # Write each string to a new line in the file
        file.write(f"{string}\n")

with open(data_file_test, 'w') as file:
    for string in test_data:
        # Write each string to a new line in the file
        file.write(f"{string}\n")
print('Finished generating and writing')
