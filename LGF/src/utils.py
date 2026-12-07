# Import public modules
import os
import random
import torch
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from pathlib import Path
from typing import List, Dict, Optional
    
def set_random_seed(random_seed:int) -> None:
    """ 
    Set random seed(s) for reproducibility. 
    
    Args:
        random_seed (int): Random seed to be used as basis 
            for the seeds of 'random', 'numpy', and 'torch'
            modules.
    
    """
    # Set random seeds for any modules that potentially use randomness
    random.seed(random_seed)
    np.random.seed(random_seed+1)
    torch.random.manual_seed(random_seed+2)

def to_numpy(x:ArrayLike) -> np.ndarray:
    """
    Map input x to numpy array.
    
    Args:
        x (np.ndarray or torch.tensor): Input to be mapped to numpy array.
    
    Return:
        (np.ndarray): Input x casted to a numpy array.
        
    """
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    elif isinstance(x, np.ndarray):
        return x
    else:
        err_msg = f"The input must be either a numpy array or a torch tensor, got type {type(x)} instead."
        raise TypeError(err_msg)

def get_property_distr(df:pd.DataFrame, 
                       which:str, 
                       property_name:str, 
                       num_valid_samples:int, 
                       enfore_uniqueness:bool=True) -> np.ndarray:
    """
    Return an array of property values to be extracted from a
    DataFrame containing generated molecules and their properties.
    
    Args:
        df (pandas.DataFrame): Dataframe with generated molecules
            and their properties as entries.
        which (str): Should the ground truth or predicted property
            values be extracted?
            Either the 'ground_truth' or 'predicted'.
        property_name (str): Name of the property the distribution
            should be obtained of.
        num_valid_samples (int): Number of valid samples (i.e. molecules)
            to extract from df to obtain the property distribution.
        enfore_uniqueness (bool): Ensure that all samples correspond to 
            different molecules.
            (Default: True)

    Return:
        (numpy.array) Array with the property values as entries.
    
    """
    # Construct datasets containing only the unique valid molecules
    #if enfore_uniqueness:
    #    filtered_df = filter_unique_valid(df, num_valid_samples)
    #else:
    filtered_df = df

    # Get the distribution of the property
    column  = f"{which}_{property_name}"
    return np.array(filtered_df[column])

def create_folder_if_inexistent(folder_path) -> None:
    """
    Create a folder (and its parents) if it does not exist yet. 
    
    Args:
        folder_path (str or Path): Path to the to be created (if it doesn't exist) folder.
    
    """
    if not os.path.exists(folder_path):
        Path(folder_path).mkdir(parents=True, exist_ok=True)
        print(f"Created the following inexistent folder (and any inexistent parents): {folder_path}")
