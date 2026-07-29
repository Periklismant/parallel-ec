import os
import numpy as np
from scipy import sparse as sp
from scipy.sparse import linalg as lg
#lg.use_solver(useUmfpack=True, assumeSortedIndices=True)
import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy import linalg as jlg
import torch
import itertools
from time import process_time


def old_scipy_solver(initiations_or_matrix_B, terminations_or_matrix_C, method='crisp'):

    if not isinstance(initiations_or_matrix_B, sp.sparray) or not isinstance(terminations_or_matrix_C, sp.sparray):
        initiations_or_matrix_B = sp.csr_array(initiations_or_matrix_B)
        terminations_or_matrix_C = sp.csr_array(terminations_or_matrix_C)

    shape = initiations_or_matrix_B.shape
    if len(shape) == 1:
        shape = (1,) + shape
    new_shape = (shape[0] * shape[1], 1)
    
    U = sp.diags_array([1.0], offsets=1, shape=(shape[1], shape[1]))
    vector_b = initiations_or_matrix_B @ U
    vector_b = vector_b.reshape(new_shape, order='C').toarray()

    vector_t = np.reshape(terminations_or_matrix_C.toarray(), shape=(new_shape[0],), order='C')
    matrix_G1 = sp.diags_array([[1.0], vector_t], offsets=[0, -1], shape=(new_shape[0], new_shape[0]), format='csc')
    matrix_G2 = sp.diags_array([-1.0], offsets=[-1], shape=(new_shape[0], new_shape[0]), format='csc')

    # start timer here
    er_start = process_time()

    # linear equation solving
    matrix_G = matrix_G1 + matrix_G2
    vector_h = lg.spsolve(matrix_G, vector_b)
    if method == 'crisp':
        vector_h[vector_h > 1.0] = 1.0
    
    # stop timer here
    er_end = process_time()
    print(int(round(((er_end - er_start) * 1000))))

    holdsAt = vector_h.reshape(shape, order='C')
    
    return holdsAt


def scipy_solver_new(initiations_or_matrix_B, terminations_or_matrix_C, method='crisp'):

    if not isinstance(initiations_or_matrix_B, sp.sparray) or not isinstance(terminations_or_matrix_C, sp.sparray):
        initiations_or_matrix_B = sp.csr_array(initiations_or_matrix_B)
        terminations_or_matrix_C = sp.csr_array(terminations_or_matrix_C)

    shape = initiations_or_matrix_B.shape
    if len(shape) == 1:
        shape = (1,) + shape
    new_shape = (shape[0] * shape[1], 1)
    
    U = sp.diags_array([1.0], offsets=1, shape=(shape[1], shape[1]))
    vector_b = initiations_or_matrix_B @ U
    vector_b = vector_b.reshape(new_shape, order='C').toarray()

    vector_t = np.reshape(terminations_or_matrix_C.toarray(), shape=(new_shape[0],), order='C')
    matrix_G1 = sp.diags_array([[1.0], vector_t], offsets=[0, -1], shape=(new_shape[0], new_shape[0]), format='csc')
    matrix_G2 = sp.diags_array([-1.0], offsets=[-1], shape=(new_shape[0], new_shape[0]), format='csc')

    # start timer here
    er_start = process_time()

    # linear equation solving
    matrix_G = matrix_G1 + matrix_G2
    vector_h = lg.spsolve_triangular(matrix_G, vector_b, lower=True, overwrite_A=True, overwrite_b=True, unit_diagonal=True)
    if method == 'crisp':
        vector_h[vector_h > 1.0] = 1.0
    
    # stop timer here
    er_end = process_time()
    print(int(round(((er_end - er_start) * 1000))))

    holdsAt = vector_h.reshape(shape, order='C')
    
    return holdsAt


def scipy_solver_only_synthetic_probabilistic(matrix_B, matrix_C):

    if not isinstance(matrix_B, sp.sparray) or not isinstance(matrix_C, sp.sparray):
        matrix_B = sp.csr_array(matrix_B)
        matrix_C = sp.csr_array(matrix_C)

    shape = matrix_B.shape
    if len(shape) == 1:
        shape = (1,) + shape
    new_shape = (shape[0] * shape[1], 1)
    
    U = sp.diags_array([1.0], offsets=1, shape=(shape[1], shape[1]))
    vector_b = matrix_B @ U
    vector_b = vector_b.reshape(new_shape, order='C').toarray()

    vector_t = np.reshape(matrix_C.toarray(), shape=(new_shape[0],), order='C')
    matrix_G1 = sp.diags_array([[1.0], vector_t], offsets=[0, -1], shape=(new_shape[0], new_shape[0]), format='csc')
    matrix_G2 = sp.diags_array([[1.0], [-1.0]], offsets=[0, -1], shape=(new_shape[0], new_shape[0]), format='csc')

    # start timer here
    er_start = process_time()

    # linear equation solving
    matrix_G = matrix_G1 * matrix_G2
    vector_h = lg.spsolve_triangular(matrix_G, vector_b, lower=True, overwrite_A=True, overwrite_b=True, unit_diagonal=True)
    
    # stop timer here
    er_end = process_time()
    print(int(round(((er_end - er_start) * 1000))))

    holdsAt = vector_h.reshape(shape, order='C')
    
    return holdsAt

