import numpy as np
from docplex.mp.model import Model
from qiskit.primitives import StatevectorSampler
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.minimum_eigensolvers import QAOA, NumPyMinimumEigensolver
from qiskit_optimization.optimizers import COBYLA
from qiskit_optimization.translators import from_docplex_mp
from qiskit_optimization.utils import algorithm_globals


#Create QUBO
def qubo(n: int, vertex: np.array, edges: np.array, p: int) -> QuadraticProgram:
    mdl = Model()
    x = [mdl.binary_var("x%s" % i) for i in range(n)]

    objective = mdl.sum(
        [x[j] for j in range(n)]
    )
    objective += p * mdl.sum(
        [1 - x[edges[i][0]] - x[edges[i][1]] + x[edges[i][0]] * x[edges[i][1]] for i in range(6)]
    )
    
    mdl.minimize(objective)

    qp = from_docplex_mp(mdl)
    return qp

#Define graph
n = 5
p = 8
vertex = np.array([0, 1, 2, 3, 4])
edges = np.array(
    [
        [0, 1],
        [0, 2],
        [1, 3],
        [2, 3],
        [2, 4],
        [3, 4]
    ]
)

qubo = qubo(n, vertex, edges, p)
print(qubo.prettyprint())

#Run QAOA simulator
algorithm_globals.random_seed = 1
qaoa_run = QAOA(sampler=StatevectorSampler(seed=1), optimizer=COBYLA(), initial_point=[0.0, 1.0])

qaoa = MinimumEigenOptimizer(qaoa_run)

qaoa_result = qaoa.solve(qubo)
print(qaoa_result.prettyprint())
