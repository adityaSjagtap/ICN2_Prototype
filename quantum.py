from qiskit import QuantumCircuit, Aer, execute
import numpy as np

def quantum_cost(theta):
    qc = QuantumCircuit(2, 2)
    qc.rx(theta[0], 0)
    qc.ry(theta[1], 1)
    qc.cx(0, 1)
    backend = Aer.get_backend('statevector_simulator')
    job = execute(qc, backend)
    state = job.result().get_statevector()
    H = np.array([[1, 0], [0, -1]])
    return np.abs(np.vdot(state, np.kron(H, H) @ state))

theta = [0.1, 0.2]
cost = quantum_cost(theta)
print(f"Quantum Cost: {cost:.4f}")