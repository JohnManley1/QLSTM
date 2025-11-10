# QLSTM.py
import torch
from torch import nn
import pennylane as qml
from pennylane import numpy as np
from pennylane_qiskit import AerDevice, IBMQDevice


# ==========================================
#  Dataset for sequence input
# ==========================================
class SequenceDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe, target, features, sequence_length=5):
        self.features = features
        self.target = target
        self.sequence_length = sequence_length
        self.y = torch.tensor(dataframe[self.target].values).float()
        self.X = torch.tensor(dataframe[self.features].values).float()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        if i >= self.sequence_length - 1:
            i_start = i - self.sequence_length + 1
            x = self.X[i_start:(i + 1), :]
        else:
            padding = self.X[0].repeat(self.sequence_length - i - 1, 1)
            x = self.X[0:(i + 1), :]
            x = torch.cat((padding, x), 0)
        return x, self.y[i]


# ==========================================
# Classical LSTM model
# ==========================================
class ShallowRegressionLSTM(nn.Module):
    def __init__(self, num_sensors, hidden_units, num_layers=1):
        super().__init__()
        self.num_sensors = num_sensors
        self.hidden_units = hidden_units
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=num_sensors,
            hidden_size=hidden_units,
            batch_first=True,
            num_layers=num_layers,
        )
        self.linear = nn.Linear(hidden_units, 1)

    def forward(self, x):
        batch_size = x.shape[0]
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_units)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_units)
        _, (hn, _) = self.lstm(x, (h0, c0))
        out = self.linear(hn[0]).flatten()
        return out


# ==========================================
# Quantum LSTM using Qiskit backend
# ==========================================
class QLSTM(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        n_qubits=4,
        n_qlayers=1,
        batch_first=True,
        backend="aer",  # "aer" for simulator, "ibmq" for real hardware
        ibmq_device="ibmq_qasm_simulator",  # change to e.g. "ibmq_belem"
    ):
        super().__init__()

        # ---- Basic sizes ----
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.concat_size = self.n_inputs + self.hidden_size
        self.n_qubits = n_qubits
        self.n_qlayers = n_qlayers
        self.backend = backend
        self.batch_first = batch_first
        self.ibmq_device = ibmq_device

        # ---- Setup devices ----
        wires = list(range(self.n_qubits))
        if backend == "aer":
            self.device_name = "qiskit.aer"
            self.device_kwargs = {"wires": wires, "shots": None}
            dev = AerDevice(**self.device_kwargs)
        elif backend == "ibmq":
            self.device_name = f"qiskit.ibmq ({ibmq_device})"
            self.device_kwargs = {"wires": wires, "shots": 1024, "backend": ibmq_device}
            dev = IBMQDevice(**self.device_kwargs)
        else:
            raise ValueError("Backend must be 'aer' or 'ibmq'.")

        print(f"Using backend: {self.device_name} with {self.n_qubits} qubits")

        # ---- Quantum layer setup ----
        def q_circuit(inputs, weights):
            qml.templates.AngleEmbedding(inputs, wires=wires, rotation="Y")
            qml.templates.StronglyEntanglingLayers(weights, wires=wires)
            return [qml.expval(qml.PauliZ(w)) for w in wires]

        weight_shapes = {"weights": (self.n_qlayers, self.n_qubits, 3)}

        # Create one QNode per LSTM gate
        self.qnodes = {
            name: qml.QNode(q_circuit, dev, interface="torch")
            for name in ["forget", "input", "update", "output"]
        }

        # Convert QNodes into Torch layers
        self.VQC = {
            name: qml.qnn.TorchLayer(self.qnodes[name], weight_shapes)
            for name in self.qnodes
        }

        # ---- Classical connection layers ----
        self.clayer_in = nn.Linear(self.concat_size, self.n_qubits)
        self.clayer_out = nn.Linear(self.n_qubits, self.hidden_size)

    def forward(self, x, init_states=None):
        if self.batch_first:
            batch_size, seq_length, _ = x.size()
        else:
            seq_length, batch_size, _ = x.size()

        if init_states is None:
            h_t = torch.zeros(batch_size, self.hidden_size)
            c_t = torch.zeros(batch_size, self.hidden_size)
        else:
            h_t, c_t = init_states
            if h_t.dim() == 3:
                h_t = h_t[0]
            if c_t.dim() == 3:
                c_t = c_t[0]

        hidden_seq = []

        for t in range(seq_length):
            x_t = x[:, t, :]
            v_t = torch.cat((h_t, x_t), dim=1)
            y_t = self.clayer_in(v_t)

            f_t = torch.sigmoid(self.clayer_out(self.VQC["forget"](y_t)))
            i_t = torch.sigmoid(self.clayer_out(self.VQC["input"](y_t)))
            g_t = torch.tanh(self.clayer_out(self.VQC["update"](y_t)))
            o_t = torch.sigmoid(self.clayer_out(self.VQC["output"](y_t)))

            c_t = f_t * c_t + i_t * g_t
            h_t = o_t * torch.tanh(c_t)
            hidden_seq.append(h_t.unsqueeze(1))

        hidden_seq = torch.cat(hidden_seq, dim=1)
        return hidden_seq, (h_t.unsqueeze(0), c_t.unsqueeze(0))


# ==========================================
# Wrapper regression model using QLSTM
# ==========================================
class QShallowRegressionLSTM(nn.Module):
    def __init__(self, num_sensors, hidden_units, n_qubits=4, n_qlayers=1, backend="aer", ibmq_device="ibmq_qasm_simulator"):
        super().__init__()
        self.num_layers = 1
        self.hidden_units = hidden_units

        self.lstm = QLSTM(
            input_size=num_sensors,
            hidden_size=hidden_units,
            batch_first=True,
            n_qubits=n_qubits,
            n_qlayers=n_qlayers,
            backend=backend,
            ibmq_device=ibmq_device,
        )
        self.linear = nn.Linear(hidden_units, 1)

    def forward(self, x):
        batch_size = x.shape[0]
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_units)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_units)
        _, (hn, _) = self.lstm(x, (h0, c0))
        out = self.linear(hn[0]).flatten()
        return out
