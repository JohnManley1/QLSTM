# QLSTM.py
import torch
from torch import nn
import pennylane as qml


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
            x = self.X[i_start : (i + 1), :]
        else:
            padding = self.X[0].repeat(self.sequence_length - i - 1, 1)
            x = self.X[0 : (i + 1), :]
            x = torch.cat((padding, x), 0)

        return x, self.y[i]


# ----------------------------
# Classical LSTM
# ----------------------------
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
            num_layers=self.num_layers,
        )
        self.linear = nn.Linear(in_features=self.hidden_units, out_features=1)

    def forward(self, x):
        batch_size = x.shape[0]
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_units).requires_grad_()
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_units).requires_grad_()
        _, (hn, _) = self.lstm(x, (h0, c0))
        out = self.linear(hn[0]).flatten()
        return out


# ----------------------------
# Quantum LSTM (Qiskit backend)
# ----------------------------
class QLSTM(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        n_qubits=4,
        n_qlayers=1,
        n_vrotations=3,
        batch_first=True,
        return_sequences=False,
        return_state=False,
        backend="qiskit.aer",  # change to "qiskit.ibmq" for real hardware
    ):
        """
        QLSTM using Qiskit via PennyLane.

        To use:
        - Local simulator: backend="qiskit.aer"
        - IBM hardware: backend="qiskit.ibmq" (requires IBMQ token setup)
        """
        backend="qiskit.aer"
        super(QLSTM, self).__init__()

        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.concat_size = self.n_inputs + self.hidden_size
        self.n_qubits = n_qubits
        self.n_qlayers = n_qlayers
        self.n_vrotations = n_vrotations
        self.backend = backend
        self.batch_first = batch_first
        self.return_sequences = return_sequences
        self.return_state = return_state

        # --------------------------
        # Qiskit Devices
        # --------------------------
        wires = list(range(self.n_qubits))
        dev_kwargs = {"wires": wires, "shots": None}

        if backend == "qiskit.aer":
            dev_name = "qiskit.aer"
        elif backend == "qiskit.ibmq":
            dev_name = "qiskit.ibmq"  # real IBM QPU (requires IBMQ account)
        else:
            raise ValueError("Unsupported Qiskit backend. Use 'qiskit.aer' or 'qiskit.ibmq'.")

        self.dev_forget = qml.device(dev_name, **dev_kwargs)
        self.dev_input = qml.device(dev_name, **dev_kwargs)
        self.dev_update = qml.device(dev_name, **dev_kwargs)
        self.dev_output = qml.device(dev_name, **dev_kwargs)

        self.wires_forget = wires
        self.wires_input = wires
        self.wires_update = wires
        self.wires_output = wires

        weight_shapes = {"weights": (self.n_qlayers, self.n_qubits, 3)}
        print(
            f"Using {dev_name} | weight_shapes = (n_qlayers, n_qubits, 3) = ({self.n_qlayers}, {self.n_qubits}, 3)"
        )

        # --------------------------
        # Define QNode circuits
        # --------------------------
        def _make_circuit(wires):
            def circuit(inputs, weights):
                qml.templates.AngleEmbedding(inputs, wires=wires, rotation="Y")
                qml.templates.StronglyEntanglingLayers(weights, wires=wires)
                return [qml.expval(qml.PauliZ(w)) for w in wires]
            return circuit

        # Create QNodes
        self.qlayer_forget = qml.QNode(_make_circuit(self.wires_forget), self.dev_forget, interface="torch")
        self.qlayer_input = qml.QNode(_make_circuit(self.wires_input), self.dev_input, interface="torch")
        self.qlayer_update = qml.QNode(_make_circuit(self.wires_update), self.dev_update, interface="torch")
        self.qlayer_output = qml.QNode(_make_circuit(self.wires_output), self.dev_output, interface="torch")

        # Wrap QNodes with TorchLayer
        self.VQC = {
            "forget": qml.qnn.TorchLayer(self.qlayer_forget, weight_shapes),
            "input": qml.qnn.TorchLayer(self.qlayer_input, weight_shapes),
            "update": qml.qnn.TorchLayer(self.qlayer_update, weight_shapes),
            "output": qml.qnn.TorchLayer(self.qlayer_output, weight_shapes),
        }

        # Classical linear layers for input/output transformation
        self.clayer_in = torch.nn.Linear(self.concat_size, self.n_qubits)
        self.clayer_out = torch.nn.Linear(self.n_qubits, self.hidden_size)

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

            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = o_t * torch.tanh(c_t)

            hidden_seq.append(h_t.unsqueeze(1))

        hidden_seq = torch.cat(hidden_seq, dim=1)
        return hidden_seq, (h_t.unsqueeze(0), c_t.unsqueeze(0))


# ----------------------------
# Wrapper regression model
# ----------------------------
class QShallowRegressionLSTM(nn.Module):
    def __init__(self, num_sensors, hidden_units, n_qubits=4, n_qlayers=1, backend="qiskit.aer"):
        super().__init__()
        self.num_sensors = num_sensors
        self.hidden_units = hidden_units
        self.num_layers = 1

        self.lstm = QLSTM(
            input_size=num_sensors,
            hidden_size=hidden_units,
            batch_first=True,
            n_qubits=n_qubits,
            n_qlayers=n_qlayers,
            backend=backend,
        )
        self.linear = nn.Linear(in_features=self.hidden_units, out_features=1)

    def forward(self, x):
        batch_size = x.shape[0]
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_units).requires_grad_()
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_units).requires_grad_()
        _, (hn, _) = self.lstm(x, (h0, c0))
        out = self.linear(hn[0]).flatten()
        return out