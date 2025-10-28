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
# Classical LSTM (clean)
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
# Quantum LSTM (corrected)
# ----------------------------
class QLSTM(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        n_qubits=4,
        n_qlayers=1,
        n_vrotations=3,  # kept for compatibility; template uses 3 rotations per wire internally
        batch_first=True,
        return_sequences=False,
        return_state=False,
        backend="ionq.simulator",  # change to "ionq.simulator" or "ionq.qpu" to use IonQ (requires pennylane-ionq)
    ):
        """
        QLSTM: quantum LSTM cell using PennyLane TorchLayer wrappers.

        - Defaults to 'default.qubit' local simulator.
        - To use IonQ: set backend="ionq.simulator" or "ionq.qpu", install pennylane-ionq
          and set environment variable IONQ_API_KEY.
        """
        super(QLSTM, self).__init__()

        # basic sizes
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        # concat_size must be defined before any layer that uses it:
        self.concat_size = self.n_inputs + self.hidden_size

        # quantum layer params
        self.n_qubits = n_qubits
        self.n_qlayers = n_qlayers
        self.n_vrotations = n_vrotations
        self.backend = backend

        # other flags
        self.batch_first = batch_first
        self.return_sequences = return_sequences
        self.return_state = return_state

        # ----- Devices and wires -----
        # PennyLane expects wires as an integer or a list of integers for most backends.
        wires = list(range(self.n_qubits))
        # create one device per gate (matches original layout)
        # Note: for local testing use "default.qubit"; to use IonQ replace with "ionq.qpu" or "ionq.simulator"
        self.dev_forget = qml.device(self.backend, wires=wires)
        self.dev_input = qml.device(self.backend, wires=wires)
        self.dev_update = qml.device(self.backend, wires=wires)
        self.dev_output = qml.device(self.backend, wires=wires)

        # store wire lists for use inside circuits
        self.wires_forget = wires
        self.wires_input = wires
        self.wires_update = wires
        self.wires_output = wires

        # -------------------------
        # Quantum circuit templates
        # We'll use AngleEmbedding + StronglyEntanglingLayers (stable & supported)
        # The TorchLayer expects qnode(inputs, weights)
        # -------------------------

        # weight shape for StronglyEntanglingLayers is (n_layers, n_qubits, 3)
        weight_shapes = {"weights": (self.n_qlayers, self.n_qubits, 3)}
        print(
            f"weight_shapes = (n_qlayers, n_qubits, 3) = ({self.n_qlayers}, {self.n_qubits}, 3)"
        )

        # define qnode circuits (function-style)
        def _circuit_forget(inputs, weights):
            # inputs: shape (n_qubits,) or length-n_qubits tensor
            # weights: shape (n_qlayers, n_qubits, 3)
            qml.templates.AngleEmbedding(inputs, wires=self.wires_forget, rotation="Y")
            qml.templates.StronglyEntanglingLayers(weights, wires=self.wires_forget)
            return [qml.expval(qml.PauliZ(w)) for w in self.wires_forget]

        def _circuit_input(inputs, weights):
            qml.templates.AngleEmbedding(inputs, wires=self.wires_input, rotation="Y")
            qml.templates.StronglyEntanglingLayers(weights, wires=self.wires_input)
            return [qml.expval(qml.PauliZ(w)) for w in self.wires_input]

        def _circuit_update(inputs, weights):
            qml.templates.AngleEmbedding(inputs, wires=self.wires_update, rotation="Y")
            qml.templates.StronglyEntanglingLayers(weights, wires=self.wires_update)
            return [qml.expval(qml.PauliZ(w)) for w in self.wires_update]

        def _circuit_output(inputs, weights):
            qml.templates.AngleEmbedding(inputs, wires=self.wires_output, rotation="Y")
            qml.templates.StronglyEntanglingLayers(weights, wires=self.wires_output)
            return [qml.expval(qml.PauliZ(w)) for w in self.wires_output]

        # Wrap qnodes with QNode objects
        self.qlayer_forget = qml.QNode(_circuit_forget, self.dev_forget, interface="torch")
        self.qlayer_input = qml.QNode(_circuit_input, self.dev_input, interface="torch")
        self.qlayer_update = qml.QNode(_circuit_update, self.dev_update, interface="torch")
        self.qlayer_output = qml.QNode(_circuit_output, self.dev_output, interface="torch")

        # TorchLayer wrappers translate qnodes -> torch.nn.Module layers
        self.VQC = {
            "forget": qml.qnn.TorchLayer(self.qlayer_forget, weight_shapes),
            "input": qml.qnn.TorchLayer(self.qlayer_input, weight_shapes),
            "update": qml.qnn.TorchLayer(self.qlayer_update, weight_shapes),
            "output": qml.qnn.TorchLayer(self.qlayer_output, weight_shapes),
        }

        # classical interface around the quantum layers
        # maps concatenated (hidden+input) -> n_qubits (so it fits the AngleEmbedding)
        self.clayer_in = torch.nn.Linear(self.concat_size, self.n_qubits)
        # after VQC returns expectation values per qubit, map back to hidden_size
        self.clayer_out = torch.nn.Linear(self.n_qubits, self.hidden_size)

    def forward(self, x, init_states=None):
        """
        x: (batch_size, seq_length, feature_size) if batch_first True
        returns: hidden_seq (batch_size, seq_length, hidden_size), (h_t, c_t)
        """
        if self.batch_first:
            batch_size, seq_length, features_size = x.size()
        else:
            seq_length, batch_size, features_size = x.size()

        # initial states
        if init_states is None:
            h_t = torch.zeros(batch_size, self.hidden_size)
            c_t = torch.zeros(batch_size, self.hidden_size)
        else:
            h_t, c_t = init_states
            # If user passed full LSTM-style stacked states, take first layer
            if h_t.dim() == 3:
                h_t = h_t[0]
            if c_t.dim() == 3:
                c_t = c_t[0]

        hidden_seq = []

        for t in range(seq_length):
            x_t = x[:, t, :]  # (batch, features)
            v_t = torch.cat((h_t, x_t), dim=1)  # (batch, concat_size)

            # map into quantum input shape
            y_t = self.clayer_in(v_t)  # (batch, n_qubits)

            # The TorchLayer expects input tensors shaped (batch, n_qubits)
            # Each VQC[...] returns (batch, n_qubits) (since qnode returns n_qubits expvals)
            # We then pass through a classical layer and activations to produce standard LSTM gates.

            f_t = torch.sigmoid(self.clayer_out(self.VQC["forget"](y_t)))
            i_t = torch.sigmoid(self.clayer_out(self.VQC["input"](y_t)))
            g_t = torch.tanh(self.clayer_out(self.VQC["update"](y_t)))
            o_t = torch.sigmoid(self.clayer_out(self.VQC["output"](y_t)))

            # update cell & hidden
            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = o_t * torch.tanh(c_t)

            hidden_seq.append(h_t.unsqueeze(1))  # (batch, 1, hidden_size)

        hidden_seq = torch.cat(hidden_seq, dim=1)  # (batch, seq_length, hidden_size)
        return hidden_seq, (h_t.unsqueeze(0), c_t.unsqueeze(0))


# ----------------------------
# Wrapper regression model that uses QLSTM
# ----------------------------
class QShallowRegressionLSTM(nn.Module):
    def __init__(self, num_sensors, hidden_units, n_qubits=4, n_qlayers=1, backend="default.qubit"):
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