import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import math
from torch.utils.data import DataLoader, TensorDataset

TRAIN_SPLIT = 8545
INPUT_SIZE = 7
RNN_HIDDEN_SIZE = 256
MLP_HIDDEN_SIZE = 256
LATENT_SIZE = 128
NUM_MLP_HIDDEN_LAYERS = 4

LEARNING_RATE = 1e-3

EPOCHS = 10
BATCH_SIZE = 64

class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.i2h = nn.Linear(input_size, 4 * hidden_size, bias=False)
        self.h2h = nn.Linear(hidden_size, 4 * hidden_size)

    def forward(self, x, h_prev, c_prev):
        gates = self.i2h(x) + self.h2h(h_prev)
        forget_gate, input_gate, output_gate, cell_gate = gates.chunk(4, dim=0)
        forget_gate = torch.sigmoid(forget_gate)
        input_gate = torch.sigmoid(input_gate)
        output_gate = torch.sigmoid(output_gate)
        cell_gate = torch.tanh(cell_gate)
        c_current = forget_gate * c_prev + input_gate * cell_gate
        h_current = output_gate * torch.tanh(c_current)
        return h_current, c_current
    
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.hidden_layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers - 1)])

    def forward(self, x):
        output = torch.relu(self.input_layer(x))
        for hidden_layer in self.hidden_layers:
            output = torch.relu(hidden_layer(output))
        return output
    
class GaussNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers):
        super().__init__()
        self.backbone = MLP(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers)
        self.mean_output = nn.Linear(hidden_size, output_size)
        self.logvar_output = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        features = self.backbone(x)
        mean = self.mean_output(features)
        logvar = self.logvar_output(features)
        return mean, logvar
    
def get_reparameterized(gauss_net, network_input):
    mean, logvar = gauss_net(network_input)
    epsilon = torch.randn_like(logvar)
    return mean, logvar, epsilon * torch.exp(0.5 * logvar) + mean


dataset = pd.read_csv('/home/ali/nn-practice/vae/ETTh1.csv')
dataset = dataset.drop(columns=dataset.columns[0]).to_numpy()
dataset = torch.tensor(dataset, dtype=torch.float32)

train_dataset = dataset[:TRAIN_SPLIT, :]
test_dataset = dataset[TRAIN_SPLIT:, :]

train_col_min = train_dataset.min(dim=0, keepdim=True).values
train_col_max = train_dataset.max(dim=0, keepdim=True).values

train_dataset = (train_dataset - train_col_min) / (train_col_max - train_col_min)
test_dataset = (test_dataset - train_col_min) / (train_col_max - train_col_min)

train_loader = DataLoader(TensorDataset(train_dataset), batch_size=BATCH_SIZE)
test_loader = DataLoader(TensorDataset(test_dataset), batch_size=BATCH_SIZE)

lstm_cell = LSTMCell(input_size=MLP_HIDDEN_SIZE+MLP_HIDDEN_SIZE, hidden_size=RNN_HIDDEN_SIZE)
prior_network = GaussNet(input_size=RNN_HIDDEN_SIZE, hidden_size=MLP_HIDDEN_SIZE, output_size=LATENT_SIZE, num_layers=NUM_MLP_HIDDEN_LAYERS)
input_feature_extractor = MLP(input_size=INPUT_SIZE, hidden_size=MLP_HIDDEN_SIZE, num_layers=NUM_MLP_HIDDEN_LAYERS)
latent_feature_extractor = MLP(input_size=LATENT_SIZE, hidden_size=MLP_HIDDEN_SIZE, num_layers=NUM_MLP_HIDDEN_LAYERS)
encoder = GaussNet(input_size=MLP_HIDDEN_SIZE+RNN_HIDDEN_SIZE, hidden_size=MLP_HIDDEN_SIZE, output_size=LATENT_SIZE, num_layers=NUM_MLP_HIDDEN_LAYERS)
decoder = GaussNet(input_size=MLP_HIDDEN_SIZE+RNN_HIDDEN_SIZE, hidden_size=MLP_HIDDEN_SIZE, output_size=INPUT_SIZE, num_layers=NUM_MLP_HIDDEN_LAYERS)

optimizer = torch.optim.Adam(
    list(prior_network.parameters()) + list(input_feature_extractor.parameters()) +
    list(latent_feature_extractor.parameters()) + list(encoder.parameters()) + 
    list(decoder.parameters()) + list(lstm_cell.parameters()),
    lr=LEARNING_RATE
)

for epoch in range(EPOCHS):
    epoch_loss = 0.0
    for (train_batch,) in train_loader:
        rnn_hidden_state = torch.zeros(RNN_HIDDEN_SIZE)
        rnn_cell_state = torch.zeros(RNN_HIDDEN_SIZE)
        batch_loss = 0.0
        for time_index in range(train_batch.shape[0]):
            current_datapoint = train_batch[time_index, :]
            input_features = input_feature_extractor(current_datapoint)
            prior_latent_mean, prior_latent_logvar, prior_latent_variable = get_reparameterized(prior_network, rnn_hidden_state)
            posterior_latent_mean, posterior_latent_logvar, posterior_latent_variable = get_reparameterized(encoder, torch.cat((input_features, rnn_hidden_state)))
            latent_features = latent_feature_extractor(posterior_latent_variable)
            reconstructed_mean, reconstructed_logvar, reconstructed_datapoint = get_reparameterized(decoder, torch.cat((latent_features, rnn_hidden_state)))
            rnn_hidden_state, rnn_cell_state = lstm_cell(torch.cat((input_features, latent_features)), rnn_hidden_state, rnn_cell_state)
            kl = 0.5 * (prior_latent_logvar - posterior_latent_logvar + (posterior_latent_logvar.exp() + (posterior_latent_mean - prior_latent_mean) ** 2) / prior_latent_logvar.exp() - 1).sum()
            nll = 0.5 * (reconstructed_logvar + (current_datapoint - reconstructed_mean) ** 2 / reconstructed_logvar.exp() + math.log(2 * math.pi)).sum()
            batch_loss += kl + nll
        batch_loss /= train_batch.shape[0]
        epoch_loss += batch_loss.item()
        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()
    print(f'Epoch {epoch + 1} done. Epoch loss = {epoch_loss}.')

for index, (test_batch,) in enumerate(test_loader):
    rnn_hidden_state = torch.zeros(RNN_HIDDEN_SIZE)
    rnn_cell_state = torch.zeros(RNN_HIDDEN_SIZE)
    batch_loss = 0.0
    for time_index in range(test_batch.shape[0]):
        current_datapoint = test_batch[time_index, :]
        input_features = input_feature_extractor(current_datapoint)
        prior_latent_mean, prior_latent_logvar, prior_latent_variable = get_reparameterized(prior_network, rnn_hidden_state)
        posterior_latent_mean, posterior_latent_logvar, posterior_latent_variable = get_reparameterized(encoder, torch.cat((input_features, rnn_hidden_state)))
        latent_features = latent_feature_extractor(posterior_latent_variable)
        reconstructed_mean, reconstructed_logvar, reconstructed_datapoint = get_reparameterized(decoder, torch.cat((latent_features, rnn_hidden_state)))
        rnn_hidden_state, rnn_cell_state = lstm_cell(torch.cat((input_features, latent_features)), rnn_hidden_state, rnn_cell_state)
        # nll = 0.5 * (reconstructed_logvar + (current_datapoint - reconstructed_mean) ** 2 / reconstructed_logvar.exp() + math.log(2 * math.pi)).sum()
        mse = ((reconstructed_mean - current_datapoint) ** 2).mean()
        batch_loss += mse
    batch_loss /= test_batch.shape[0]
    print(f'Batch number {index + 1}. Reconstruction loss = {batch_loss.item()}.')
