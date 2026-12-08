import torch
import torch.nn as nn

class CNNBranch(nn.Module):
    """
    Convolutional branch for acoustic data (spectrograms).
    Input: 2-D spectrogram [batch, 1, freq, time]
    Output: 128-d feature vector
    """
    def __init__(self, input_channels=1, output_dim=128):
        super(CNNBranch, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # adaptive pooling gives a fixed output size whatever the input size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.flatten = nn.Flatten()
        
        # after adaptive pooling: 128 * 4 * 4 = 2048 values
        self.fc = nn.Linear(128 * 4 * 4, output_dim)
        
    def forward(self, x):
        x = self.features(x)
        x = self.adaptive_pool(x)
        x = self.flatten(x)
        x = self.fc(x) # [fix] ReLU removed so the output stays a logit
        return x


class LSTMBranch(nn.Module):
    """
    LSTM branch for pressure and accelerometer time series.
    Input: 1-D time series [batch, time]
    Output: 32-d temporal feature vector
    """
    def __init__(self, input_size=1, hidden_dim1=64, hidden_dim2=32, output_dim=32):
        super(LSTMBranch, self).__init__()
        
        # with batch_first=True the LSTM expects (batch, sequence, feature)
        self.lstm1 = nn.LSTM(input_size, hidden_dim1, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_dim1, hidden_dim2, batch_first=True)
        self.fc = nn.Linear(hidden_dim2, output_dim)
        
    def forward(self, x):
        # x usually arrives as (batch, sequence); the LSTM needs a feature dimension of 1
        if len(x.shape) == 2:
            x = x.unsqueeze(-1) # becomes (batch, sequence, 1)
            
        lstm_out, _ = self.lstm1(x)
        lstm_out, _ = self.lstm2(lstm_out)
        
        # keep the summary at the last time step only
        last_out = lstm_out[:, -1, :] 
        features = self.fc(last_out) # [fix] ReLU removed so the output stays a logit
        return features


class HybridLeakDetector(nn.Module):
    """
    Hybrid model that fuses the CNN and LSTM branches and makes the final decision.
    The intermediate hybrid feature vector is also returned for external models (random forest, XGBoost).
    """
    def __init__(self, lstm_input_size=1):
        super(HybridLeakDetector, self).__init__()
        self.cnn_branch = CNNBranch(output_dim=128)
        self.lstm_branch = LSTMBranch(input_size=lstm_input_size, output_dim=32)
        
        # equaliser layer: keeps the CNN branch from dominating the LSTM branch
        self.bn_fusion = nn.BatchNorm1d(160)
        
        # 128 (spectral) + 32 (temporal) = 160 features
        self.classifier = nn.Sequential(
            nn.Linear(160, 64),
            nn.ReLU(),
            nn.Dropout(0.3), # against over-fitting
            nn.Linear(64, 1)
            # [fix] sigmoid removed because BCEWithLogitsLoss is used
        )
        
    def forward(self, acoustic_input, timeseries_input):
        cnn_features = self.cnn_branch(acoustic_input)
        lstm_features = self.lstm_branch(timeseries_input)
        
        # concatenate the features (fusion)
        raw_hybrid_features = torch.cat((cnn_features, lstm_features), dim=1)
        
        # equalise feature variances (for XGBoost and the classifier head)
        hybrid_features = self.bn_fusion(raw_hybrid_features)
        
        # prediction of the neural classifier
        dl_output = self.classifier(hybrid_features)
        
        # return both the neural prediction and the intermediate features (for XGBoost / RF)
        return dl_output, hybrid_features

