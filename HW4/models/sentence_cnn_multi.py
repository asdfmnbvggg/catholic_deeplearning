import numpy as np
import torch
from torch import nn

class ConvFeatures(nn.Module):
    def __init__(self, word_dimension, filter_lengths, filter_counts, dropout_rate):
        super().__init__()
        conv = []
        for size, num in zip(filter_lengths, filter_counts):
            conv2d = nn.Conv2d(1, num, (size, word_dimension))
            nn.init.kaiming_normal_(conv2d.weight, mode='fan_out', nonlinearity='relu')
            nn.init.zeros_(conv2d.bias)
            conv.append(nn.Sequential(conv2d, nn.ReLU(inplace=True)))
        self.conv = nn.ModuleList(conv)
        self.filter_sizes = filter_lengths
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, embedded_words):
        features = []
        for filter_size, conv in zip(self.filter_sizes, self.conv):
            conv_output = conv(embedded_words)  # shape: [batch, num_filters, seq_len - filter_size + 1, 1]
            conv_output = conv_output.squeeze(3).max(dim=2)[0]  # max pooling -> [batch, num_filters]
            features.append(conv_output)
        features = torch.cat(features, dim=1)
        dropped_features = self.dropout(features)
        return dropped_features

class SentenceCnnMultichannel(nn.Module):
    def __init__(self, nb_classes, word_embedding_numpy, filter_lengths, filter_counts, dropout_rate):
        super().__init__()
        vocab_size, word_dimension = word_embedding_numpy.shape

        # 3 종류의 임베딩 정의
        # static: 고정
        self.embedding_static = nn.Embedding(vocab_size, word_dimension, padding_idx=0)
        self.embedding_static.weight.copy_(torch.tensor(word_embedding_numpy.astype(np.float32)))
        self.embedding_static.weight.requires_grad = False

        # non-static: 학습 가능
        self.embedding_non_static = nn.Embedding(vocab_size, word_dimension, padding_idx=0)
        self.embedding_non_static.weight.copy_(torch.tensor(word_embedding_numpy.astype(np.float32)))
        self.embedding_non_static.weight.requires_grad = True

        # rand: 무작위 초기화, 학습 가능
        self.embedding_random = nn.Embedding(vocab_size, word_dimension, padding_idx=0)
        nn.init.uniform_(self.embedding_random.weight, -0.25, 0.25)

        # 각 채널마다 독립적인 ConvFeatures
        self.conv_static = ConvFeatures(word_dimension, filter_lengths, filter_counts, dropout_rate)
        self.conv_non_static = ConvFeatures(word_dimension, filter_lengths, filter_counts, dropout_rate)
        self.conv_random = ConvFeatures(word_dimension, filter_lengths, filter_counts, dropout_rate)

        nb_total_filters = sum(filter_counts) * 3
        self.linear = nn.Linear(nb_total_filters, nb_classes)
        nn.init.kaiming_normal_(self.linear.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(self.linear.bias)

    def forward(self, input_x):
        # Embedding lookup
        x_static = self.embedding_static(input_x).unsqueeze(1)        # [batch, 1, seq_len, dim]
        x_non_static = self.embedding_non_static(input_x).unsqueeze(1)
        x_random = self.embedding_random(input_x).unsqueeze(1)

        # Feature extraction from each channel
        f_static = self.conv_static(x_static)
        f_non_static = self.conv_non_static(x_non_static)
        f_random = self.conv_random(x_random)

        # Concatenate all features
        features = torch.cat([f_static, f_non_static, f_random], dim=1)
        logits = self.linear(features)
        return logits
