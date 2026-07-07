import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence, pad_packed_sequence
import numpy as np

class EncoderLSTM_Att(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden_size, word_embedding_numpy=None):
        super(EncoderLSTM_Att, self).__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.lstm = nn.LSTM(embedding_size, hidden_size)

        self.embedding.weight.detach().copy_(torch.tensor(word_embedding_numpy.astype(np.float32)))

    def forward(self, input, length):
        embedded = self.embedding(input) # 단어 index를 통해 word embedding matrix에서 vector look up
        output = embedded
        output = pack_padded_sequence(output, lengths=torch.tensor(length), batch_first=True, enforce_sorted=False)
        output, (hidden, cell) = self.lstm(output)
        output = pad_packed_sequence(output)[0]  # pack_padded_sequence를 tuple 형태로 변환 [length, batch_size, hidden_size]
        hidden = hidden.permute((1, 0, 2))  # [batch_size, layer * direction, hidden_size]
        hidden = hidden.reshape(hidden.shape[0], -1)  # [batch_size, hidden_size * layer * direction]
        return output, hidden, cell

class DecoderLSTM_Att(nn.Module):
    def __init__(self, embedding_size, hidden_size, output_size):
        super(DecoderLSTM_Att, self).__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(output_size, embedding_size)
        self.lstm = nn.LSTM(embedding_size, hidden_size)
        self.softmax = nn.Softmax(dim=1)
        self.att_combine = nn.Linear(hidden_size * 2, hidden_size)
        self.out = nn.Linear(hidden_size, output_size)
        self.softmax_final = nn.LogSoftmax(dim=1)

    def forward(self, enc_output, input, hidden, cell):
        embed = self.embedding(input)

        output, (hidden, cell) = self.lstm(embed.unsqueeze(0), (hidden, cell))

        enc_output = enc_output.permute((1, 0, 2)) # encoder의 각 단어별 state
        # embed : [batch_size, embedding_size]
        # hidden : [1, batch_size, hidden_size]
        # enc_output : [batch_size, length, hidden_size]
        att_score = torch.bmm(enc_output, hidden.permute((1,2,0))) #hidden을 내적해줌. [batch,length,1]
        X1 = self.softmax(att_score)
        # bmm : batch-wise matrix multiplication
        # [batch_size, length, 1]
        att_dist = X1 #att score에 다가 softmax 넣은 것
        # [batch_size, length, 1]
        att_output = enc_output * att_dist  # broadcasting!! 실수 배 한게 att_output이 됨
        # att_output : [batch_size, length, hidden_size]
        att_output = torch.sum(att_output, dim=1).unsqueeze(0)  # [1, batch_size, hidden_size] / weight sum을 다 더한 것

        hidden = torch.cat((hidden, att_output), dim=-1)  # [1, batch_size, hidden_size*2]
        #torchcat해서 2000차원을 1000차원으로 만들어줌(Q2)
        X2= self.att_combine(hidden)
        hidden = X2  # [1, batch_size, hidden_size]

        # hidden : [1, batch_size, hidden_size]
        X3= self.out
        output = self.softmax_final(X3(hidden[0])) #1000차원으로 만들고 output layer를 붙여서 줌(Q3) 30004개의 vocab으로 바꿔줌
        #softmax 하면 각 단어에 대한 확률값 나옴
        return output, hidden, cell
