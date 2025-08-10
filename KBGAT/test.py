import numpy as np
import torch
import queue
from layers import SpGraphAttentionLayer, ConvKB
import torch.nn as nn

W = nn.Parameter(torch.zeros(size=(64, 3 * 128)))
nn.init.xavier_uniform_(W.data, gain=1.414)
print(W)

# attentions = [SpGraphAttentionLayer(64, 3, 3, 45, dropout=0.5, alpha=0.3, concat=True) for _ in range(3)]
# print(attentions)

# q = queue.Queue()
# q.put((2, -1))
# q.put((23, -1))
# print(q.get())
# print(q.get())

# train_triples = [(9,1,2), (8,4,6), (9,1,3)]
# train_adjacency_mat = ([9, 8, 9], [2, 6, 1], [1, 4, 1])
#
# train_data = (train_triples, train_adjacency_mat)
#
# adj_indices = torch.LongTensor(
#             [train_data[1][0], train_data[1][1]])  # rows and columns
# adj_values = torch.LongTensor(train_data[1][2])
#
# train_adj_matrix = (adj_indices, adj_values)
#
# all_tiples = torch.cat([train_adj_matrix[0].transpose(0, 1), train_adj_matrix[1].unsqueeze(1)], dim=1)
#
# for data in all_tiples:
#     print(data)
#     source = data[1].data.item()
#     target = data[0].data.item()
#     value = data[2].data.item()
#     print(source, target, value)
