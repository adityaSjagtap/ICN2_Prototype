import torch
import torch.nn as nn
from transformers import DistilBertModel, DistilBertTokenizer

# Use lighter DistilBERT for CPU
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
bert = DistilBertModel.from_pretrained('distilbert-base-uncased')

class ModeRouter(nn.Module):
    def __init__(self, num_experts=3, lambda_sparsity=0.01, alpha=0.01):
        super().__init__()
        self.W = nn.Parameter(torch.randn(768, num_experts))
        self.b = nn.Parameter(torch.zeros(num_experts))
        self.lambda_sparsity = lambda_sparsity
        self.alpha = alpha

    def forward(self, input_ids, attention_mask):
        outputs = bert(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = outputs.last_hidden_state[:, 0]  # [batch, 768]
        gating_scores = torch.matmul(embeddings, self.W) + self.b
        sparsity_penalty = self.lambda_sparsity * torch.norm(self.W, p=1)
        P = torch.softmax(gating_scores - sparsity_penalty, dim=-1)
        return P

    def loss(self, P, y):
        ce_loss = -torch.mean(torch.sum(y * torch.log(P + 1e-9) + (1 - y) * torch.log(1 - P + 1e-9), dim=-1))
        l2_reg = self.alpha * torch.norm(self.W, p=2) ** 2
        return ce_loss + l2_reg

# Simulate 100 users (reduced scale for CPU)
inputs = ["What’s the time?", "Explain causality", "Solve this math"] * 33
tokenized = tokenizer(inputs, return_tensors="pt", padding=True, truncation=True, max_length=64)
router = ModeRouter(num_experts=3)
P = router(tokenized['input_ids'], tokenized['attention_mask'])

# Mock labels
y = torch.tensor([[1, 0, 0] if "time" in x else [0, 1, 0] if "explain" in x else [0, 0, 1] for x in inputs])
loss = router.loss(P, y)
print(f"Gating Probabilities: {P[:3]}")
print(f"Mode Switch Loss: {loss.item():.4f}")