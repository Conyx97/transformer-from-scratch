import torch
import torch.nn as nn
import torch.nn.functional as F


text = "a quick brown fox jumps over a lazy dog"

print(len(text))

unique_char = sorted(list(set(text)))
print(unique_char)

# Vocab Size
vocab_size = len(unique_char)
print(vocab_size)

# ====================================================================
# STRING TO INTEGER
# ====================================================================

stoi = {}
for i, ch in enumerate(unique_char):
    stoi[ch] = i

# ====================================================================
# INTEGER TO STRING
# ====================================================================

itos = {}
for i, ch in enumerate(unique_char):
    itos[i] = ch


user_input = "i love deep learning"

# ====================================================================
# ENCODE
# ====================================================================

def encode_func(data):
    encode = []
    for ch in data:
        if ch not in stoi:
           raise ValueError(f"{ch} not in the vocab")
        encode.append(stoi[ch])
    return encode

encoded_valued = encode_func(user_input)
print(encoded_valued)

# ====================================================================
# DECODE
# ====================================================================

def decode_func(data):
    decode = []

    for token_ids in data:
        decode.append(itos[int(token_ids)])
    return "".join(decode)

# ====================================================================
# TENSOR
# ====================================================================

data = torch.tensor(encoded_valued, dtype= torch.long)
print(data)


# ====================================================================
# HYPERPARAMTER
# ====================================================================

block_size = 4          # Tokens in each sequence
batch_size = 4          # Sequences in one batch
n_emb = 4               # Embedding features per token
epochs = 1000           # Training steps
learning_rate = 0.001
num_heads = 2
head_size =  n_emb // num_heads   

def batch_func():
    x_list = []
    y_list = []

    for i in range(batch_size):
        # Input tokens
        x = data[ i : block_size + i]
        # Target tokens shifted by one position
        y = data[i + 1 : i + block_size + 1]

        x_list.append(x)
        y_list.append(y)

    # Combine sequences into 2D tensors
    x_batch = torch.stack(x_list)
    y_batch = torch.stack(y_list)

    return x_batch, y_batch

x_batch, y_batch = batch_func()
print(x_batch.shape)


# ========= Embedding =============

class Emb_Object(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_emb_table = nn.Embedding(vocab_size, n_emb)
        self.position_emb_table = nn.Embedding(block_size, n_emb)

    def forward(self, x_data):
        B, T = x_data.shape

        token_emb = self.token_emb_table(x_data)
        position = torch.arange(T, device=x_data.device)
        position_emb = self.position_emb_table(position)

        combined_emb = token_emb + position_emb

        return combined_emb

# ===== SINGLE HEAD ATTENTION =============

class single_attention_head(nn.Module):
    def __init__(self):
        super().__init__()

        self.Query = nn.Linear(n_emb, head_size, bias = False)
        self.Key = nn.Linear(n_emb, head_size, bias = False)
        self.Value = nn.Linear(n_emb, head_size, bias = False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x_data):

        B, T, C = x_data.shape

        Q = self.Query(x_data)
        K = self.Key(x_data)
        V = self.Value(x_data)

        wei = Q @ K.transpose(-2, -1)

        score = wei * (head_size ** -0.5)

        mask_score = score.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        apply_softmax = F.softmax(mask_score, dim = -1)

        Att_Output = apply_softmax @ V

        return Att_Output

# ====== MULTI HEAD ATTENTION =============

class multi_head_attention(nn.Module):
    def __init__(self):
        super().__init__()

        self.head1 = single_attention_head()
        self.head2 = single_attention_head()

        self.projection = nn.Linear(2 * head_size, n_emb)

    def forward(self, x_data):

        output1 = self.head1(x_data)
        output2 = self.head2(x_data)

        combined = torch.cat(
            [output1, output2],
            dim=-1
        )

        output = self.projection(combined)

        return output


# ===== Residual and Norm Layer 1 =============

class lnl1_class(nn.Module):
    def __init__(self):
        super().__init__()

        self.lnl1 = nn.LayerNorm(n_emb)

    def forward(self, output, call_emb_model):

        norm1 = self.lnl1(output + call_emb_model)

        return norm1


# ===== Feed Forward Network =============

class ffn_class(nn.Module):
    def __init__(self):
        super().__init__()

        self.fnn = nn.Sequential(
            nn.Linear(n_emb, 4 * n_emb),
            nn.ReLU(),
            nn.Linear(4 * n_emb, n_emb)
        )

    def forward(self, x_batch):

        ffn = self.fnn(x_batch)

        return ffn


# ========== Residual and Norm Layer 2 ======================

class lnl2_class(nn.Module):
    def __init__(self):
        super().__init__()

        self.lnl2 = nn.LayerNorm(n_emb)

    def forward(self, call_lnl1_model , call_ffn_object):
        lnl2 = self.lnl2(call_lnl1_model + call_ffn_object) 

        return lnl2


# ========== Language Model Head ======================
class lm_head_class(nn.Module):
    def __init__(self):
        super().__init__()

        self.lm_head = nn.Linear(n_emb, vocab_size)

    def forward(self, x_data):
        logits = self.lm_head(x_data)

        return logits

# ============== MiniGPT =======================
class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = Emb_Object()
        self.attention = multi_head_attention()
        self.norm1 = lnl1_class()
        self.ffn = ffn_class()
        self.norm2 = lnl2_class()
        self.lm_head = lm_head_class()

    def forward(self, x_batch):

        # 1. Token + Position Embeddings
        embeddings = self.embedding(x_batch)

        # 2. Multi-Head Attention
        attention_output = self.attention(embeddings)

        # 3. Residual + LayerNorm 1
        norm1_output = self.norm1(
            attention_output,
            embeddings
        )

        # 4. Feed Forward Network
        ffn_output = self.ffn(norm1_output)

        # 5. Residual + LayerNorm 2
        norm2_output = self.norm2(
            norm1_output,
            ffn_output
        )

        # 6. Language Model Head
        logits = self.lm_head(norm2_output)

        return logits

model = TinyGPT()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# INSIDE LOOP — Calculate every step
for step in range(epochs):

    logits = model(x_batch)  # Fresh prediction

    B, T, C = logits.shape

    loss = F.cross_entropy(
        logits.reshape(B * T, C),
        y_batch.reshape(B * T)
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step}: Loss = {loss.item():.4f}")


# PREDICTION VS TARGET

model.eval()
print(model.eval())

with torch.no_grad():
    print("x_batch", x_batch)
    print("y_batch", y_batch)

    # Predict using trained model
    logits = model(x_batch)

    # Select the highest-scoring character ID
    predicted_ids = torch.argmax(logits, dim=-1)

# Display first 3 sequences
for i in range(3):

    input_text = decode_func(x_batch[i])
    target_text = decode_func(y_batch[i])
    predicted_text = decode_func(predicted_ids[i])

    print(f"\n========== SAMPLE {i + 1} ==========")
    print("INPUT:     ", repr(input_text))
    print("TARGET:    ", repr(target_text))
    print("PREDICTION:", repr(predicted_text))

    # Calculate accuracy for this sequence
    correct = (predicted_ids[i] == y_batch[i]).sum().item()

    accuracy = correct / block_size * 100

    print(f"ACCURACY: {accuracy:.2f}%")