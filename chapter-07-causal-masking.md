## Chapter 7: Causal Masking (No Cheating!)

Before we dive in, let's decode the title of this chapter word by word:

- **Masking** means **hiding or blocking certain information** so the model can't use it. Think of putting a piece of tape over part of a page — the text is still there, but you can't read it.
- **Causal** means **respecting time order** — cause comes before effect. Yesterday happens before today. In a sentence, earlier words come before later words. "Causal" just means "in the right order."

So **causal masking** = **hiding future words so the model can only look backward in time**. That's the whole idea! Now let's understand WHY we need this and HOW it works.

Causal masking isn't a separate component you bolt onto the transformer — it's a constraint applied directly *inside* the attention mechanism we built in Chapter 6. We teach it right after attention because understanding masking requires understanding attention scores, and because it fundamentally changes how attention behaves: instead of letting every word look at every other word, causal masking ensures each word can only attend to words that came before it (and itself). This single constraint is what turns a generic attention mechanism into the engine behind GPT-style language models — models that are **autoregressive**, meaning they generate text **one word at a time, from left to right**, where each new word depends only on the words that came before it.

> **Wait, what does "autoregressive" mean?** Imagine typing a text message one letter at a time. Each letter you type depends on the letters you've already typed, but you don't know what letters you'll type in the future. That's autoregressive generation — building the output piece by piece, always moving forward, never peeking ahead.

### What You'll Learn

By the end of this chapter, you'll understand:
- **Why** the model needs to be prevented from "cheating" during training
- **How** causal masking creates a pattern where each word can only look at earlier words
- **What** the -∞ (negative infinity) mask value does mathematically (and why that specific value)
- **When** causal masking is applied (training AND inference)

### Building on Previous Chapters

In **Chapter 6**, we learned how attention works — how tokens compute Query, Key, and Value vectors, measure similarity with dot products, apply softmax, and produce weighted combinations. We let every word see every other word so we could focus on the math. Now it's time to add the crucial restriction: in a decoder-only transformer (like GPT), each word should only attend to words at its position or earlier, never to future words.

> **Quick reminder from Chapter 6:**
> - **Attention scores** are numbers that measure "how much should word A pay attention to word B?" Higher scores = more attention. They're calculated by comparing every word against every other word using dot products.
> - **Softmax** is a function that takes any list of numbers and turns them into **probabilities** (positive numbers that add up to 1). Big numbers become big probabilities, small numbers become small probabilities.

This chapter adds a rule to the attention process: "Before you run softmax on those scores, block out the ones that represent peeking at the future."

### Where We Are in the Pipeline

```
Input text: "I love pizza"
    ↓
[Chapter 4] Word Embeddings: Convert words to vectors
    ↓
[Chapter 5] Positional Encoding: Add position information
    ↓
┌──────────────────────────────────────────────┐
│ [Chapter 6] Multi-Head Self-Attention        │
│   ├─ Compute Q, K, V                        │
│   ├─ Score = Q·Kᵀ / √dₖ                    │
│   ├─ [Chapter 7] ← YOU ARE HERE             │
│   │   Apply causal mask (block future)       │
│   ├─ Softmax → attention weights             │
│   └─ Weighted sum of V → output              │
└──────────────────────────────────────────────┘
    ↓
[Chapter 8] Feed-Forward Network: Process information
    ↓
[Chapter 9] Residual Connections & Layer Norm
    ↓
... (more layers)
    ↓
Final prediction
```

---

### The Cheating Problem

**Imagine taking a multiple-choice test** where all the answers are printed at the bottom of the page:

```
Question 1: What is 2 + 2?
Question 2: What is the capital of France?
Question 3: What is H₂O?

Answers: 4, Paris, Water
```

**If you can see all the answers while answering Question 1**, you're not really learning! You're just copying!

**The same problem happens during transformer training:**

During training, the model sees the entire sentence at once:
```
Input: "I love pizza"
```

When the model is trying to predict the word after "love", it can SEE "pizza" right there in the input! This is cheating! The model could learn to just copy the next word instead of truly understanding language patterns.

**In real life (after training), the model WON'T have access to future words:**
```
User types: "I love"
Model must predict: "???" (doesn't know what comes next!)
```

**So during training, we must simulate this constraint!** The model should only use words it has already "seen" to predict the next word — just like how it will work in real usage.

### Real-World Analogy: The Mystery Novel

**Imagine reading a mystery novel:**

- Page 1: "Detective Smith investigated the crime scene"
- Page 2: "She found a suspicious footprint"
- Page 3: "The butler did it!"

**As you read page 1:** You can only use information from page 1 to predict what happens on page 2. You CAN'T flip ahead and see page 3!

**As you read page 2:** Now you can use pages 1 AND 2 to predict page 3, but still can't peek at page 3!

**This is exactly what causal masking enforces:** Each word can only "see" (attend to) words that came before it, never words that come after!

It's like putting your hand over the right side of the page so you can't accidentally read ahead. You slide your hand to the right one word at a time, revealing more and more of the sentence — but never jumping ahead.

---

### The Mask Solution

OK, so we need to block the model from seeing future words. But HOW do we actually do this?

The answer: we modify the **attention scores** (the raw similarity numbers from Chapter 6, calculated as $QK^T / \sqrt{d_k}$) by adding a special pattern of numbers called a **mask** — a grid that says "this connection is allowed" or "this connection is blocked."

Let's walk through it step by step with our "I love pizza" example.

#### Step 1: Start with the Raw Attention Scores

These are the scores computed in Chapter 6. Each number tells us how much one word wants to pay attention to another word. Here's what they might look like for "I love pizza":

```
         I    love  pizza       ← words being looked AT
I     [-0.02, -0.01, 0.16]     ← "I" looking at each word
love  [ 0.08,  0.12, 0.23]     ← "love" looking at each word
pizza [ 0.15,  0.19, 0.31]     ← "pizza" looking at each word
```

**Read it like this:** The number in row "love", column "pizza" is 0.23. That means "love" has a fairly high interest in paying attention to "pizza."

**The problem?** "I" has a score of 0.16 for "pizza" — but "I" is the FIRST word! It shouldn't be able to see "pizza" (the THIRD word) at all! That's peeking into the future!

#### Step 2: Create the Causal Mask

We need a mask — a grid of the same size — that blocks future words. The mask uses just two values:

- **0** for "allowed" (this word IS allowed to look at that word)
- **-∞** for "blocked" (this word is NOT allowed to look at that word)

> **Wait, what does -∞ mean?** The symbol -∞ means "negative infinity" — a number so incredibly small (so far below zero) that it's beyond any real number. We'll explain exactly WHY we use this extreme value in the next section. For now, just think of it as a giant "BLOCKED" stamp.

Here's the rule: **word at position X can only look at words at positions 0, 1, 2, ... up to X**. In other words, each word can look at itself and everything before it, but NOTHING after it.

For "I love pizza" (3 words at positions 0, 1, 2):

```
             I(pos 0)  love(pos 1)  pizza(pos 2)
I (pos 0)   [  0,        -∞,          -∞  ]   ← "I" can only see itself
love (pos 1)[  0,         0,          -∞  ]   ← "love" can see "I" and itself
pizza (pos 2)[ 0,         0,           0  ]   ← "pizza" can see everything
```

**Understanding each row:**
- **Row "I":** "I" is the first word (position 0). It can only look at position 0 (itself). Positions 1 and 2 are in the future → blocked with -∞!
- **Row "love":** "love" is at position 1. It can look at positions 0 and 1 ("I" and "love"). Position 2 is in the future → blocked with -∞!
- **Row "pizza":** "pizza" is the last word (position 2). It can look at positions 0, 1, AND 2 ("I", "love", and "pizza"). Nothing is blocked!

> **Wait, what does that mean?** Look at the pattern of 0s. They form a triangle in the lower-left corner! The top-right corner is all -∞. This triangle pattern is called a **lower-triangular matrix** — "lower" because the allowed values fill the lower-left triangle, and "triangular" because... well, it's shaped like a triangle:
>
> ```
> ✅ ❌ ❌
> ✅ ✅ ❌
> ✅ ✅ ✅
> ```
>
> The ✅ squares are the allowed connections (0 in the mask). The ❌ squares are the blocked connections (-∞ in the mask). See the triangle shape?

#### Step 3: Apply the Mask (Just Addition!)

Applying the mask is surprisingly simple: we just ADD the mask to the attention scores, number by number.

**Plain-English explanation:** For allowed connections, we add 0 (which changes nothing). For blocked connections, we add -∞ (which makes the score -∞, no matter what it was before).

```
Attention scores     +     Mask          =    Masked scores

[-0.02, -0.01, 0.16]   [ 0, -∞, -∞]      [-0.02,  -∞,    -∞  ]
[ 0.08,  0.12, 0.23] + [ 0,  0, -∞]  =   [ 0.08, 0.12,   -∞  ]
[ 0.15,  0.19, 0.31]   [ 0,  0,  0]      [ 0.15, 0.19,  0.31 ]
```

**What happened?**
- -0.02 + 0 = -0.02 (unchanged — "I" looking at "I" is allowed!)
- -0.01 + (-∞) = -∞ (obliterated — "I" looking at "love" is blocked!)
- 0.16 + (-∞) = -∞ (obliterated — "I" looking at "pizza" is blocked!)
- And so on for every cell...

The future-peeking connections are now -∞. The legitimate connections are unchanged.

#### Step 4: Apply Softmax (The Magic Moment)

Now comes the key step. We apply **softmax** (which turns numbers into probabilities) to each row of the masked scores. Remember from Chapter 6: softmax uses the exponential function $e^x$ to convert scores into probabilities.

**What softmax does to each row:**

For **"I"** (row 1): scores are [-0.02, -∞, -∞]

The softmax formula divides each $e^{\text{score}}$ by the sum of all $e^{\text{score}}$ values in the row:

```
e^(-0.02) = 0.980   ← "I" attending to "I"
e^(-∞)    = 0       ← "I" attending to "love" → GONE!
e^(-∞)    = 0       ← "I" attending to "pizza" → GONE!

Sum = 0.980 + 0 + 0 = 0.980

Probabilities:
  "I" → "I":     0.980 / 0.980 = 1.000 (100%)
  "I" → "love":  0     / 0.980 = 0.000 (0%)
  "I" → "pizza": 0     / 0.980 = 0.000 (0%)
```

"I" puts 100% of its attention on itself. It can't see anything else!

For **"love"** (row 2): scores are [0.08, 0.12, -∞]

```
e^(0.08) = 1.083   ← "love" attending to "I"
e^(0.12) = 1.128   ← "love" attending to "love"
e^(-∞)   = 0       ← "love" attending to "pizza" → GONE!

Sum = 1.083 + 1.128 + 0 = 2.211

Probabilities:
  "love" → "I":     1.083 / 2.211 = 0.490 (49.0%)
  "love" → "love":  1.128 / 2.211 = 0.510 (51.0%)
  "love" → "pizza": 0     / 2.211 = 0.000 (0.0%)
```

"love" splits its attention between "I" (49%) and itself (51%). It has NO attention on "pizza" — perfectly blocked!

For **"pizza"** (row 3): scores are [0.15, 0.19, 0.31]

```
e^(0.15) = 1.162   ← "pizza" attending to "I"
e^(0.19) = 1.209   ← "pizza" attending to "love"
e^(0.31) = 1.363   ← "pizza" attending to "pizza"

Sum = 1.162 + 1.209 + 1.363 = 3.734

Probabilities:
  "pizza" → "I":     1.162 / 3.734 = 0.311 (31.1%)
  "pizza" → "love":  1.209 / 3.734 = 0.324 (32.4%)
  "pizza" → "pizza": 1.363 / 3.734 = 0.365 (36.5%)
```

"pizza" is the last word, so it can see EVERYTHING. No masking needed! It spreads its attention across all three words.

#### The Complete Before → After Summary

Let's line everything up to see the full transformation:

**BEFORE masking (raw attention scores from Chapter 6):**
```
         I      love   pizza
I     [-0.02, -0.01,  0.16]
love  [ 0.08,  0.12,  0.23]
pizza [ 0.15,  0.19,  0.31]
```

**AFTER masking (future connections set to -∞):**
```
         I      love   pizza
I     [-0.02,   -∞,    -∞ ]
love  [ 0.08,  0.12,   -∞ ]
pizza [ 0.15,  0.19,  0.31]
```

**AFTER softmax (final attention weights — probabilities that sum to 1 per row):**
```
            I      love   pizza
I     [1.000,  0.000,  0.000]    ← "I" only sees itself
love  [0.490,  0.510,  0.000]    ← "love" sees "I" and itself
pizza [0.311,  0.324,  0.365]    ← "pizza" sees everything
```

See the pattern? The zeros form a triangle in the upper right — those are the blocked future connections! Each row's probabilities add up to 1.0, but the probability is split ONLY among the allowed (non-future) words.

---

### Why -∞ Specifically? (The Math Behind the Magic)

**You might wonder:** Why use -∞ as the mask value? Why not just use 0 or -1000?

**The answer:** Because of what happens inside the softmax function!

Softmax converts scores to probabilities using the exponential function $e^x$ (e raised to the power of x). In plain English, softmax says: "Take each score, compute $e$ to the power of that score, then divide by the total so everything adds up to 1."

The formula looks like this:

$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

**In plain English:** "The probability for item $i$ equals $e$ raised to item $i$'s score, divided by the sum of $e$ raised to EVERY item's score."

**Key mathematical fact:**
$$e^{-\infty} = 0$$

This is the crucial property! When we raise $e$ to negative infinity, we get EXACTLY zero. Let's compare different mask values to see why this matters:

**Mask value = 0:**
$$e^{0} = 1 \quad \text{← This equals 1, not 0! The blocked word still gets attention! BAD!}$$

**Mask value = -100:**
$$e^{-100} \approx 0.0000000000000000000000000000000000000000000037$$
This is incredibly tiny... but not exactly zero. Close, but not perfect.

**Mask value = -∞:**
$$e^{-\infty} = 0 \quad \text{← EXACTLY zero! Perfectly blocked!}$$

> **Wait, what does that mean?** Using -∞ guarantees that blocked words get EXACTLY 0% attention — not 0.0001%, not 0.00000001%, but truly 0%. This matters because over thousands of training steps, even tiny leaks could add up. -∞ gives us a mathematically perfect seal.

**Why -∞ is the right choice:**
1. **Mathematically exact:** $e^{-\infty} = 0$ (not approximately zero, but EXACTLY zero)
2. **No leakage:** Future tokens get ZERO attention weight — not a tiny fraction, but truly zero
3. **Clean probabilities:** Softmax normalizes over remaining (non-masked) positions only
4. **Numerically stable:** Modern deep learning libraries like PyTorch handle -∞ correctly in softmax

---

### Implementation

Now let's see how to build this in code. We'll use PyTorch, a popular library for building neural networks.

**In PyTorch:**
```python
import torch

# Create causal mask (lower triangular)
# seq_len = 3 for "I love pizza"
seq_len = 3
mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)

# Result:
# tensor([[ 0., -inf, -inf],
#         [ 0.,  0., -inf],
#         [ 0.,  0.,  0.]])

# Apply before softmax:
scores = scores + mask  # Add mask to attention scores
attention_weights = torch.softmax(scores, dim=-1)  # Then softmax
```

Let's break this down piece by piece.

**What `torch.triu` does:**

The function name `triu` stands for **"triangular upper."** It takes a grid of numbers and keeps only the **upper triangle** (everything above and including the main diagonal), setting everything below to zero.

But wait — we want to BLOCK the upper triangle, not keep it! Here's the trick: we start with a grid full of -∞ values, then use `torch.triu` with `diagonal=1` to keep -∞ only in the upper triangle (above the main diagonal), while everything else becomes 0.

> **Wait, what does that mean?** Think of it this way:
> - We create a 3×3 grid filled entirely with -∞
> - `torch.triu(..., diagonal=1)` says: "Keep the -∞ values only in positions ABOVE the main diagonal. Replace everything else with 0."
> - The main diagonal goes from top-left to bottom-right. `diagonal=1` means "start one step above the main diagonal."
> - Result: 0 where attention is allowed (lower triangle + diagonal), -∞ where it's blocked (upper triangle)

**Why addition?** We ADD the mask to scores because:
- Allowed positions: score + 0 = score (no change — the original score passes through)
- Blocked positions: score + (-∞) = -∞ (obliterated — no matter what the original score was)

It's that simple!

---

### When Is Causal Masking Used?

| Phase | Causal Mask? | Why? |
|-------|--------------|------|
| **Training** | YES | Prevent model from cheating by seeing future words |
| **Inference** | YES | Consistent with training (though less critical since we generate one token at a time) |
| **Encoder models (like BERT)** | NO | Encoders DO allow looking at future words (bidirectional attention) |
| **Decoder models (like GPT)** | YES | Decoders are autoregressive (generate left-to-right), must be causal |

> **Wait, what does that mean?** There are two main types of transformer models. **Encoder** models (like BERT) are designed for understanding — they read the WHOLE sentence at once, so they don't need masking. **Decoder** models (like GPT) are designed for generating — they produce text one word at a time, left to right, so they MUST use causal masking. We're building a decoder-only transformer, so we ALWAYS use causal masking!

---

### Chapter Summary

**Key Concepts:**
- **Causal masking** = hiding future words so the model can only look backward. It prevents the model from "cheating" by seeing future words during training
- **Lower triangular pattern:** The mask forms a triangle shape where each position can only attend to itself and previous positions (✅ in the lower-left, ❌ in the upper-right)
- **-∞ mask value:** We use negative infinity because $e^{-\infty} = 0$, giving EXACTLY zero attention weight to future tokens — a perfect block with no leakage
- **Applied before softmax:** The mask is added to attention scores, then softmax converts them to probabilities (the -∞ positions become 0% probability)
- **Used in training AND inference:** Maintains consistency between how the model is trained and how it generates text
- **Not a separate layer:** Causal masking is a constraint applied *inside* the attention mechanism from Chapter 6

**Remember:**
- It's like taking a test where you can only see questions you've already answered — you can't peek ahead
- Imagine reading a mystery novel — you shouldn't know the ending while reading chapter 1
- The mask is like putting your hand over the right side of the page, sliding it to reveal one word at a time
- -∞ is not arbitrary — it's mathematically precise ($e^{-\infty} = 0$)
- This makes the model learn true language patterns, not memorization tricks

### What's Next?

Now that we understand attention (Chapter 6) and its causal constraint (this chapter), we have the complete picture of how words communicate. But communication alone isn't enough — each word also needs to *process* the information it gathered. In **Chapter 8: Feed-Forward Network**, we'll learn how each word independently thinks about the context it collected, transforming raw gathered information into deeper understanding through a simple but powerful expand-and-contract architecture.

---

**Course navigation:** [Previous: Chapter 6 - Multi-Head Self-Attention](chapter-06-multi-head-self-attention.md) | [Next: Chapter 8 - Feed-Forward Network](chapter-08-feed-forward-network.md)
