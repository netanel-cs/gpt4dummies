## Chapter 14: Inference (Using the Trained Model)

### Purpose

You've spent the last several chapters building a transformer and training it. But building and training a model is like building a car and filling it with gas — at some point, you actually want to **drive** it.

This chapter is about **driving the car**. The technical word for this is **inference** — which simply means **using the trained model to make predictions**. This is the "using" phase, not the "learning" phase. When you type something into ChatGPT and it responds, that's inference happening.

We'll also reveal the single most important trick that makes text generation fast enough to actually use in real time: **KV caching**. Without this trick, ChatGPT would be 50–100× slower. Yes, really.

### What You'll Learn

By the end of this chapter, you'll understand:
- What **inference** means (using a trained model to generate text — the "driving" phase)
- How the model generates text **one word at a time**, where each new word depends on all the previous words (this is called **autoregressive generation**)
- The **token generation loop**: the process of predicting one word, adding it to the input, and repeating
- **KV caching**: the critical trick that avoids doing the same work over and over, making generation 50–100× faster
- Why there's a limit to how much text the model can "see" at once (the **context window**)

### Building on Previous Chapters

In **Chapter 13**, we trained the model by adjusting its weights to minimize loss. After training, we have a model with good weights that make accurate predictions.

Now we'll **use** this trained model to generate text — the process called **inference** (remember: just a fancy word for "using the model to make predictions").

### Where We Are in the Pipeline

```
[Chapters 6-12: Built the architecture]
            ↓
[Chapter 13: Trained the model (learned good weights)]
            ↓
[THIS CHAPTER: Use the trained model for generation]
            ↓
    User types: "I love"
            ↓
    Model predicts: "pizza"
            ↓
    User sees: "I love pizza"
```

**Key difference from training:**

| During Training | During Inference (Using It) |
|---|---|
| Update weights (the model is learning) | Frozen weights (the model is done learning) |
| Compute gradients (to know how to improve) | No gradients (no need to improve) |
| Dropout ON (prevents memorization) | Dropout OFF (we want the best predictions now) |
| See full sentences at once | Generate one word at a time |

> **Wait, what does "frozen weights" mean?** During training, the model's internal numbers (weights) changed constantly as it learned. During inference, those numbers are locked in — frozen. The model uses what it learned, but doesn't learn anything new. It's like the difference between a student studying for an exam (training) and a student taking the exam (inference).

---

### The Story-Writing Process (How Text Generation Works)

Let's start with something you already understand: how YOU would write a story, one word at a time.

**Imagine you're writing a story, one word at a time:**

You start with: "I love"

**Step 1: Think about what word comes next**
- You consider all possible words: "pizza", "you", "cats", "swimming", etc.
- Based on context, "pizza" seems most natural
- You write: "pizza"

**Step 2: Now you have more context**: "I love pizza"
- You think: What comes after "I love pizza"?
- Could be "and", "because", "every", ".", etc.
- You choose: "and"

**Step 3: Even more context**: "I love pizza and"
- What comes next? "pasta", "ice cream", "cheese", etc.
- You choose: "ice cream"

**Each word you write gives you MORE context for the next word!**

This is exactly what the model does, and it has a name: **autoregressive generation**. Let's break that term down:
- **Auto** = by itself (the model does it on its own)
- **Regressive** = looking back (each prediction looks back at everything before it)
- Put together: **generating text one word at a time, where each new word depends on all the previous words**

> **Wait, what does "autoregressive" mean?** Think of it like a chain of dominoes. Each domino (word) can only fall after the one before it falls. The model can't skip ahead — it must generate word 4 before it can even think about word 5, because word 5 might depend on what word 4 was.

**The model does EXACTLY what you did above:**
1. Start with: "I love"
2. Predict: "pizza" → Add it to the sequence
3. Now have: "I love pizza"
4. Predict: "and" → Add it
5. Now have: "I love pizza and"
6. Predict: "ice cream" → Add it
7. Continue until done...

**Like building with blocks:** Each block you place provides support for the next block. The structure grows one piece at a time!

---

### The Token Generation Loop (Step by Step)

The **token generation loop** is the process of predicting one word, adding it to the input, and repeating. Let's walk through it in detail.

**The text you give to the model as input is called the prompt.** In this example, our prompt is: "I love"

**Goal:** Generate 5 more words after the prompt.

---

**Iteration 1:**

Prompt tokens: [123, 567] ("I love")

```
Step 1: Tokenize → [123, 567]
Step 2: Embedding + Positional Encoding
Step 3: Pass through all transformer blocks
Step 4: Output layer → 50,000 logits (one score per word in vocabulary)
Step 5: Softmax → probabilities (scores converted to percentages)
```

Top predictions:
```
"pizza":  34.5%
"you":    22.1%
"coding": 18.3%
"the":    12.7%
```

The model picks: **"pizza"** (token 999)

**Current sequence:** "I love pizza"

---

**Iteration 2:**

Input tokens: [123, 567, 999] ("I love pizza")

**Key point:** We process ALL three tokens through the transformer. The model looks at "I", "love", and "pizza" together to predict what comes after "pizza".

Top predictions:
```
"and":     28.9%
"with":    19.4%
".":       15.7%
"because": 12.3%
```

The model picks: **"and"** (token 2234)

**Current sequence:** "I love pizza and"

---

**Iteration 3:**

Input tokens: [123, 567, 999, 2234] ("I love pizza and")

**Notice:** The input keeps getting longer! Each iteration adds one more token.

Top predictions:
```
"pasta":   31.2%
"ice":     18.5%
"burgers": 16.8%
```

The model picks: **"pasta"** (token 3567)

**Current sequence:** "I love pizza and pasta"

---

**Pattern recognition:** Notice how predictions make sense:
- After "pizza and", food words like "pasta" and "burgers" have high probability
- The model learned from training data that these words often appear together!

The loop continues until:
- Maximum length reached (e.g., 50 tokens)
- An end-of-sequence token is generated (the model's way of saying "I'm done")
- Or we just stop it

**Final output:** "I love pizza and pasta very much."

---

### The Massive Problem with This Approach

Did you notice something wasteful in the loop above?

- **Iteration 1:** We processed **"I"** and **"love"** (2 tokens)
- **Iteration 2:** We processed **"I"**, **"love"**, AND **"pizza"** (3 tokens — but we already processed "I" and "love"!)
- **Iteration 3:** We processed **"I"**, **"love"**, **"pizza"**, AND **"and"** (4 tokens — but we already processed the first 3!)

**We keep re-doing work we've already done!**

This is like a student who, every time they need to answer a new question, **re-reads the entire textbook from page 1** instead of checking their notes.

By iteration 100, we'd be processing 100+ tokens just to predict ONE new word — even though we already did all that work for the first 99 tokens!

> **Wait, how bad is this really?** Let's count the total work. To generate 100 words, we'd process: 2 + 3 + 4 + 5 + ... + 101 = **5,150 token computations.** But most of that is redundant! We really only need to do fresh work for each new token.

This is where our hero enters the story...

---

### KV Cache: The Trick That Makes Everything Fast

#### First, Let's Understand What K and V Are

Remember from the attention chapters: every token computes three things:
- **Q (Query):** "What information am I looking for?"
- **K (Key):** "What information do I contain?"
- **V (Value):** "Here's my actual information"

When the model predicts the next word, the **new** token's Query asks: "What do I need to know?" And it checks the Keys and Values of **all previous tokens** to get the answer.

Here's the critical insight: **the Keys and Values for previous tokens never change.** The Key for "I" is the same whether we're predicting word 3, word 50, or word 1000. So why do we keep recomputing them?

#### The Solution: Save Your Notes!

The **KV cache** (Key-Value cache) saves the Key and Value computations from previous words so we don't repeat work. A "cache" is just a storage space for things you've already computed and want to reuse.

**Analogy:** Imagine you're a student studying a textbook:
- **Without KV cache:** Every time you need to answer a new question, you re-read the **entire textbook** from page 1. Every. Single. Time.
- **With KV cache:** You write notes (sticky notes, highlights, summaries) as you read. When a new question comes up, you just **check your notes** for the old material and only **read the new page**.

The "notes" are the cached Keys and Values. The "new page" is the new token.

> **Wait, why do we cache K and V but NOT Q?** Great question! During generation, we only care about the **newest** token's Query — "What does THIS new word need to know?" We don't need old Queries because we've already used them. But we DO need old Keys and Values because the new word needs to compare itself against ALL previous words. The old Keys say "here's what info each previous word contains" and the old Values say "here's the actual info." Those never change, so we save them.

---

### Step-by-Step: How KV Cache Works

Let's walk through the complete process with our example: generating text from the prompt **"I love pizza"**.

#### The Prefill Phase (Processing the Prompt)

The **prefill phase** is when we process the initial prompt all at once. Since we have the full prompt upfront, we can process all its tokens in parallel (at the same time) — no need to go one by one.

**Step 1 — Process the entire prompt: "I love pizza" (3 tokens)**

```
Process "I"     → compute Q₁, K₁, V₁
Process "love"  → compute Q₂, K₂, V₂
Process "pizza" → compute Q₃, K₃, V₃

Run attention with all 3 tokens
Predict next word → "is"

💾 Save to cache: K₁, V₁, K₂, V₂, K₃, V₃
```

Work done: **3 tokens processed.** Cache now holds K,V for all 3 prompt tokens.

---

#### The Decode Phase (Generating New Words)

The **decode phase** is when we generate new words one at a time. This is where the KV cache really shines.

**Step 2 — Generate the first new word: "is"**

```
Load from cache: K₁, V₁, K₂, V₂, K₃, V₃  ← INSTANT! Already saved!
Process ONLY "is" → compute Q₄, K₄, V₄

Run attention: Q₄ attends to K₁, K₂, K₃, K₄
               (new word checks against all previous words)
Predict next word → "delicious"

💾 Add to cache: K₄, V₄
```

Work done: **1 new token processed** (not 4!). Cache now holds K,V for 4 tokens.

---

**Step 3 — Generate the next word: "delicious"**

```
Load from cache: K₁, V₁, K₂, V₂, K₃, V₃, K₄, V₄  ← INSTANT!
Process ONLY "delicious" → compute Q₅, K₅, V₅

Run attention: Q₅ attends to K₁, K₂, K₃, K₄, K₅
Predict next word → "!"

💾 Add to cache: K₅, V₅
```

Work done: **1 new token processed** (not 5!). Cache now holds K,V for 5 tokens.

---

**Step 4 — Generate: "!"**

```
Load from cache: K₁ through K₅, V₁ through V₅  ← INSTANT!
Process ONLY "!" → compute Q₆, K₆, V₆

Run attention: Q₆ attends to K₁ through K₆
Stop (end of sequence)
```

Work done: **1 new token processed** (not 6!).

**Final output: "I love pizza is delicious!"**

---

### Comparison Table: Without KV Cache vs. With KV Cache

Here's exactly how much work is saved at each step:

| Step | What we're predicting | Without KV Cache (naive) | With KV Cache (smart) | Work saved |
|------|----------------------|--------------------------|----------------------|------------|
| 1 | Process prompt "I love pizza" | Process 3 tokens: compute Q,K,V for "I", "love", "pizza" | Process 3 tokens: compute Q,K,V for "I", "love", "pizza" + save K,V to cache | Same (no savings on first step) |
| 2 | Predict after "pizza" → "is" | Reprocess ALL 4 tokens from scratch: "I", "love", "pizza", "is" | Process ONLY 1 new token: "is" (reuse cached K,V for first 3) | **75% less work** (1 vs 4) |
| 3 | Predict after "is" → "delicious" | Reprocess ALL 5 tokens from scratch: "I", "love", "pizza", "is", "delicious" | Process ONLY 1 new token: "delicious" (reuse cached K,V for first 4) | **80% less work** (1 vs 5) |
| 4 | Predict after "delicious" → "!" | Reprocess ALL 6 tokens from scratch: everything again | Process ONLY 1 new token: "!" (reuse cached K,V for first 5) | **83% less work** (1 vs 6) |
| **Total** | | **3 + 4 + 5 + 6 = 18 token computations** | **3 + 1 + 1 + 1 = 6 token computations** | **67% less total work** |

And this gets **dramatically better** the more tokens you generate:

| Generating this many tokens | Without KV Cache (total work) | With KV Cache (total work) | Speedup |
|---|---|---|---|
| 10 tokens | 65 computations | 12 computations | **~5×** faster |
| 100 tokens | 5,150 computations | 102 computations | **~50×** faster |
| 1,000 tokens | 501,500 computations | 1,002 computations | **~500×** faster |

---

### Understanding the Computational Complexity

**Computational complexity** is a way to describe **how much work the computer has to do, and how it grows as the input gets longer.** Computer scientists use "Big O" notation to express this.

**Without KV cache:**
- Token 1: Process 1 token
- Token 2: Process 2 tokens (1 old + 1 new)
- Token 3: Process 3 tokens (2 old + 1 new)
- ...
- Token 100: Process 100 tokens (99 old + 1 new)

**Total:** $1 + 2 + 3 + ... + 100 = \frac{100 \times 101}{2} = 5{,}050$ operations

This is called **O(n²) complexity** — "quadratic." It means if you double the number of tokens, the work roughly **quadruples** (2² = 4). If you generate 1,000 tokens, you need about 500,000 operations!

**With KV cache:**
- Token 1: Process 1 token (save to cache)
- Token 2: Process 1 token (reuse cache)
- Token 3: Process 1 token (reuse cache)
- ...
- Token 100: Process 1 token (reuse cache)

**Total:** $1 + 1 + 1 + ... + 1 = 100$ operations

This is called **O(n) complexity** — "linear." If you double the tokens, the work just doubles. For 1,000 tokens, you need just 1,000 operations!

> **Wait, what does O(n²) vs O(n) mean?** Think of it this way. O(n²) is like painting a wall where every time you add a new stripe, you repaint ALL the previous stripes too. O(n) is like painting a wall where you just paint the new stripe and leave the old ones alone. With 10 stripes, the difference is noticeable. With 1,000 stripes, the difference is enormous.

**The difference:** For 100 tokens: $5{,}050 → 102$ operations (**~50× faster**). For 1,000 tokens: $500{,}500 → 1{,}002$ operations (**~500× faster!**)

**This is why KV cache is not optional — it's absolutely essential for any real-world text generation.**

---

### Why Context Windows Exist (The Memory Limit)

**"Why can't ChatGPT remember my entire conversation history?"**

A **context window** is the maximum number of words (tokens) the model can "see" at once. Think of it as the model's short-term memory — it can only hold so much at one time.

But why does this limit exist? **Because the KV cache takes up memory, and that memory grows with every single token!**

#### How Much Memory Does the KV Cache Use?

For each token, the KV cache stores:

$$2 \times L \times h \times d_k \text{ numbers}$$

What do those letters mean?
- **2** = we store both K and V (two things per token)
- **L** = number of layers in the model (GPT-3 has 96 layers)
- **h** = number of attention heads (GPT-3 has 96 heads)
- **$d_k$** = numbers per head (GPT-3 uses 128)

**For GPT-3:**

$$2 \times 96 \times 96 \times 128 = 2{,}359{,}296 \text{ numbers per token}$$

At 32-bit floats (4 bytes each): $2.36M \times 4 = 9.4$ MB per token

> **Wait, 9.4 MB per token?!** Yes! Every single token in the conversation takes up 9.4 megabytes of GPU memory just for the KV cache. That's roughly the size of a high-quality photo — for ONE word.

#### The Memory Wall

Here's how the memory adds up:

```
Token 1:     9.4 MB
Token 10:    94 MB
Token 100:   940 MB  (~1 GB)
Token 1000:  9.4 GB
Token 2048:  19.3 GB  ← GPT-3's limit!
Token 10000: 94 GB   ← Needs special hardware!
```

**For GPT-3's full context window:**
- 2,048 tokens × 9.4 MB = **19.3 GB of KV cache alone!**
- Plus model weights: ~350 GB
- Plus other computations: several GB
- **Total:** Needs 80+ GB GPU memory!

**This is why context limits exist:**
- GPT-3: 2,048 tokens (fits in 80 GB GPU)
- Some modern systems: tens of thousands of tokens
- Frontier systems: hundreds of thousands of tokens, but only with substantial memory engineering

**The limiting factor for context length is NOT the math (positional encoding works for any length) — it's the MEMORY needed to cache Keys and Values!**

#### What This Means in Practice

This is why when you chat with ChatGPT:
- **Short conversation:** Fast and cheap (small KV cache)
- **Very long conversation:** Slow and expensive (huge KV cache), or hits the context limit
- **The model literally runs out of memory to remember everything!**

It's like a desk: you can only spread out so many papers before you run out of desk space. The context window is the size of the desk.

#### Recent Innovations Addressing This

Researchers are actively working on making context windows bigger:
- **FlashAttention:** More memory-efficient attention computation, especially for handling the big attention matrix during training and long-context processing
- **Sparse attention:** Don't attend to every token (skip some that seem less important)
- **Sliding window attention:** Only remember the last N tokens (like a moving window)
- **Compression:** Summarize old context into fewer tokens

> **Wait, isn't FlashAttention the same as KV cache?** No! They solve DIFFERENT problems. **KV cache** stops us from recomputing old Keys and Values during generation. **FlashAttention** makes the attention computation itself more memory-efficient. They're complementary — modern systems use both.

---

### Chapter Summary

**Key Concepts:**
- **Inference**: Using a trained model to make predictions (the "using" phase, not the "learning" phase)
- **Autoregressive generation**: Generating text one word at a time, where each new word depends on all the previous words
- **Token generation loop**: Predict one word → add it to the input → repeat
- **Prompt**: The text you give the model as input
- **Prefill phase**: Processing the initial prompt all at once
- **Decode phase**: Generating new words one at a time
- **KV cache**: Saving the Key and Value computations from previous words so we don't repeat work — like a student taking notes instead of re-reading the textbook
- **Complexity reduction**: O(n²) → O(n) with KV caching (50–500× speedup depending on length!)
- **Context window**: The maximum number of tokens the model can "see" at once, limited by memory for the KV cache

**Remember:**
- Inference = frozen weights, no gradients, no dropout
- Each new word is generated by looking at ALL previous words
- KV cache saves old Key/Value computations so we only process the new token
- Without KV cache, generation would be 50–500× slower
- Memory for KV cache grows linearly with sequence length
- For GPT-3: ~9.4 MB per token in KV cache!
- Context window limits exist because of memory, not math

### What's Next?

We've learned how to build, train, and use transformers. Next, we'll explore all the hyperparameters — the control panel that determines model size, training dynamics, and behavior. Understanding these settings is what separates a toy model from GPT-4.

---

**Course navigation:** [Previous: Chapter 13 - Training the Transformer](chapter-13-training-the-transformer.md) | [Next: Chapter 15 - All the Hyperparameters](chapter-15-all-the-hyperparameters.md)
