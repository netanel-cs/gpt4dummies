## Chapter 12: The Output Head (Predicting the Next Word)

### Purpose

We've done all the hard work: attention, feed-forward networks, stacking blocks. The transformer has chewed on the input, mixed information between words, and built up a deep understanding of the text.

But right now, that understanding is trapped inside numbers — vectors of 6 dimensions that mean something to the model but nothing to us. We need to answer one simple question: **"What word comes next?"**

The output head is like the **final judge in a talent show**. All the contestants (words in the vocabulary) are waiting backstage. The judge looks at everything the transformer has processed, considers all the context, and announces: "The next word should be... **this one!**"

This chapter shows you exactly how that final decision gets made, step by step.

### What You'll Learn

By the end of this chapter, you'll understand:
- How to convert the transformer's internal numbers (6D vectors) into a prediction over every word the model knows (50,000 words)
- What **logits** are (we'll explain this — don't worry!)
- How **weight tying** saves millions of numbers the model needs to store
- Four different ways to pick the next word: greedy, temperature, top-k, and nucleus (top-p)
- Why and how temperature controls whether the model plays it safe or gets creative

### Building on Previous Chapters

In **Chapter 11**, we stacked transformer blocks on top of each other to build sophisticated understanding. After all the blocks do their work, each word position has a rich 6-dimensional vector — a compact summary of everything the model knows about that position in context.

But a vector like `[0.71, -0.23, 0.84, 0.45, -0.12, 0.56]` doesn't tell us what word to predict next. We need a way to go from these internal numbers to an actual word.

This chapter shows how we convert those 6 numbers into 50,000 scores (one for every word the model knows), pick the best one, and output it.

### Where We Are in the Pipeline

```
Input Text → Tokenization → Embeddings + Positional Encoding
                ↓
    [Transformer Block 1]
    [Transformer Block 2]
                ...
    [Transformer Block N]
                ↓
        Final Representations
    (6D vector per position)
                ↓
    ┌──────────────────────────┐
    │   Output Head ← YOU ARE HERE
    │   Linear(6D → 50,000D)   │
    │   Softmax → Probabilities│
    │   Sampling Strategy      │
    └──────────────────────────┘
                ↓
          Next Token!
```

---

### Step 1: From 6 Numbers to 50,000 Scores

After all the transformer blocks finish, we have a 6-dimensional vector for the last token position. This vector is the model's compressed understanding of the entire input so far.

But our **vocabulary** (the total collection of all words/tokens the model knows) has **50,000** entries. We need to produce a score for every single one of those 50,000 words, indicating how likely each one is to come next.

How do we go from 6 numbers to 50,000 numbers? With a **linear layer** (also called a **projection**).

> **Wait, what does "linear layer" mean?**
>
> A linear layer is just a fancy way of saying: **multiply by a grid of learned numbers** (called a **weight matrix**). The grid has a specific shape that converts from one size to another. In our case, the grid is 6 columns wide and 50,000 rows tall, so it takes our 6 numbers and produces 50,000 numbers. That's it! It's just multiplication.

**The weight matrix:** \(\mathbf{W}_{\text{vocab}}\) with shape \(6 \times 50{,}000\)

This matrix transforms our little 6-number vector into 50,000 scores — one score for each possible next word.

The output of this multiplication gives us what are called **logits**.

> **Wait, what are "logits"?**
>
> Logits are just **raw scores for each word in the vocabulary**. A bigger number means the model thinks that word is more likely to come next. A smaller (or negative) number means the model thinks that word is less likely. They're not probabilities yet — they're just "gut feeling" scores. We'll turn them into proper probabilities in the next step.

---

### Step 2: Weight Tying — A Clever Memory-Saving Trick

Before we look at the scores, let's talk about something clever that most modern transformers do.

Remember way back in **Chapter 4**, when we created the **embedding table**? That was a big grid of numbers (shape: 50,000 × 6) that converted each word into a 6-dimensional vector. The word "pizza" (let's say it's word #999) had its own row in that table: `[0.9, -0.1, -0.2, -0.8, 0.5, 0.75]`.

Now, the output head also needs a big grid of numbers (shape: 6 × 50,000) to convert our 6D vector back into 50,000 scores.

Here's the clever part: **weight tying** means **reusing the same numbers from the embedding table instead of learning new ones**. We just flip the embedding table on its side (transpose it — swap rows and columns) and use it as our output weight matrix!

$$\mathbf{W}_{\text{vocab}} = \mathbf{E}^T$$

> **Wait, why does this work?**
>
> Think about it like this: the embedding table learned "what does the word 'pizza' mean as an input?" — it gave "pizza" the vector `[0.9, -0.1, -0.2, -0.8, 0.5, 0.75]`. When we use those same numbers for the output, we're essentially asking: "How similar is our current state to the meaning of 'pizza'?" If our current state looks a lot like the "pizza" vector, the score for "pizza" will be high — and the model will predict "pizza" as a likely next word. The model uses the same "dictionary" for understanding input words AND predicting output words!

**Why is weight tying so great?**

**1. Saves a ton of memory:** Instead of storing two separate grids of numbers (input embeddings: 50,000 × 6 AND output projection: 6 × 50,000), we store just one and reuse it. That's 300,000 numbers saved in our tiny model, or a whopping **614 million numbers saved in GPT-3!**

**2. Makes intuitive sense:** The meaning of "pizza" as an input should relate to how we predict "pizza" as an output. Reusing the same numbers enforces this consistency.

**3. Better results:** Sharing knowledge between input and output actually helps the model learn better representations.

Weight tying is common in modern transformers, but not universal. Some models choose to learn separate input and output matrices for extra flexibility.

---

### Step 3: Computing the Logits (A Complete Example)

Let's walk through a complete example. Imagine our model has processed the sentence **"I love"** and now needs to predict what comes next.

The final vector for the last position is: `[0.71, -0.23, 0.84, 0.45, -0.12, 0.56]`

We multiply this vector by our weight matrix \(\mathbf{W}_{\text{vocab}}\) (which has 50,000 columns — one for each word):

```math
\text{logits} = [0.71, -0.23, 0.84, 0.45, -0.12, 0.56] \times \mathbf{W}_{\text{vocab}}
```

This gives us 50,000 raw scores (logits). Here are a few of them:

```
logits[123]  ("I")     = -2.3   ← model thinks "I" is unlikely next
logits[567]  ("love")  =  1.8
logits[999]  ("pizza") =  0.5
logits[1234] ("the")   =  3.2
logits[2001] ("cat")   =  2.1
logits[3456] ("is")    =  4.7   ← model thinks "is" is most likely next
...and 49,994 more scores
```

Notice how each word gets a score. Higher = more likely. But these are just raw numbers — they could be negative, they don't add up to 100%, and they're hard to interpret. We need to fix that.

---

### Step 4: Softmax — Turning Scores into Probabilities

Now we need to turn those raw logits into a **probability distribution** — that's just a fancy way of saying **a list showing how likely each option is, where all the likelihoods add up to 100%**.

We do this using **softmax**, which you first saw in Chapter 6. As a reminder: **softmax turns raw scores into probabilities that add up to 100%.** Bigger scores get bigger probabilities, and all the probabilities together sum to exactly 1 (or 100%).

The formula is:

$$P(\text{token } i) = \frac{e^{\text{logit}_i}}{\sum_{j=1}^{50000} e^{\text{logit}_j}}$$

> **Wait, that looks scary!**
>
> Don't panic. All this says is: (1) take each logit and compute \(e\) raised to that power (this makes all numbers positive and spreads them out), then (2) divide by the total sum so everything adds up to 100%. We did this same thing in Chapter 6 for attention scores — it's the exact same operation, just applied to word scores instead.

**Let's calculate it step by step.** To keep this doable by hand, let's pretend our vocabulary only has 6 words. (In the real model, we'd do this for all 50,000 words — the math is identical, just bigger.)

**Step A — Compute \(e\) raised to each logit:**

```math
\begin{align}
e^{-2.3} &= 0.100  \quad \text{("I")} \\
e^{1.8}  &= 6.050  \quad \text{("love")} \\
e^{0.5}  &= 1.649  \quad \text{("pizza")} \\
e^{3.2}  &= 24.533 \quad \text{("the")} \\
e^{2.1}  &= 8.166  \quad \text{("cat")} \\
e^{4.7}  &= 109.947 \quad \text{("is")}
\end{align}
```

**Step B — Add them all up:**

$$\text{sum} = 0.100 + 6.050 + 1.649 + 24.533 + 8.166 + 109.947 = 150.445$$

**Step C — Divide each by the sum to get probabilities:**

```
P("I")     = 0.100   / 150.445 = 0.0007 =  0.07%  (almost zero!)
P("love")  = 6.050   / 150.445 = 0.0402 =  4.02%
P("pizza") = 1.649   / 150.445 = 0.0110 =  1.10%
P("the")   = 24.533  / 150.445 = 0.1631 = 16.31%
P("cat")   = 8.166   / 150.445 = 0.0543 =  5.43%
P("is")    = 109.947 / 150.445 = 0.7307 = 73.07%  ← winner!
```

Check: 0.07 + 4.02 + 1.10 + 16.31 + 5.43 + 73.07 = 100% ✓

So after "I love", the model thinks:
- **"is"** is the most likely next word (73.07%)
- **"the"** is second (16.31%)
- The rest are much less likely

**A note about real models:** In a full 50,000-word vocabulary, the top word usually gets a lower percentage because the probability is spread across many more options. But the ranking idea is exactly the same.

Now comes the fun part: **how do we actually pick the next word from these probabilities?**

---

### Step 5: Picking the Next Word — Sampling Strategies

We have probabilities for every word. Now we need to choose one. You might think "just pick the highest one!" — and that's one option, but there are actually four common strategies. Each one is like a different approach to ordering food at a restaurant.

#### Strategy 1: Greedy Decoding

**Greedy decoding** means **always picking the most likely word**. Every time, no exceptions.

```python
next_token = argmax(probabilities)  # → "is" (73.07%)
```

Using our example: the model would always pick "is" because it has the highest probability.

**The restaurant analogy:** You always order your favorite dish — chicken parmesan, every single time. It's reliable, you know you'll like it, but your dining experience never changes.

**When it's good:** Factual questions where there's one right answer ("What's the capital of France?" → "Paris")

**When it's bad:** Creative writing or conversation — the output becomes repetitive and boring because the model always plays it safe.

---

#### Strategy 2: Temperature Sampling — The Creativity Dial

**Temperature** is like adjusting the **"creativity dial"** on the model. Low temperature = predictable and safe. High temperature = creative and surprising (but sometimes weird).

Here's how it works: before applying softmax, we **divide all the logits by the temperature value** \(T\):

$$P_{\text{temp}}(i) = \frac{e^{\text{logit}_i / T}}{\sum_j e^{\text{logit}_j / T}}$$

> **Wait, what does dividing by temperature actually do?**
>
> Think of it like a chef adjusting spice levels in a dish. When you divide by a small number (low temperature), the differences between scores get **amplified** — the high scores become MUCH higher and the low scores become MUCH lower. The model becomes very confident in its top choice. When you divide by a big number (high temperature), the differences get **smoothed out** — all the scores become more similar to each other. The model spreads its attention across many words, including unusual ones.

Let's see this with real numbers using three of our words:

**Original logits:** "is" = 4.7, "the" = 3.2, "cat" = 2.1

---

**Low Temperature (T = 0.5) — "The Boring Accountant":**

First, divide each logit by 0.5:
- "is": 4.7 / 0.5 = **9.4**
- "the": 3.2 / 0.5 = **6.4**
- "cat": 2.1 / 0.5 = **4.2**

(The gaps between scores got bigger!)

Now compute softmax on these scaled logits:

$$e^{9.4} \approx 12{,}088, \quad e^{6.4} \approx 602, \quad e^{4.2} \approx 67$$

Sum ≈ 12,757

```
"is":   12088 / 12757 = 94.8%  ← Almost certain!
"the":    602 / 12757 =  4.7%
"cat":     67 / 12757 =  0.5%
```

The model is now 94.8% sure it wants "is". That's very decisive — boring but safe.

---

**Normal Temperature (T = 1.0) — "Normal Conversation":**

Dividing by 1.0 changes nothing, so we get our original probabilities:

```
"is":  73.07%
"the": 16.31%
"cat":  5.43%
```

Balanced and natural.

---

**High Temperature (T = 1.5) — "The Creative Artist":**

First, divide each logit by 1.5:
- "is": 4.7 / 1.5 = **3.13**
- "the": 3.2 / 1.5 = **2.13**
- "cat": 2.1 / 1.5 = **1.4**

(The gaps between scores got smaller!)

Now compute softmax:

$$e^{3.13} = 22.9, \quad e^{2.13} = 8.4, \quad e^{1.4} = 4.1$$

Sum = 35.4

```
"is":  22.9 / 35.4 = 64.7%  ← Less confident
"the":  8.4 / 35.4 = 23.7%  ← Much higher chance now!
"cat":  4.1 / 35.4 = 11.6%  ← Also much higher!
```

Now the model might surprise us and pick "the" or even "cat"! More creative, but riskier.

---

**When to use each temperature:**

| Temperature | Personality | Best for | Example |
|---|---|---|---|
| T = 0.1–0.3 | The Boring Accountant | Factual Q&A | "What is 2+2?" → "4" |
| T = 0.7–0.9 | Friendly Colleague | Chatbots, assistants | Natural but not too wild |
| T = 1.0 | Normal | Default, balanced | Standard output |
| T = 1.0–1.5 | The Creative Artist | Creative writing | Interesting and diverse |
| T = 2.0+ | The Unhinged Poet | Experimental art | Often bizarre, sometimes brilliant |

---

#### Strategy 3: Top-k Sampling — "Only Consider My Favorites"

**Top-k sampling** means **only considering the top K most likely words** and ignoring everything else. This prevents the model from ever picking a weird, low-probability word.

Let's say we set \(k = 5\) (only keep the top 5 words):

Our probabilities (sorted from highest to lowest):

```
"is":    73.07%  ← Keep (top 5)
"the":   16.31%  ← Keep (top 5)
"cat":    5.43%  ← Keep (top 5)
"love":   4.02%  ← Keep (top 5)
"pizza":  1.10%  ← Keep (top 5)
"I":      0.07%  ← REMOVED (not in top 5)
... all other words: REMOVED
```

**Step 1:** Set everything outside the top 5 to zero.

**Step 2:** Renormalize so the remaining probabilities add up to 100% again:

Sum of kept = 73.07 + 16.31 + 5.43 + 4.02 + 1.10 = 99.93%

```
"is":    73.07 / 99.93 = 73.1%
"the":   16.31 / 99.93 = 16.3%
"cat":    5.43 / 99.93 =  5.4%
"love":   4.02 / 99.93 =  4.0%
"pizza":  1.10 / 99.93 =  1.1%
```

**Step 3:** Randomly pick one word from these 5 (weighted by their probabilities). "is" will be picked most often, but sometimes you'll get "the" or "cat" — and never anything truly weird.

**The restaurant analogy:** Before looking at the menu, you tell yourself "I'll only consider my top 5 favorite dishes." You might try something different within those 5, but you'll never accidentally order something you hate.

---

#### Strategy 4: Nucleus (Top-p) Sampling — "Only Consider Enough to Be Confident"

**Nucleus sampling** (also called **top-p sampling**) means **considering enough top words to cover P% of the total probability**. Instead of fixing the number of words (like top-k does), we fix how much probability mass we want to cover.

Let's set \(p = 0.9\) (keep enough words to cover 90% of the probability):

Sort the words by probability and add them up until we reach 90%:

```
"is":   73.07%  → cumulative: 73.07%  ← Keep (haven't reached 90% yet)
"the":  16.31%  → cumulative: 89.38%  ← Keep (still under 90%)
"cat":   5.43%  → cumulative: 94.81%  ← Keep (this pushed us over 90% — STOP here)
```

We keep "is", "the", and "cat" (these 3 words cover 94.81% of the probability). Everything else is removed. We renormalize these 3 words to sum to 100%, then randomly pick from them.

> **Wait, how is this different from top-k?**
>
> Top-k always keeps exactly K words, no matter what. Top-p **adapts** based on how confident the model is:
> - If the model is very sure (one word has 95% probability), top-p might keep only 1 or 2 words
> - If the model is unsure (many words have similar probability), top-p might keep 50 or 100 words
>
> This flexibility is why top-p is often preferred — it automatically adjusts to the situation!

**The restaurant analogy:** Instead of saying "I'll consider exactly 5 dishes," you say "I'll consider enough dishes to cover 90% of what I'd enjoy." If you absolutely love pizza (90% craving), you only consider pizza. But if you're in the mood for many things equally, you'll consider a wide variety of options.

---

### Comparing All Four Strategies

Here's how all four approaches handle the same probabilities from our example:

| Strategy | How it works | Result for "I love ___" |
|---|---|---|
| **Greedy** | Always pick the top word | Always "is" (73.07%) |
| **Temperature (low)** | Make the top word even more dominant | "is" 94.8% of the time |
| **Temperature (high)** | Spread probability more evenly | "is" only 64.7%, others get more chance |
| **Top-k (k=5)** | Only consider top 5 words, sample from those | Pick from: is, the, cat, love, pizza |
| **Top-p (p=0.9)** | Consider words covering 90% of probability | Pick from: is, the, cat |

**What real systems use:** Modern models like ChatGPT typically combine these strategies. A common recipe is temperature around 0.7–0.8 (slightly creative) with nucleus sampling p = 0.9–0.95 (prevent really weird outputs). This balances variety with quality.

---

### Chapter Summary

**Key Concepts:**

- **Logits**: Raw scores for each word in the vocabulary — bigger number = model thinks this word is more likely. Produced by multiplying the transformer's final vector by a weight matrix (6D → 50,000D)
- **Softmax**: Turns those raw scores into probabilities that add up to 100% (same operation from Chapter 6, just applied to word predictions)
- **Weight tying**: Reusing the same numbers from the embedding table (Chapter 4) instead of learning new ones for the output layer — saves massive memory and works better
- **Sampling strategies**: Four ways to pick the next word:
  - *Greedy* — always pick the most likely (deterministic, boring)
  - *Temperature* — the creativity dial (low = safe, high = creative)
  - *Top-k* — only consider the top K words (fixed candidate set)
  - *Nucleus/top-p* — consider enough words to cover P% of probability (adaptive candidate set)

**Remember:**
- The output head is the bridge between the transformer's internal understanding and an actual word prediction
- Weight tying saves 614 million parameters in GPT-3
- Temperature < 1 = more deterministic; Temperature > 1 = more creative
- Modern systems combine temperature + nucleus sampling for best results
- The whole process: vector → multiply by weight matrix → logits → softmax → probabilities → sampling → next word!

### What's Next?

We now have a complete architecture that can take input text, process it through transformer blocks, and output next-token predictions. But all those weights are random! In the next chapter, we'll learn how training transforms random weights into intelligent ones through loss functions, gradients, and backpropagation.

---

**Course navigation:** [Previous: Chapter 11 - Stacking Transformer Blocks](chapter-11-stacking-transformer-blocks.md) | [Next: Chapter 13 - Training the Transformer](chapter-13-training-the-transformer.md)
