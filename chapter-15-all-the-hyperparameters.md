## Chapter 15: All the Hyperparameters (The Control Panel)

Now that you've built and trained your transformer and understand how inference works, it's time to step back and examine the control panel—every knob and dial that shapes how your model is structured and how it learns. This chapter demystifies hyperparameter choices so you can configure models with confidence.

### What You'll Learn

By the end of this chapter, you'll understand:
- The difference between **parameters** (what the model learns) and **hyperparameters** (what you configure)
- All the major hyperparameters that control model architecture and training
- **How to choose learning rates** (practical rules of thumb, not just example values)
- Why learning rate schedules (warmup + cosine decay) help training
- The intuition behind common hyperparameter values used in real models

### Building on Previous Chapters

In Chapters 6-14, we built a complete transformer from scratch. But we made many choices along the way:
- Why $d_{\text{model}} = 6$? Why not 12 or 600?
- Why learning rate = 0.0001? Why not 0.01 or 0.000001?
- Why 2 attention heads? Why not 1 or 10?

These weren't arbitrary! They're **hyperparameters** - the control dials that determine how your model is structured and how it learns.

In this chapter, we'll see **all the dials on the control panel** and learn when to turn them.

---

### Understanding the Difference: Parameters vs Hyperparameters

**This is crucial to understand before we dive in!**

**Parameters** (what the model LEARNS during training):
- Embedding weights: $W_E$ (vocabulary × $d_{\text{model}}$)
- Attention weights: $W_Q$, $W_K$, $W_V$, $W_O$
- Feed-forward weights: $W_1$, $W_2$
- Layer normalization: $\gamma$, $\beta$
- Output head: $W_{\text{out}}$

These start random and get adjusted through backpropagation. **The model learns these!**

**Hyperparameters** (what YOU CHOOSE before training):
- $d_{\text{model}}$ = 6 ← How big should embeddings be?
- Number of layers = 3 ← How deep should the model be?
- Learning rate = 0.0001 ← How big should weight updates be?
- Batch size = 32 ← How many examples per update?
- Dropout rate = 0.1 ← How much regularization?

These are decisions YOU make. **They control the learning process!**

**Analogy: Baking bread**
- **Ingredients** (flour, water, yeast) = Parameters (the model learns the right mix)
- **Oven temperature, baking time** = Hyperparameters (you set these before baking!)

Get the hyperparameters wrong, and even the best ingredients won't make good bread!

**Analogy: Learning to drive**
- **Your driving skills** (steering, braking) = Parameters (you improve these through practice)
- **The car's settings** (seat position, mirror angles) = Hyperparameters (you adjust these before driving!)

Wrong seat position? You can't reach the pedals! Wrong hyperparameters? The model can't learn!

---

### Understanding the Control Panel

**Imagine you're learning to drive a car.** The car has many controls:
- **Steering wheel:** Which direction?
- **Gas pedal:** How fast?
- **Brake pedal:** Slow down?
- **Gear shift:** Power vs efficiency?

**Transformers have similar controls called hyperparameters!** These are the settings you choose BEFORE training starts. They control:
- How big is the model? ($d_{\text{model}}$, number of layers)
- How does it learn? (learning rate, batch size)
- How does it avoid mistakes? (dropout rate)

Let's see all the dials you can turn:

---

### Model Architecture Hyperparameters

These control the MODEL SIZE and STRUCTURE:

**1. $d_{\text{model}}$** - Embedding dimension (How rich is each word's representation?)
- Our tutorial: 6
- GPT-2: 768 (small), 1024 (medium), 1280 (large), 1600 (XL)
- GPT-3: 12,288
- Effect: Larger = more capacity, more computation

**2. Number of layers $N$**
- Our tutorial: 3
- GPT-2: 12-48
- GPT-3: 96
- Effect: Deeper = more reasoning, slower inference

**3. Number of attention heads $h$**
- Our tutorial: 2
- GPT-2: 12-25
- GPT-3: 96
- Must divide $d_{\text{model}}$ evenly (so each head gets the same dimension)

**Why multiple heads?** Remember the camera analogy—different heads focus on different aspects of the relationships between words. More heads = more diverse perspectives. But there's a trade-off: if you have 96 heads dividing 12,288 dimensions, each head only gets 128 dimensions to work with (12,288 ÷ 96 = 128). Fewer, richer heads vs. many simpler heads—both work!

**4. Feed-forward dimension $d_{ff}$**
- Typical: $4 \times d_{\text{model}}$
- GPT-3: 49,152
- Effect: Captures more complex patterns

**5. Vocabulary size**
- Our tutorial: 50,000
- GPT-2: 50,257
- GPT-3: 50,257
- Some frontier tokenizers: on the order of 100,000 tokens
- Effect: More tokens = better rare word handling, larger embedding matrix

**6. Context length (max sequence)**
- GPT-2: 1024
- GPT-3: 2048
- Modern frontier models: ranges from thousands to hundreds of thousands of tokens, depending on the system
- Effect: Longer = more context, quadratically more memory

---

### Training Hyperparameters

**7. Learning rate $\eta$** ← The most important dial!
- Typical range: 0.0001 - 0.0006
- Too high: Training unstable, loss explodes
- Too low: Training too slow, might get stuck
- Often uses warmup + decay schedule

**How to choose learning rate (practical rules of thumb):**

**Rule 1: Start with the "Goldilocks zone"**
- For Adam optimizer: Try $3 \times 10^{-4}$ (0.0003) first
- This works for most transformer models!
- GPT-3 used 0.0006, BERT used 0.0001

**Rule 2: Scale with batch size**
- Larger batch size → Can use higher learning rate
- Linear scaling rule: If you double batch size, you can ~double learning rate
- Example: Batch 32 with LR 0.0001 → Batch 64 with LR 0.0002

**Why?** Larger batches give more stable gradient estimates, so you can take bigger steps!

**Rule 3: Look for these warning signs**

**Learning rate TOO HIGH:**
```
Epoch 1: Loss = 4.567
Epoch 2: Loss = 8.234  ← Jumped up!
Epoch 3: Loss = NaN    ← Exploded!
```
**Fix:** Reduce by 10× (0.0003 → 0.00003)

**Learning rate TOO LOW:**
```
Epoch 1: Loss = 6.234
Epoch 100: Loss = 6.189  ← Barely moved after 100 epochs!
```
**Fix:** Increase by 2-3× (0.0001 → 0.0002 or 0.0003)

**Learning rate JUST RIGHT:**
```
Epoch 1: Loss = 6.234
Epoch 10: Loss = 4.567  ← Steady progress
Epoch 50: Loss = 2.123  ← Still improving
Epoch 100: Loss = 1.456 ← Slowing down naturally
```

**Rule 4: Use learning rate warmup (always!)**
- Start at 0 and linearly increase to target over 4,000-10,000 steps
- Prevents instability in early training when weights are random
- Example: Warmup from 0 → 0.0003 over first 5,000 steps

**Rule 5: If unsure, err on the lower side**
- Too low = slow but stable training (you can wait)
- Too high = training explodes and you have to restart (waste of time!)
- Better to be patient than to blow up your model!

**Visual analogy: Learning rate is like driving speed**
- Too fast (LR too high) → You crash into obstacles (loss explodes)
- Too slow (LR too low) → Takes forever to reach destination (slow training)
- Just right → Steady progress toward your destination!

---

**8. Batch size**
- GPT-3: 3.2 million tokens per batch!
- Trade-off: Larger = more stable, needs more memory
- Effective batch size via gradient accumulation

**9. Dropout rate $p$**
- Typical: 0.1 - 0.3
- Applied after attention and FFN
- Prevents overfitting

**10. Weight decay**
- L2 regularization: 0.01 - 0.1
- Prevents weights from growing too large
- $W_{\text{new}} = W_{\text{old}} - \eta(\nabla L + \lambda W_{\text{old}})$

**11. Gradient clipping**
- Max gradient norm: 1.0
- Prevents exploding gradients
- If $||\nabla|| > 1.0$, scale down: $\nabla \leftarrow \frac{\nabla}{||\nabla||}$

**12. Adam optimizer parameters**
- $\beta_1 = 0.9$ (momentum - how much to remember previous gradients)
- $\beta_2 = 0.999$ (adaptive learning rate - how much to adjust per parameter)
- $\epsilon = 10^{-8}$ (tiny number to prevent division by zero)

---

### Learning Rate Schedule: Warmup + Cosine Decay

**Instead of a constant learning rate, we vary it during training:**

```
Steps 0-4000: Linear warmup from 0 to peak
Step 4000: Peak learning rate (e.g., 0.0006)
Steps 4000-100,000: Cosine decay to 0.00006
```

**Why warmup?** (We already covered this above, but let's go deeper!)

At the start, weights are random and predictions are nonsense. If we use full learning rate immediately, the huge gradients cause:
- Exploding activations
- Numerical instability (NaN values)
- Catastrophic forgetting of initialization patterns

**Imagine learning to ride a bike:**
- Warmup = Someone holding the bike steady while you get comfortable
- Full learning rate = Letting go and riding independently
- You wouldn't start at full speed with no support!

Warmup is like slowly accelerating a car from 0 to 60 mph instead of flooring it instantly!

**Why decay?**

As training progresses:
- Loss gets smaller (we're near the optimum)
- We want to "fine-tune" with small adjustments
- Large steps might overshoot the minimum

**Imagine parking a car:**
- Early training = Driving fast on highway (large learning rate OK)
- Late training = Slow down as you approach parking spot (small learning rate needed)
- You don't want to ram the curb at full speed!

Decay is like slowing down as you approach your parking spot—you want precise control at the end!

---

**Cosine decay formula:**
$$\eta(t) = \eta_{\max} \times 0.5 \times \left(1 + \cos\left(\frac{\pi t}{T}\right)\right)$$

Where:
- $t$ = current step
- $T$ = total training steps
- $\eta_{\max}$ = peak learning rate

**Why THIS specific formula? (Intuitive explanation)**

Let's break down why we use cosine:

**1. Smooth, gradual decrease**
- We could just do linear decay: $\eta(t) = \eta_{\max} \times (1 - t/T)$
- But that decreases too fast at the end!
- Cosine gives us a **gentle curve** that's smoother

**2. The shape of cosine**

Remember what $\cos(x)$ looks like:
```
cos(0) = 1       ← At start (t=0): cos(0) = 1
cos(π/2) = 0     ← Halfway (t=T/2): cos(π/2) = 0
cos(π) = -1      ← At end (t=T): cos(π) = -1
```

**But wait, we don't want negative learning rates!** That's why we have the formula:
$$0.5 \times (1 + \cos(...))$$

This shifts and scales the cosine to range from 1 to 0:
```
Start (t=0):   0.5 × (1 + cos(0)) = 0.5 × (1 + 1) = 1.0   ← Full learning rate
Middle (t=T/2): 0.5 × (1 + cos(π/2)) = 0.5 × (1 + 0) = 0.5 ← Half learning rate
End (t=T):     0.5 × (1 + cos(π)) = 0.5 × (1 + (-1)) = 0  ← Zero learning rate
```

**3. Why cosine instead of linear?**

**Linear decay:**
```
0%   25%   50%   75%   100%
|-----|-----|-----|-----|  ← Constant decrease rate
1.0   0.75  0.5   0.25  0.0
```

**Cosine decay:**
```
0%   25%   50%   75%   100%
|------|-------|---------|  ← Slower at start, faster in middle, slower at end
1.0   0.85   0.5   0.15  0.0
```

**Why is this better?**
- **Start (0-25%):** Decrease slowly - model still learning big patterns
- **Middle (25-75%):** Decrease faster - model refining
- **End (75-100%):** Decrease slowly again - fine-tuning requires stability

**Visual analogy: Braking a car**
- Linear decay = Pressing brake pedal at constant pressure (jerky!)
- Cosine decay = Gradually pressing brake harder, then easing off (smooth!)

Cosine gives a **natural, smooth** learning rate schedule that works well in practice!

---

**Example learning rate over time:**
```
Step 0:     η = 0.0000  (warmup starting)
Step 1000:  η = 0.00015 (warmup continuing)
Step 2000:  η = 0.00030 (warmup continuing)
Step 4000:  η = 0.00060 (peak! warmup done, cosine decay starts)
Step 20000: η = 0.00055 (decay starting, still close to peak)
Step 50000: η = 0.00030 (decay continuing, halfway down)
Step 80000: η = 0.00010 (decay continuing, getting small)
Step 100000: η = 0.00006 (minimum, fine-tuning mode)
```

**Graph visualization:**
```
Learning Rate
   |
0.0006  ⟋ˉˉˉ⟍___
   |   /       ⟍__
   |  /           ⟍__
   | /               ⟍__
   |/                   ⟍___
0.0000 +---+---+---+---+---+
       0   20k 50k 80k 100k Steps
       
       ↑warmup  ↑cosine decay→
```

---

### Chapter Summary

**Key Concepts:**

1. **Parameters vs Hyperparameters**
   - Parameters: What the model LEARNS (weights, embeddings)
   - Hyperparameters: What YOU CHOOSE (learning rate, model size)

2. **Model Architecture Hyperparameters**
   - $d_{\text{model}}$: How rich are word representations? (Our tutorial: 6, GPT-3: 12,288)
   - Number of layers: How deep is reasoning? (Our tutorial: 3, GPT-3: 96)
   - Attention heads: How many perspectives? (Our tutorial: 2, GPT-3: 96)
   - Vocabulary size, context length, feed-forward dimension

3. **Training Hyperparameters**
   - Learning rate: **THE MOST IMPORTANT** (typical: 0.0003 with Adam)
   - Batch size: Stability vs memory (larger is more stable)
   - Dropout: Prevents overfitting (typical: 0.1-0.3)
   - Weight decay, gradient clipping, Adam parameters

4. **How to Choose Learning Rate**
   - Start with 0.0003 for Adam optimizer (works for most transformers)
   - Scale with batch size (double batch → ~double learning rate)
   - Watch for warning signs (exploding = too high, stuck = too low)
   - Always use warmup (4,000-10,000 steps from 0 to peak)
   - When unsure, err on the lower side (slow but safe!)

5. **Learning Rate Schedule**
   - Warmup: Prevents early instability (like someone holding bike steady)
   - Cosine decay: Smooth decrease for fine-tuning (like gentle braking)
   - Formula uses cosine for natural, smooth curve (better than linear)

**Remember:**

- Hyperparameters are the **control panel** - you set them before training!
- Learning rate is the **most critical dial** - get this right first!
- Real models (GPT-3, BERT) use 0.0001-0.0006 with warmup + cosine decay
- More parameters ≠ always better (more computation, memory, overfitting risk!)
- These aren't arbitrary numbers - they're carefully tuned based on research!

### What's Next?

Now that we know how to configure training, Chapter 16 covers **common training problems and solutions**—your troubleshooting guide for when things go wrong. Then Chapter 17 covers **advanced techniques** like gradient accumulation, mixed precision training, and gradient checkpointing. These let you train larger models with limited hardware—but they're optional optimizations! If you're new to transformers, you might want to skip Chapter 17 on first read and come back later.

---

**Course navigation:** [Previous: Chapter 14 - Inference](chapter-14-inference.md) | [Next: Chapter 16 - Common Training Problems & Solutions](chapter-16-common-training-problems-solutions.md)
