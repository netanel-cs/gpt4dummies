## Chapter 16: Common Training Problems & Solutions

Training rarely goes perfectly on the first try. Now that you understand how training works (Chapter 13), what all the hyperparameters do (Chapter 15), and have a complete model to train, this chapter gives you a systematic troubleshooting toolkit. When something goes wrong, come back here.

### What You'll Learn

By the end of this chapter, you'll understand:
- How to **recognize** common training problems from symptoms
- How to **diagnose** the root cause (not just treat symptoms)
- How to **fix** each problem with specific, actionable solutions
- Decision flowcharts for systematic troubleshooting

### Building on Previous Chapters

In **Chapter 13**, we learned how training works when everything goes right. But in practice, training often encounters problems:
- Loss doesn't decrease (stuck)
- Loss explodes to NaN (unstable)
- Training loss is great, validation loss is terrible (overfitting)
- Both losses are bad (underfitting)

This chapter is your troubleshooting guide—when something goes wrong, come back here!

### Where We Are

```
[Chapters 6-12: Built architecture]
            ↓
[Chapter 13: Training process]
            ↓
[Chapter 14: Inference]
            ↓
[Chapter 15: All the hyperparameters]
            ↓
[THIS CHAPTER: What to do when training goes wrong]
            ↓
[Chapter 17: Additional techniques (advanced optimizations)]
```

---

### The Troubleshooting Guide

**Training a transformer is like learning to ride a bicycle** - sometimes things go wrong, and you need to diagnose the problem!

**Common scenarios:**
- **The bike won't move:** Loss not decreasing (learning rate too low?)
- **The bike wobbles wildly:** Loss exploding (learning rate too high?)
- **Great on the driveway, crashes on the street:** Overfitting (memorized training, can't generalize)
- **Can't even balance:** Underfitting (model too small or simple)

**Don't panic!** Every problem has telltale symptoms and known solutions. Let's learn how to diagnose and fix them!

**Think of this chapter as your "Transformer Emergency Handbook"** - when something goes wrong during training, come back here!

### Problem 1: Loss Not Decreasing (The Stubborn Bike)

#### Recognition - How to Spot It

**Symptoms:** Training seems stuck, loss barely budges!
```
Epoch 1: Loss = 6.234
Epoch 2: Loss = 6.189  ← Only 0.045 improvement
Epoch 3: Loss = 6.201  ← Went up slightly!
Epoch 4: Loss = 6.178  ← Tiny improvement again
Epoch 10: Loss = 6.134 ← Still barely moved
```

**Additional symptoms:**
- Gradients are very small (close to zero)
- Loss curve is flat (not decreasing meaningfully)
- Validation loss also flat
- Model predictions are random/unchanging

**It's like pedaling a bike but barely moving forward!**

#### Diagnosis - Finding the Root Cause

**Check these in order:**

1. **Is learning rate too small?**
   - Look at gradient norms: if all < 0.001, learning rate might be too low
   - Try: Print learning rate, confirm it's not accidentally set too low

2. **Is learning rate too large?**
   - Check if loss oscillates wildly before getting stuck
   - Sign: Loss jumps around (6.2 → 6.8 → 5.9 → 6.5) then settles at high value

3. **Are gradients vanishing?**
   - Check gradient norms per layer
   - Sign: Early layers have tiny gradients (< 10⁻⁶)
   - Cause: Might need better initialization or residual connections broken

4. **Is gradient clipping too aggressive?**
   - Check if gradients are frequently being clipped
   - Sign: Gradient norm logs show constant clipping to threshold

5. **Is the model stuck in local minimum?**
   - Less common with Adam optimizer
   - Try: Increase learning rate temporarily or restart with different initialization

#### Solutions - Fixing the Problem

**Solution 1: Adjust Learning Rate**

If learning rate too low:
```
Old: learning_rate = 0.00001
New: learning_rate = 0.0001  # 10× increase
```

If learning rate too high (oscillating):
```
Old: learning_rate = 0.001
New: learning_rate = 0.0001  # 10× decrease
```

**How this works:** Learning rate controls step size. Too small = tiny steps = slow progress. Too large = overshooting = can't settle.

**Solution 2: Fix Initialization**
```python
# Bad initialization
weights = torch.randn(d_in, d_out) * 1.0  # Wrong scale!

# Good initialization (Xavier/Glorot)
std = math.sqrt(2.0 / (d_in + d_out))
weights = torch.randn(d_in, d_out) * std
```

**How this works:** Proper initialization keeps signal strength balanced through layers, preventing vanishing/exploding activations.

**Solution 3: Adjust Gradient Clipping**
```python
# Too aggressive
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)

# More reasonable
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

**How this works:** Clipping prevents exploding gradients but shouldn't be so aggressive it prevents all learning.

**Solution 4: Check Architecture**
- Verify residual connections are implemented correctly
- Verify layer normalization is applied
- Check for any layers accidentally frozen (requires_grad=False)

### Problem 2: Loss Exploding to NaN (The Runaway Bike)

#### Recognition - How to Spot It

**Symptoms:**
```
Epoch 1: Loss = 4.567
Epoch 2: Loss = 8.234    ← Doubled!
Epoch 3: Loss = 45.678   ← 5× increase!
Epoch 4: Loss = NaN      ← Completely broken!
```

**Additional symptoms:**
- Gradients are enormous (> 1000)
- Model outputs become NaN or Inf
- GPU memory spikes suddenly
- Training crashes with numerical errors

**Visual pattern:** Loss shoots up exponentially before crashing.

#### Diagnosis - Finding the Root Cause

**Check these systematically:**

1. **Learning rate too high?**
   - Most common cause
   - Check: Does it happen in first few steps? → Definitely LR too high
   - Check: Gradients very large (> 100) → LR amplifying them

2. **Gradients exploding?**
   - Print gradient norms: `torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))`
   - If norms > 100, gradients are exploding
   - Cause: Often due to missing gradient clipping or broken residual connections

3. **Numerical instability?**
   - Check for division by zero (especially in layer norm)
   - Check for log(0) or log(negative) in loss computation
   - Check for very large numbers in attention softmax

4. **Bad initialization?**
   - Rare but possible: weights initialized with wrong scale
   - Sign: Happens immediately (step 1-10)

5. **Corrupted data?**
   - Check for NaN or Inf values in training data
   - Check for extremely large values in input

#### Solutions - Fixing the Problem

**Solution 1: Reduce Learning Rate**
```python
# Too high (causes explosion)
learning_rate = 0.01

# Safer starting point
learning_rate = 0.0001  # Start here

# Very safe (for debugging)
learning_rate = 0.00001
```

**How this works:** Learning rate scales gradient updates. Too large → weights change drastically → activations explode → NaN.

**Rule of thumb:** If explosion happens in first 100 steps, learning rate is almost certainly too high.

**Solution 2: Add/Fix Gradient Clipping**
```python
# Add gradient clipping BEFORE optimizer step
for batch in dataloader:
    loss = model(batch)
    loss.backward()
    
    # Clip gradients to max norm of 1.0
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    optimizer.step()
    optimizer.zero_grad()
```

**How this works:** Clips gradient vector length to maximum norm. If gradient norm is 150, scale it down to 1.0. Prevents any single update from being too large.

**Solution 3: Fix Layer Normalization Epsilon**
```python
# Too small epsilon can cause division issues
LayerNorm(d_model, eps=1e-12)  # Risky!

# Safer epsilon
LayerNorm(d_model, eps=1e-5)   # Standard

# Very safe (for debugging)
LayerNorm(d_model, eps=1e-3)   # Larger buffer
```

**How this works:** Epsilon prevents division by zero in layer norm. If variance is tiny, dividing by sqrt(variance) can explode.

**Solution 4: Check for NaN in Data**
```python
# Add data validation
def validate_batch(batch):
    if torch.isnan(batch).any():
        print("WARNING: NaN in input data!")
        return False
    if torch.isinf(batch).any():
        print("WARNING: Inf in input data!")
        return False
    return True

# Before training
for batch in dataloader:
    if not validate_batch(batch):
        continue  # Skip corrupted batch
    # ... train ...
```

**Solution 5: Use Mixed Precision Carefully**

If using FP16:
```python
# Add loss scaling for stability
scaler = torch.cuda.amp.GradScaler()

with torch.cuda.amp.autocast():
    loss = model(batch)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**How this works:** FP16 has limited range. Loss scaling prevents underflow while maintaining FP16 speed benefits.

### Problem 3: Overfitting (The Memorization Problem)

#### Recognition - How to Spot It

**Symptoms:**
```
Training loss: 1.234   ← Great! Model doing well on training
Validation loss: 3.987 ← Terrible! Can't generalize
```

**The gap widens over time:**
```
Epoch 1:  Train=5.2, Val=5.3  ← Similar (good)
Epoch 10: Train=3.1, Val=3.4  ← Small gap (okay)
Epoch 30: Train=1.5, Val=3.8  ← Growing gap (warning!)
Epoch 50: Train=0.8, Val=4.2  ← Huge gap (overfitting!)
```

**Additional symptoms:**
- Model perfectly predicts training examples
- Model fails on similar but unseen examples
- Training loss keeps decreasing while validation loss increases
- Model outputs are confident but wrong on validation

**Analogy:** Student who memorized test answers but doesn't understand the material.

#### Diagnosis - Understanding What Happened

**Why overfitting occurs:**
1. **Model too powerful** for the amount of training data
2. **Not enough regularization** (dropout, weight decay)
3. **Training too long** - model had time to memorize
4. **Data too limited** - not enough variety to learn general patterns

**Check these:**
- Training data size: < 10,000 examples? High risk of overfitting
- Model size: 175B parameters on 1000 examples? Definitely overfitting
- Dropout rate: 0? No protection against overfitting
- Training duration: 100 epochs on small dataset? Likely overfit

#### Solutions - Preventing Memorization

**Solution 1: Increase Dropout**
```python
# Weak regularization (model memorizes)
dropout_rate = 0.1

# Stronger regularization
dropout_rate = 0.3  # Drops 30% of neurons

# Very strong (for severe overfitting)
dropout_rate = 0.5  # Drops 50%
```

**How this works:** Dropout forces redundancy - model can't rely on specific neurons, must learn robust patterns.

**Trade-off:** Higher dropout = better generalization but slower training and potentially lower peak performance.

**Solution 2: Add Weight Decay**
```python
# No regularization
optimizer = Adam(model.parameters(), lr=0.0001)

# With weight decay (L2 regularization)
optimizer = Adam(model.parameters(), lr=0.0001, weight_decay=0.01)
```

**How this works:** Penalizes large weights, preferring simpler models. Prevents model from relying too heavily on any specific weights.

**Solution 3: Early Stopping**
```python
best_val_loss = float('inf')
patience = 5  # Stop if no improvement for 5 epochs
patience_counter = 0

for epoch in range(max_epochs):
    train_loss = train_one_epoch()
    val_loss = validate()
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_checkpoint()  # Save best model
        patience_counter = 0
    else:
        patience_counter += 1
    
    if patience_counter >= patience:
        print("Early stopping - validation loss not improving")
        break
        
# Load best checkpoint (not final one)
load_checkpoint()
```

**How this works:** Stop training when validation performance plateaus, before overfitting begins. Return to best checkpoint.

**Solution 4: Get More Training Data**
- **Data augmentation** (for images: rotate, flip, crop)
- **Text augmentation** (synonym replacement, back-translation)
- **Collect more data** (if possible)
- **Synthetic data** (careful - can introduce biases)

**How this works:** More diverse data gives model more patterns to learn, harder to memorize everything.

**Solution 5: Reduce Model Size**
```python
# Too large for your data
model = Transformer(d_model=768, n_layers=24, n_heads=12)  # 345M params

# More appropriate
model = Transformer(d_model=256, n_layers=6, n_heads=4)    # 10M params
```

**How this works:** Smaller model has less capacity to memorize, forced to learn general patterns.

**Rule of thumb:** Parameters should be << training examples. If you have 10K examples, don't use a 1B parameter model!

### Problem 4: Underfitting (The "Can't Learn" Problem)

#### Recognition - How to Spot It

**Symptoms:**
```
Training loss: 4.567   ← Bad
Validation loss: 4.623 ← Also bad (but similar to training)
```

**Loss stays high throughout training:**
```
Epoch 1:  Train=6.2, Val=6.3
Epoch 10: Train=5.8, Val=5.9  ← Slow improvement
Epoch 50: Train=4.5, Val=4.6  ← Still high
Epoch 100: Train=4.4, Val=4.5 ← Plateaued at poor performance
```

**Additional symptoms:**
- Model predictions are poor on both training AND validation
- Loss decreases very slowly or not at all
- Model outputs are not confident (probabilities spread out)
- Simple patterns in data not being captured

**Analogy:** Student who can't understand the material (not enough studying OR material too hard).

#### Diagnosis - Understanding the Bottleneck

**Why underfitting occurs:**
1. **Model too simple** for the complexity of the task
2. **Training not long enough** - hasn't converged yet
3. **Too much regularization** - preventing the model from learning
4. **Poor features** - input representation isn't informative
5. **Learning rate too low** - can't make meaningful progress

**Check these:**
- Model size: 1M parameters for complex task? Too small
- Training epochs: Only 5 epochs? Probably need more
- Dropout: 0.8 (80%)? Way too aggressive
- Data quality: Random noise as input? Can't learn

#### Solutions - Increasing Model Capacity

**Solution 1: Increase Model Size**
```python
# Too small
model = Transformer(d_model=64, n_layers=2, n_heads=2)

# Larger capacity
model = Transformer(d_model=256, n_layers=6, n_heads=8)

# Much larger (if needed)
model = Transformer(d_model=512, n_layers=12, n_heads=8)
```

**How this works:** More parameters = more capacity to learn complex patterns.

**Trade-off:** Larger model = more memory, slower training, higher risk of overfitting (need more data).

**Solution 2: Train Longer**
```python
# Not enough epochs
train(model, epochs=10)  # Might not have converged

# Train until convergence
train(model, epochs=100)  # Let it learn fully
```

**How to know if you need more epochs:** If training loss is still decreasing steadily, keep training!

**Solution 3: Reduce Regularization**
```python
# Too much dropout
dropout_rate = 0.5  # Preventing learning

# Less aggressive
dropout_rate = 0.1  # Allow model to learn

# Or remove entirely
dropout_rate = 0.0  # No dropout (if not overfitting)
```

**How this works:** Less regularization = model has more freedom to fit patterns.

**Solution 4: Improve Features**
- **Better tokenization** (subword units vs. characters)
- **Add positional encoding** (if missing)
- **Normalize inputs** (standardize to mean=0, std=1)
- **Feature engineering** (domain-specific improvements)

**Solution 5: Check Learning Rate**
```python
# Too low (can't learn)
learning_rate = 1e-7

# More reasonable
learning_rate = 1e-4  # Standard starting point

# With warmup
scheduler = get_linear_schedule_with_warmup(
    optimizer, 
    num_warmup_steps=1000,
    num_training_steps=total_steps
)
```

### Decision Flowchart: Diagnosing Training Problems

Use this flowchart to systematically diagnose issues:

```
Start: Training not working well
        ↓
Question 1: Is loss changing at all?
        ├─ NO → Loss stuck/flat
        │       ├─ Check learning rate (too low?)
        │       ├─ Check gradients (vanishing?)
        │       └─ Try: Increase LR by 10×
        │
        └─ YES → Go to Question 2
                ↓
Question 2: Is loss exploding or becoming NaN?
        ├─ YES → Loss exploding
        │       ├─ Check learning rate (too high?)
        │       ├─ Add gradient clipping
        │       └─ Try: Decrease LR by 10×
        │
        └─ NO → Go to Question 3
                ↓
Question 3: Is training loss LOW but validation loss HIGH?
        ├─ YES → Overfitting
        │       ├─ Increase dropout
        │       ├─ Add weight decay
        │       ├─ Get more data
        │       └─ Early stopping
        │
        └─ NO → Go to Question 4
                ↓
Question 4: Are BOTH training and validation loss HIGH?
        ├─ YES → Underfitting
        │       ├─ Increase model size
        │       ├─ Train longer
        │       ├─ Reduce regularization
        │       └─ Improve features
        │
        └─ If none of the above, check for:
                - Data quality issues
                - Implementation bugs
                - Hardware problems
```

### Quick Reference Table

| Symptom | Problem | First Thing to Try |
|---------|---------|-------------------|
| Loss stuck at high value | Not learning | Increase learning rate 10× |
| Loss explodes to NaN | Instability | Decrease learning rate 10×, add gradient clipping |
| Train loss low, val loss high | Overfitting | Increase dropout to 0.3 |
| Both losses high | Underfitting | Increase model size or train longer |
| Loss oscillates wildly | LR too high | Decrease learning rate |
| Gradients all zeros | Vanishing gradients | Check residual connections, initialization |
| Training crashes | Out of memory | Reduce batch size, use gradient accumulation |

### Chapter Summary

**Key Concepts:**
- **Systematic diagnosis**: Check symptoms → identify root cause → apply targeted solution
- **Loss not decreasing**: Usually learning rate (too high or too low) or vanishing gradients
- **Loss exploding**: Almost always learning rate too high or missing gradient clipping
- **Overfitting**: Model memorizing training data, can't generalize (needs regularization or more data)
- **Underfitting**: Model too simple or not trained enough (needs capacity or time)

**Remember:**
- Always check learning rate first - it's the most common culprit
- Use the decision flowchart to systematically narrow down the problem
- Don't change multiple things at once - isolate variables
- Keep a training log to track what you tried

**Troubleshooting Mindset:**
1. **Observe**: What exactly is happening? (collect data)
2. **Hypothesize**: What might cause this? (form theory)
3. **Test**: Change one thing (isolated experiment)
4. **Evaluate**: Did it help? (compare results)
5. **Iterate**: Try next solution if needed

### What's Next?

Now that we can diagnose and fix problems, Chapter 17 covers **additional techniques** like gradient accumulation, mixed precision training, and gradient checkpointing—advanced optimizations that let you train larger models with limited hardware.

---

**Course navigation:** [Previous: Chapter 15 - All the Hyperparameters](chapter-15-all-the-hyperparameters.md) | [Next: Chapter 17 - Additional Techniques](chapter-17-additional-techniques.md)
