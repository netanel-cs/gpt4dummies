## Chapter 8: Feed-Forward Network (Individual Processing)

In the last two chapters, we built the **attention** system — a way for words to look at each other and share information. Think of it like a group meeting where everyone talks and listens. But here's the thing: **listening isn't the same as understanding.** After you hear what everyone said, you still need to sit down and *think* about it.

That's exactly what this chapter is about.

We're going to build a **feed-forward network** (FFN). Let's break that name down right away:

> **Wait, what does "feed-forward" mean?**
>
> "Feed-forward" simply means **data flows in one direction only — from input to output.** There's no looping back, no going in circles. You put numbers in one end, they flow through some math, and come out the other end. That's it. Think of it like a one-way street: traffic only moves forward.

> **Wait, what does "network" mean here?**
>
> A "neural network" (or just "network") is **a system of connected math operations** — multiplications and additions arranged in layers. It's called a "network" because these operations are connected together, like nodes in a web. Don't worry — we'll see the exact math shortly, and it's simpler than it sounds!

So a "feed-forward network" is just **a system of math operations where data flows in one direction.** Each word takes the information it gathered during attention and processes it *independently* — no more talking to other words. It's like after a group discussion, each person goes back to their desk to think privately.

### What You'll Learn

By the end of this chapter, you'll understand:
- The two-stage process: attention (gather) → FFN (process)
- Why we need **non-linearity** (and what that even means — we'll explain it from scratch!)
- What **ReLU** activation does (it's shockingly simple)
- The expand-and-contract architecture (4 → 8 → 4 in our example)
- Why FFN contains ~2/3 of all transformer parameters

### Building on Previous Chapters

In **Chapter 6**, attention allowed words to gather information from each other — a communication mechanism. In **Chapter 7**, causal masking ensured each word could only attend to previous words and itself. But communication alone isn't enough! Now each word needs to **process** what it learned.

**Attention** = gathering context (asking other words "what's relevant to me?")
**Feed-Forward Network** = processing context (each word thinks on its own)

### Where We Are in the Pipeline

```
Input → Embeddings + Positional Encoding
            ↓
    ┌──────────────────────────┐
    │  Multi-Head Attention    │ ← Chapter 6 (with causal mask from Chapter 7)
    └──────────────────────────┘
            ↓
    [Residual + LayerNorm] ← Chapter 9
            ↓
    ┌──────────────────────────┐
    │  Feed-Forward Network    │ ← YOU ARE HERE
    │  ├─ Linear (expand)      │
    │  ├─ ReLU Activation      │
    │  └─ Linear (contract)    │
    └──────────────────────────┘
            ↓
    [Residual + LayerNorm] ← Chapter 9
            ↓
    [Dropout applied throughout] ← Chapter 10
```

**Key insight:** Attention communicates (mixes information between words), FFN thinks (processes each word independently).

---

### The Two-Stage Process: Gather, Then Think

We've just finished attention (Chapter 6) — words gathered information from each other. But gathering information isn't enough! Now each word needs to PROCESS that information.

**Think of it like this:**

**Attention (Chapter 6):** Group discussion
```
In "I love pizza":
  "I" asks everyone: "What's relevant to me?"
  "love" asks everyone: "What's relevant to me?"
  "pizza" asks everyone: "What's relevant to me?"

Result: Each word now has context-enriched information
```

**Feed-Forward Network (This Chapter):** Individual thinking
```
After the group discussion:
  "I" goes to its desk and thinks alone: "Given what I learned, what patterns do I recognize?"
  "love" goes to its desk and thinks alone: "Based on the context, how should I interpret myself?"
  "pizza" goes to its desk and thinks alone: "What conclusions can I draw?"

Result: Each word processes its information independently (no more communication!)
```

**The workplace analogy:**

**During the meeting (Attention):**
- Everyone shares updates
- You ask questions: "How does your work affect mine?"
- You gather information from teammates

**After the meeting (FFN):**
- You go back to your desk
- You think independently: "Based on what I heard, what should I do?"
- Each person processes simultaneously but SEPARATELY
- No more communication — just deep individual thinking

---

### Why Do We Even Need This? (The Non-Linearity Problem)

This is one of the most important ideas in all of deep learning, so let's take it slow.

**"Can't we just use attention over and over?"**

Attention is a **communication** mechanism — it's great at gathering and mixing information from different words. But attention (and the matrix multiplications inside it) is what we call a **linear operation.**

> **Wait, what does "linear" mean?**
>
> A **linear operation** is just **"multiply by some number and add some number."** For example: `output = 3 × input + 2`. If you graph this, you always get a straight line. Linear operations can scale things up, scale things down, and shift them — but they can only ever draw straight lines.

Here's the critical problem: **if you stack linear operations on top of each other, you just get... another linear operation.** It collapses into one step. Watch:

```
Suppose we do two linear operations in a row:

Step 1: multiply by 3        →  y = 3 × input
Step 2: multiply by 5        →  z = 5 × y = 5 × (3 × input) = 15 × input

Two steps collapsed into ONE step: just multiply by 15!
```

A more concrete example:
```
Step 1: y = 2x + 1
Step 2: z = 3y + 4 = 3(2x + 1) + 4 = 6x + 3 + 4 = 6x + 7

Two steps collapsed into ONE step: z = 6x + 7
```

**This means it doesn't matter if you stack 2, 10, or 1,000 linear layers — mathematically, they always collapse into a single linear operation.** You'd never be able to learn complex patterns like "this word is probably a noun because the previous word was 'the'" or "this sentence is sarcastic."

> **Wait, what does "non-linearity" mean then?**
>
> **Non-linearity** is anything that ISN'T a simple "multiply and add." It's a math operation that **bends** the straight line. Non-linear functions can create curves, corners, and conditional behavior. They're what let a network learn complex patterns instead of being limited to straight lines.

**The solution:** We stick a non-linear function BETWEEN the linear layers. This "breaks" the collapsibility and lets the network learn arbitrarily complex patterns!

---

### Meet ReLU: The Simplest Non-Linearity

The non-linear function used in the original transformer is called **ReLU**.

> **Wait, what's an "activation function"?**
>
> An **activation function** is just a rule applied to each number to add complexity. It "decides" how much of a signal should pass through. Every neural network needs at least one activation function, or it's just doing pointless linear math. ReLU is one specific activation function — and it's the simplest one imaginable.

**ReLU** stands for **Rectified Linear Unit** (don't worry about the fancy name). Here's all it does:

**If the number is negative, make it zero. If the number is positive (or zero), keep it as-is.**

That's it. Seriously. The formula is:

$$\text{ReLU}(x) = \max(0, x)$$

This just means: "compare the number to zero, and keep whichever is bigger."

**Examples:**
```
ReLU(5)    = max(0, 5)    = 5    ← Positive? Keep it!
ReLU(2.7)  = max(0, 2.7)  = 2.7  ← Positive? Keep it!
ReLU(0)    = max(0, 0)    = 0    ← Zero? Keep it (zero)!
ReLU(-3)   = max(0, -3)   = 0    ← Negative? Squash to zero!
ReLU(-100) = max(0, -100) = 0    ← Negative? Squash to zero!
ReLU(0.01) = max(0, 0.01) = 0.01 ← Positive? Keep it!
```

**The bouncer analogy:** ReLU is like a bouncer at a club that only lets positive numbers through. Negative numbers? Rejected at the door and turned into zero.

> **Wait, why does this simple thing matter so much?**
>
> Because this tiny rule — "zero out negatives" — is NON-linear! It creates a "corner" at zero (a bend, not a straight line). And that's all you need to break the collapsibility of stacked linear layers. With ReLU in between, stacking layers actually gives you more power. Without it, adding more layers is completely pointless.

---

### The Architecture: Expand, Then Contract

Now let's put it all together. The FFN does three things in sequence:

1. **Expand** (make the representation bigger)
2. **Apply ReLU** (zero out negatives)
3. **Contract** (shrink back to original size)

But first, we need to understand what "expand" and "contract" mean, and that requires understanding some building blocks.

#### What Is a "Linear Layer"?

> **Wait, what's a "linear layer" / "linear transformation"?**
>
> A **linear layer** does one thing: **multiply each input number by a weight and add a bias.** That's it.
>
> - **Weights** are just numbers that the model has learned. They're called "weights" because they determine how much each input matters.
> - **A bias** is **an extra number added after the multiplication, like a starting offset.** Think of it as a head start.
>
> Simple example with one input and one output:
> ```
> input = 3
> weight = 2
> bias = 1
> output = (3 × 2) + 1 = 7
> ```

When we have MULTIPLE inputs and MULTIPLE outputs, we organize the weights into a grid called a **weight matrix.**

> **Wait, what's a "weight matrix"?**
>
> A **matrix** is just a **grid of numbers** — like a spreadsheet or a table with rows and columns. A **weight matrix** is a grid where every number is a learned weight. We use the grid format because it's a compact way to write "multiply each input by its corresponding weight" for many inputs and outputs simultaneously.
>
> Example of a 2×3 matrix (2 rows, 3 columns):
> ```
> [ 0.5  0.3  -0.2 ]
> [ 0.1  -0.4  0.7 ]
> ```
> That's 6 numbers arranged in a grid. Each number is a weight that the model learned during training.

#### What Are "Parameters"?

> **Wait, what are "parameters"?**
>
> **Parameters** are **all the numbers the model adjusts during learning** — this includes every weight in every weight matrix, and every bias value. When people say a model has "175 billion parameters" (like GPT-3), they mean there are 175 billion individual numbers that were tuned during training to make the model work well.

#### The Expand-and-Contract Pattern

Now for the key architectural idea. The FFN takes each word's representation (a list of numbers) and:

1. **Expands** it — makes the list BIGGER (more numbers)
2. Applies ReLU
3. **Contracts** it — shrinks the list back to its original size

> **Wait, why expand and then contract? Why not just keep the same size?**
>
> Think of it like **brainstorming widely, then narrowing down to the key ideas:**
>
> - **Expand (brainstorm):** You spread out your thinking into a larger space. You write down LOTS of ideas, intermediate thoughts, possible patterns — more than you'll ultimately keep. This bigger space gives you "room to think."
> - **Contract (narrow down):** You summarize all that thinking back into a compact form. Only the most important insights survive.
>
> Another analogy: it's like **breathing in and out.** You breathe IN a big lungful of air (expand), your body processes the oxygen (ReLU), and you breathe OUT (contract) — same size as before, but the processing happened in the larger space.

> **Wait, what's "d_ff" or "hidden dimension"?**
>
> **d_ff** (sometimes written $d_{ff}$) is the **number of values in the expanded middle layer** — the size of that "brainstorming space." In real transformers, it's typically 4× the input size. So if each word is represented by 6 numbers, the hidden dimension is 6 × 4 = 24. In our tiny example below, we'll use an input of 4 and expand to 8 (which is 2× — keeping it small so we can show every number!).

---

### The Complete Formula

Here's the formula for the entire FFN:

**Plain English:** Take the input, multiply by the first weight matrix, add the first bias, apply ReLU (zero out negatives), multiply by the second weight matrix, add the second bias. Done!

**Formula:**
$$\text{FFN}(x) = \text{ReLU}(x\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2$$

Where:
- $x$ = input vector (the word's representation after attention)
- $\mathbf{W}_1$ = first weight matrix (expands the representation)
- $\mathbf{b}_1$ = first bias vector (offset after expansion)
- $\text{ReLU}$ = zero out all negatives
- $\mathbf{W}_2$ = second weight matrix (contracts back down)
- $\mathbf{b}_2$ = second bias vector (offset after contraction)

Let's see this with ACTUAL numbers now.

---

### Complete Tiny Example: Every Single Step

We're going to trace through the FFN for the word **"pizza"** from our "I love pizza" example. To keep things visible, we'll use **4 input numbers expanding to 8**, instead of the real transformer's 6→24 (same idea, smaller numbers).

**Setup:**
- Input size: **4** (each word is represented by 4 numbers)
- Hidden size (d_ff): **8** (we expand to 8 numbers — that's 2×)
- Output size: **4** (we shrink back to 4 numbers)

Let's say after attention, the word "pizza" is represented by this vector:

$$x_{\text{pizza}} = [0.5,\ -0.3,\ 0.8,\ 0.1]$$

(These 4 numbers encode everything the model currently "knows" about "pizza" in this context, after attention gathered information from "I" and "love".)

---

#### Step 1: Expand — Multiply by $\mathbf{W}_1$ (4×8 matrix) and add $\mathbf{b}_1$

The first weight matrix $\mathbf{W}_1$ has **4 rows and 8 columns** (4 inputs → 8 outputs):

$$
\mathbf{W}_1 = \begin{bmatrix}
 0.2 &  0.5 & -0.3 &  0.1 &  0.4 & -0.2 &  0.6 &  0.3 \\
-0.1 &  0.3 &  0.7 & -0.4 &  0.2 &  0.5 & -0.3 &  0.1 \\
 0.4 & -0.2 &  0.1 &  0.6 & -0.1 &  0.3 &  0.2 & -0.5 \\
 0.3 &  0.1 & -0.5 &  0.2 &  0.6 & -0.1 &  0.4 &  0.2
\end{bmatrix}
$$

The first bias vector $\mathbf{b}_1$ has **8 values** (one for each output):

$$\mathbf{b}_1 = [0.1,\ 0.0,\ -0.1,\ 0.2,\ 0.0,\ 0.1,\ -0.2,\ 0.1]$$

**How does this multiplication work?** For each of the 8 output values, we take our 4 input numbers, multiply each one by the corresponding weight in that column, and add them all up. Then we add the bias.

Let's compute each of the 8 hidden values:

**Hidden value $h_1$** (using column 1 of $\mathbf{W}_1$: $[0.2, -0.1, 0.4, 0.3]$):

$$
\begin{align}
h_1 &= (0.5)(0.2) + (-0.3)(-0.1) + (0.8)(0.4) + (0.1)(0.3) + \text{bias}_{1} \\
    &= 0.10 + 0.03 + 0.32 + 0.03 + 0.1 \\
    &= 0.58
\end{align}
$$

**Hidden value $h_2$** (using column 2: $[0.5, 0.3, -0.2, 0.1]$):

$$
\begin{align}
h_2 &= (0.5)(0.5) + (-0.3)(0.3) + (0.8)(-0.2) + (0.1)(0.1) + 0.0 \\
    &= 0.25 - 0.09 - 0.16 + 0.01 + 0.0 \\
    &= 0.01
\end{align}
$$

**Hidden value $h_3$** (using column 3: $[-0.3, 0.7, 0.1, -0.5]$):

$$
\begin{align}
h_3 &= (0.5)(-0.3) + (-0.3)(0.7) + (0.8)(0.1) + (0.1)(-0.5) + (-0.1) \\
    &= -0.15 - 0.21 + 0.08 - 0.05 - 0.1 \\
    &= -0.43
\end{align}
$$

**Hidden value $h_4$** (using column 4: $[0.1, -0.4, 0.6, 0.2]$):

$$
\begin{align}
h_4 &= (0.5)(0.1) + (-0.3)(-0.4) + (0.8)(0.6) + (0.1)(0.2) + 0.2 \\
    &= 0.05 + 0.12 + 0.48 + 0.02 + 0.2 \\
    &= 0.87
\end{align}
$$

**Hidden value $h_5$** (using column 5: $[0.4, 0.2, -0.1, 0.6]$):

$$
\begin{align}
h_5 &= (0.5)(0.4) + (-0.3)(0.2) + (0.8)(-0.1) + (0.1)(0.6) + 0.0 \\
    &= 0.20 - 0.06 - 0.08 + 0.06 + 0.0 \\
    &= 0.12
\end{align}
$$

**Hidden value $h_6$** (using column 6: $[-0.2, 0.5, 0.3, -0.1]$):

$$
\begin{align}
h_6 &= (0.5)(-0.2) + (-0.3)(0.5) + (0.8)(0.3) + (0.1)(-0.1) + 0.1 \\
    &= -0.10 - 0.15 + 0.24 - 0.01 + 0.1 \\
    &= 0.08
\end{align}
$$

**Hidden value $h_7$** (using column 7: $[0.6, -0.3, 0.2, 0.4]$):

$$
\begin{align}
h_7 &= (0.5)(0.6) + (-0.3)(-0.3) + (0.8)(0.2) + (0.1)(0.4) + (-0.2) \\
    &= 0.30 + 0.09 + 0.16 + 0.04 - 0.2 \\
    &= 0.39
\end{align}
$$

**Hidden value $h_8$** (using column 8: $[0.3, 0.1, -0.5, 0.2]$):

$$
\begin{align}
h_8 &= (0.5)(0.3) + (-0.3)(0.1) + (0.8)(-0.5) + (0.1)(0.2) + 0.1 \\
    &= 0.15 - 0.03 - 0.40 + 0.02 + 0.1 \\
    &= -0.16
\end{align}
$$

**Result after expansion (all 8 hidden values):**

$$\text{hidden} = [0.58,\ 0.01,\ -0.43,\ 0.87,\ 0.12,\ 0.08,\ 0.39,\ -0.16]$$

We started with 4 numbers and now have 8! We've "expanded" into a bigger representation. This bigger space is our "brainstorming room" — more dimensions to work with before we narrow back down.

---

#### Step 2: Apply ReLU (zero out negatives)

Now we apply ReLU to each of the 8 values. Remember the rule: **negative → zero, positive → keep it.**

$$
\begin{align}
\text{ReLU}(0.58)  &= 0.58  \quad \text{✓ positive, keep} \\
\text{ReLU}(0.01)  &= 0.01  \quad \text{✓ positive, keep} \\
\text{ReLU}(-0.43) &= 0     \quad \text{✗ negative, squash to zero} \\
\text{ReLU}(0.87)  &= 0.87  \quad \text{✓ positive, keep} \\
\text{ReLU}(0.12)  &= 0.12  \quad \text{✓ positive, keep} \\
\text{ReLU}(0.08)  &= 0.08  \quad \text{✓ positive, keep} \\
\text{ReLU}(0.39)  &= 0.39  \quad \text{✓ positive, keep} \\
\text{ReLU}(-0.16) &= 0     \quad \text{✗ negative, squash to zero}
\end{align}
$$

**Result after ReLU:**

$$\text{after\_relu} = [0.58,\ 0.01,\ 0,\ 0.87,\ 0.12,\ 0.08,\ 0.39,\ 0]$$

Notice what happened: 2 out of 8 values got zeroed out! This creates what's called **sparsity** — some "neurons" are active (positive) and some are shut off (zero). Different inputs will activate different neurons. This is actually a feature, not a bug:
- Different inputs activate different patterns (specialization)
- The network learns WHICH values to keep and which to kill for each situation
- It's like the network saying "for 'pizza', features 3 and 8 aren't relevant, so I'll ignore them"

---

#### Step 3: Contract — Multiply by $\mathbf{W}_2$ (8×4 matrix) and add $\mathbf{b}_2$

Now we take our 8 values and compress them back to 4. The second weight matrix $\mathbf{W}_2$ has **8 rows and 4 columns** (8 inputs → 4 outputs):

$$
\mathbf{W}_2 = \begin{bmatrix}
 0.3 & -0.1 &  0.2 &  0.4 \\
 0.1 &  0.5 & -0.3 &  0.2 \\
-0.2 &  0.3 &  0.4 & -0.1 \\
 0.5 &  0.2 & -0.1 &  0.3 \\
-0.3 &  0.4 &  0.1 &  0.6 \\
 0.2 & -0.2 &  0.5 & -0.3 \\
 0.4 &  0.1 &  0.3 & -0.2 \\
-0.1 &  0.6 & -0.4 &  0.1
\end{bmatrix}
$$

The second bias vector $\mathbf{b}_2$ has **4 values**:

$$\mathbf{b}_2 = [0.05,\ -0.1,\ 0.0,\ 0.15]$$

Now we multiply. Remember, two of our values are zero (positions 3 and 8), so those rows of $\mathbf{W}_2$ contribute nothing — the zeros wipe them out! This is one reason ReLU's sparsity is computationally useful.

**Output value $o_1$** (using column 1 of $\mathbf{W}_2$: $[0.3, 0.1, -0.2, 0.5, -0.3, 0.2, 0.4, -0.1]$):

$$
\begin{align}
o_1 &= (0.58)(0.3) + (0.01)(0.1) + (0)(-0.2) + (0.87)(0.5) \\
    &\quad + (0.12)(-0.3) + (0.08)(0.2) + (0.39)(0.4) + (0)(-0.1) + 0.05 \\
    &= 0.174 + 0.001 + 0 + 0.435 - 0.036 + 0.016 + 0.156 + 0 + 0.05 \\
    &= 0.796
\end{align}
$$

**Output value $o_2$** (using column 2: $[-0.1, 0.5, 0.3, 0.2, 0.4, -0.2, 0.1, 0.6]$):

$$
\begin{align}
o_2 &= (0.58)(-0.1) + (0.01)(0.5) + (0)(0.3) + (0.87)(0.2) \\
    &\quad + (0.12)(0.4) + (0.08)(-0.2) + (0.39)(0.1) + (0)(0.6) + (-0.1) \\
    &= -0.058 + 0.005 + 0 + 0.174 + 0.048 - 0.016 + 0.039 + 0 - 0.1 \\
    &= 0.092
\end{align}
$$

**Output value $o_3$** (using column 3: $[0.2, -0.3, 0.4, -0.1, 0.1, 0.5, 0.3, -0.4]$):

$$
\begin{align}
o_3 &= (0.58)(0.2) + (0.01)(-0.3) + (0)(0.4) + (0.87)(-0.1) \\
    &\quad + (0.12)(0.1) + (0.08)(0.5) + (0.39)(0.3) + (0)(-0.4) + 0.0 \\
    &= 0.116 - 0.003 + 0 - 0.087 + 0.012 + 0.040 + 0.117 + 0 + 0.0 \\
    &= 0.195
\end{align}
$$

**Output value $o_4$** (using column 4: $[0.4, 0.2, -0.1, 0.3, 0.6, -0.3, -0.2, 0.1]$):

$$
\begin{align}
o_4 &= (0.58)(0.4) + (0.01)(0.2) + (0)(-0.1) + (0.87)(0.3) \\
    &\quad + (0.12)(0.6) + (0.08)(-0.3) + (0.39)(-0.2) + (0)(0.1) + 0.15 \\
    &= 0.232 + 0.002 + 0 + 0.261 + 0.072 - 0.024 - 0.078 + 0 + 0.15 \\
    &= 0.615
\end{align}
$$

**Final FFN output for "pizza":**

$$\text{FFN}(x_{\text{pizza}}) = [0.796,\ 0.092,\ 0.195,\ 0.615]$$

---

#### The Full Journey at a Glance

Let's see everything "pizza" went through:

```
INPUT (from attention):  [0.50, -0.30,  0.80,  0.10]    ← 4 numbers

    ↓ Multiply by W₁ (4×8) + bias₁

EXPANDED (hidden layer): [0.58,  0.01, -0.43,  0.87,  0.12,  0.08,  0.39, -0.16]  ← 8 numbers

    ↓ ReLU (zero out negatives)

AFTER ReLU:              [0.58,  0.01,  0,     0.87,  0.12,  0.08,  0.39,  0]      ← 8 numbers (2 zeroed!)

    ↓ Multiply by W₂ (8×4) + bias₂

OUTPUT:                  [0.796, 0.092, 0.195, 0.615]   ← back to 4 numbers!
```

We started with 4 numbers and ended with 4 numbers, but the numbers CHANGED. The FFN transformed the representation — it "thought about" the input and produced a refined version.

> **Wait, what actually happened to the meaning?**
>
> The FFN didn't just shuffle numbers randomly. Through training, the weights in $\mathbf{W}_1$ and $\mathbf{W}_2$ have been learned so that this transformation does something useful — like recognizing that "pizza" in the context of "I love ___" is a food item that someone has positive feelings about. The expand-contract with ReLU lets the network compute non-linear features (conditional patterns) that a single linear layer could never capture.

---

### The Architecture in Real Transformers

Our tiny example used 4→8→4. Real transformers use much bigger numbers:

**Hyperparameters (the numbers you choose before training):**
- Input: $d_{\text{model}} = 6$ (in our course's running example) or 12,288 (GPT-3)
- Hidden: $d_{ff} = 4 \times d_{\text{model}}$ typically, so 24 (our course) or 49,152 (GPT-3)
- Output: $d_{\text{model}}$ again (same as input)

**Why specifically 4×?** This was found through experimentation to be the sweet spot:
- Too small (2×): Not enough room to "brainstorm" — limited computational capacity
- Too large (16×): Wastes memory and computation for diminishing returns
- 4× is the "Goldilocks" value that balances capacity with efficiency

**Fun fact: The FFN holds most of a transformer's knowledge!** About **2/3 of all parameters** in a transformer live inside the FFN layers. In GPT-3:
- Attention mechanisms: ~58 billion parameters
- FFN layers: ~117 billion parameters

The FFN is where most of the "knowledge" and "reasoning" capacity lives!

---

### Why FFN After Attention? The Complete Picture

The attention and feed-forward layers serve complementary roles:

| | **Attention** | **FFN** |
|---|---|---|
| **Purpose** | Communication | Processing |
| **What it does** | Words share info with each other | Each word thinks on its own |
| **Analogy** | Group meeting | Solo desk work |
| **Operates on** | All words at once (they interact) | Each word independently (no interaction) |
| **Math type** | Mostly linear (weighted averaging) | Non-linear (thanks to ReLU) |
| **Key ability** | "What did others say?" | "What patterns do I recognize?" |

This two-stage process — gather then process — repeats at every layer, with each layer building more sophisticated understanding:
- **Early layers** might gather basic grammatical information and process it to recognize parts of speech
- **Later layers** gather semantic relationships and process them to understand abstract concepts and reasoning

**Modern variations:** While we use simple ReLU activation, newer transformers experiment with more sophisticated activation functions:
- **GLU (Gated Linear Units):** Uses one linear layer to gate (control) another
- **SwiGLU:** A smoother version of ReLU combined with gating
- **GeGLU:** Uses GELU (a bell-curve-shaped alternative to ReLU) with gating

These variants often improve performance, but the core idea — expand to a higher dimension, apply non-linearity, contract back — remains the same in all of them.

---

### Chapter Summary

**Key Concepts:**
- **Feed-forward network**: A system of math operations where data flows in one direction only. Each word processes its information independently after attention
- **Two-stage process**: Attention gathers context (group meeting), FFN processes it (solo desk work)
- **Non-linearity**: Without it, stacking layers is pointless — multiple linear layers always collapse into one. ReLU provides the essential non-linearity
- **ReLU activation**: $\max(0, x)$ — if negative, make it zero; if positive, keep it. Simple but effective
- **Expand-and-contract**: Input → bigger hidden layer (brainstorming space) → back to input size (key ideas). Typically 4× expansion
- **Parameters**: The FFN contains ~2/3 of all transformer parameters — it's where most knowledge lives

**Remember:**
- Attention = communication between words (gathering)
- FFN = processing at each word (thinking)
- The 4× expansion ($d_{ff} = 4 \times d_{\text{model}}$) gives "room to think"
- Position-independent: each word processes separately using the same FFN weights
- ReLU creates sparsity — different inputs activate different neurons

### What's Next?

We've built the two core processing steps of a transformer block: attention (gather) and FFN (think). But how do we stack 96 of these blocks without the signal degrading into noise? In **Chapter 9: Residual Connections & Layer Normalization**, we'll learn the two techniques that make deep stacking possible — shortcut highways that preserve gradients and normalization that keeps numbers stable.

---

**Course navigation:** [Previous: Chapter 7 - Causal Masking](chapter-07-causal-masking.md) | [Next: Chapter 9 - Residual Connections & Layer Normalization](chapter-09-residual-connections-layer-normalization.md)
