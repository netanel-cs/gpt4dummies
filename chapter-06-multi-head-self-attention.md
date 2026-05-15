## Chapter 6: Multi-Head Self-Attention (The Heart)

Self-attention is the single innovation that made transformers revolutionary. While previous architectures processed words one at a time or in fixed windows, attention lets every word in a sentence communicate with every other word simultaneously. This chapter walks through the full mechanism — from intuition to actual math with real numbers — so you'll understand exactly how words "talk" to each other and decide who's important. By the end, you'll be able to trace a number from raw embedding all the way to context-enriched output by hand.

**Don't panic about the math.** We'll explain every single concept before we use it, show you what's happening with tiny numbers, and give you analogies along the way. If you understood the previous chapters, you can understand this one.

### What You'll Learn

By the end of this chapter, you'll understand:
- How attention allows words to communicate and gather context from each other
- Why we need Query, Key, and Value transformations
- How dot products measure similarity between words
- Why multi-head attention provides multiple specialized perspectives
- The complete mathematical process from embeddings to attention output

### Building on Previous Chapters

In **Chapter 5**, we added positional encoding to give each word position-aware representations. Now our word vectors know both **what** they are and **where** they are. But they still exist in isolation — "I", "love", and "pizza" don't know anything about each other yet. This chapter solves that problem by allowing words to communicate and build contextual understanding.

> **Quick recap of what you already know:**
> - Words get converted into **vectors** (lists of numbers) — that was Chapter 4
> - Position information gets added so the model knows word order — that was Chapter 5
> - Each word is now represented by a list of 6 numbers (in our small example) that encode both meaning and position
> - But each word's list of numbers only knows about *itself* — words haven't "talked" to each other yet

### Where We Are in the Pipeline

```
Input text: "I love pizza"
    ↓
[Chapter 4] Word Embeddings: Convert words to vectors
    ↓
[Chapter 5] Positional Encoding: Add position information
    ↓
[Chapter 6] ← YOU ARE HERE: Multi-Head Self-Attention
    Words communicate and gather context
    ↓
[Chapter 7] Causal Masking: Prevent looking at future words
    ↓
[Chapter 8] Feed-Forward Network: Process information
    ↓
[Chapter 9] Residual Connections & Layer Norm: Stabilize signal
    ↓
[Chapter 10] Dropout: Regularization for robust training
    ↓
... (stacking, output, training)
    ↓
Final prediction
```

In a transformer, this attention mechanism is the **heart** of the architecture — it's what allows the model to understand relationships, resolve pronouns, and build deep contextual understanding.

---

## Part 1: Understanding the Core Concept

### The Communication Problem

We now have three position-aware word vectors for "I love pizza":
```
"I":     [0.01, 0.80, 0.30, 1.15, -0.05, 1.11]
"love":  [0.44, 1.14, 0.05, 1.25,  0.90, 0.70]
"pizza": [1.81, -0.52, -0.11, 0.20,  0.50, 1.75]
```

Each word is a list of 6 numbers. These numbers encode the word's meaning plus its position in the sentence.

**But there's still a problem!** Each word only knows about ITSELF. The vector for "I" contains information about the word "I" and its position, but it doesn't know anything about "love" or "pizza". They're like people standing next to each other but not talking!

For true understanding, words need to LOOK AT each other and exchange information:
- "I" needs to understand what action it's performing ("love")
- "love" needs to know who's doing the loving ("I") and what's being loved ("pizza")
- "pizza" needs to know it's the object being loved

**This is what attention does:** It allows words to communicate and update their representations based on context!

### Real-World Examples of Why This Matters

**Example 1: Pronoun Resolution**
```
"The cat slept because it was tired."
```

The word "it" needs to figure out: "What does 'it' refer to?" By looking at all other words:
- "The" — not a referent
- "cat" — YES! This is a noun that "it" likely refers to
- "slept" — a verb, not a referent
- "because" — a conjunction, not a referent
- "was" — a verb, not a referent
- "tired" — an adjective, not a referent

Through attention, "it" learns to pay most attention to "cat"!

**Example 2: Understanding Relationships**
```
"The chef cooked the pasta."
```

- "chef" needs to know it's the **doer** (subject)
- "cooked" needs to know who's doing it ("chef") and what's being cooked ("pasta")
- "pasta" needs to know it's the **thing being acted upon** (object)

Attention allows each word to gather this contextual information!

**Example 3: Modifier Relationships**
```
"The delicious homemade pizza"
```

- "pizza" needs to know that "delicious" and "homemade" are describing IT
- "delicious" and "homemade" need to know they're modifying "pizza"

Without attention, these words are isolated islands. With attention, they form a connected understanding!

> **Author's note:** In this chapter, we're temporarily letting words look across the whole sentence so you can understand how attention works mathematically. In the next chapter (Chapter 7), we'll learn about **causal masking** — the rule that prevents words from looking at future words. This is the **decoder-only** constraint that makes transformers like GPT able to generate text one word at a time.

### The Dating App Analogy (Understanding Weighted Attention)

Before diving into math, let's use a really intuitive analogy that shows EXACTLY how attention works: a dating app!

**Imagine you're on a dating app looking for a match.** Each profile has:
- A **headline/bio** (the Key) — what they advertise about themselves
- Their **full profile** (the Value) — all their actual information
- Your **preferences** (the Query) — what you're looking for

**Let's say you're looking for someone who:**
- Likes pizza (very important to you!)
- Wants to get married someday (EXTREMELY important — deal breaker!)
- Enjoys hiking (nice to have)

**You see three profiles:**

**Profile A: Alex**
- Headline (Key): "Pizza lover, enjoys hiking, wants marriage soon"
- Your compatibility score with headline: 95% (matches almost everything!)
- Full profile (Value): [Detailed info about Alex's life, interests, personality]

**Profile B: Blake**
- Headline (Key): "Pizza enthusiast, loves adventure sports, not interested in marriage"
- Your compatibility score with headline: 70% (matches some things)
- Full profile (Value): [Detailed info about Blake's life, interests, personality]

**Profile C: Casey**
- Headline (Key): "Prefers sushi, wants to settle down and marry"
- Your compatibility score with headline: 45% (matches marriage but not food)
- Full profile (Value): [Detailed info about Casey's life, interests, personality]

**Now here's the KEY insight about weighted attention:**

**Step 1: Compute compatibility scores** (how well do their Keys match your Query?)
```
Alex:  95% - loves pizza ✓, hiking ✓, wants marriage ✓
Blake: 70% - loves pizza ✓, adventure ✓, no marriage ✗
Casey: 45% - likes different food ✗, wants marriage ✓
```

**Step 2: But wait! Not all preferences are equally important to you!**

You assign weights to your preferences:
- Likes pizza: weight = 1.0 (important)
- Wants marriage: weight = 10.0 (SUPER important — deal breaker!)
- Enjoys hiking: weight = 0.5 (nice to have)

**Step 3: Recalculate with weighted preferences**

**Alex:**
```
Pizza: YES (1.0 × high score)
Marriage: YES (10.0 × high score) ← HUGE boost!
Hiking: YES (0.5 × high score)
Weighted score: 95 (very high!)
```

**Blake:**
```
Pizza: YES (1.0 × high score)
Marriage: NO (10.0 × zero!) ← HUGE penalty!
Adventure: YES (0.5 × high score)
Weighted score: 15 (dramatically lower!)
```

**Casey:**
```
Pizza: NO (1.0 × low score)
Marriage: YES (10.0 × high score) ← HUGE boost!
Hiking: NO (0.5 × low score)
Weighted score: 55 (moderate)
```

**Final attention distribution** (after softmax — we'll explain softmax soon, but for now just think of it as "turn scores into percentages that add up to 100%"):
```
Alex:  80% ← You'll spend most time reading this profile!
Casey: 18% ← Some attention here
Blake: 2%  ← Barely any attention
```

**Step 4: Extract information (weighted combination of Values)**

You don't just read one profile — you read ALL profiles, but spend time proportional to attention:
```
What you learn = 
  80% × Alex's full profile +
  18% × Casey's full profile +
  2% × Blake's full profile
```

You'll learn MOSTLY about Alex (80%), a bit about Casey (18%), and barely anything about Blake (2%).

**THIS IS EXACTLY WHAT ATTENTION DOES!**

- **Query**: What information is this word looking for?
- **Key**: How does each word advertise itself?
- **Scores**: Compatibility between Query and each Key
- **Weights**: Some features matter more than others!
- **Values**: The actual information each word contains
- **Output**: Weighted combination — mostly influenced by high-attention words

### The Asymmetric Attention: The Celebrity-Fan Relationship

**Here's another crucial insight:** Attention is **directional** (not symmetric)!

**Example:** You're a huge Beyoncé fan.

**Your perspective:**
- Your Query: "I want to know everything about Beyoncé!"
- You see Beyoncé's Key: "I'm Beyoncé — singer, performer, icon"
- Your attention score to Beyoncé: 99% (you're obsessed!)
- You extract information from Beyoncé's Value: [All her music, style, achievements]

**You attend to Beyoncé with 99% attention!**

**But from Beyoncé's perspective:**
- Her Query: "Who are the important people in my professional circle?"
- She sees your Key: "I'm a fan from nowhere"
- Her attention score to you: 0.001% (she has millions of fans!)
- She barely notices you exist

**She attends to you with 0.001% attention!**

**The matrix is ASYMMETRIC:**
```
         Beyoncé    You
You      [99%,      1%    ] ← You attend mostly to Beyoncé
Beyoncé  [0.001%,   99.999%] ← She attends mostly to herself/important people
```

**In transformers, the same thing happens!**

In "The famous chef cooked pasta":
- "chef" might attend strongly to "famous" (it's describing me!)
- But "famous" might attend more to "chef" than vice versa
- They don't pay equal attention to each other!

Each word has its own Query (what it's looking for), so attention is directional!

### The Library Analogy (Another Perspective)

Let's use one more analogy to cement the concept. Imagine you're at a library researching Italian cooking.

**You (the Query):** "I'm looking for information about Italian cooking."

You walk past shelves. Each book has a title visible on its spine (the Key):
- Book 1: "Italian Pasta Recipes" ← **Very relevant!** Your query matches this key strongly.
- Book 2: "French Wine Guide" ← Somewhat relevant (both about food, both European)
- Book 3: "Quantum Physics" ← Not relevant at all
- Book 4: "Italian Travel Guide" ← Moderately relevant (Italian, but not cooking)
- Book 5: "Mexican Cooking" ← Moderately relevant (cooking, but not Italian)

**Your attention naturally focuses on Book 1** because its title (Key) matches your interest (Query) most closely!

You pull out Book 1 and read its content (the Value). You might also glance at Books 2, 4, and 5 for supplementary information, but spend most time on Book 1.

**The key insight:** The actual information you extract (Value) comes from the books you paid attention to, based on how well their title (Key) matched what you wanted (Query).

**Now here's the beautiful part:** EVERY word in the sentence does this simultaneously!

In "I love pizza":
- "I" asks: "Who or what am I related to in this sentence?"
- "love" asks: "What's the subject doing this action? What's the object receiving it?"
- "pizza" asks: "What action is being done to me? Who's doing it?"

Each word looks at ALL other words (including itself!) and decides how much attention to pay to each one!

### The Three Components: Query, Key, Value

Let's break down these three mysterious terms:

**Query (Q): "What am I looking for?"**
- This is the question each word asks
- It's like a search query you type into Google
- Example: When "it" in "The cat slept because it was tired" creates its Query, it's asking "What noun do I refer to?"

**Key (K): "What information do I offer?"**
- This is how each word advertises itself
- It's like the title of a book or a headline
- Example: "cat" broadcasts Key information saying "I'm a noun, I'm an animal, I could be a referent"

**Value (V): "What is my actual content?"**
- This is the actual information a word contains
- It's like the content inside the book
- Example: "cat" has Value information containing its full semantic meaning

**Critical insight:** Query, Key, and Value are ALL derived from the same word embedding, but through DIFFERENT transformations (different weight matrices — we'll explain what those are in Part 3!). It's like looking at the same word through three different lenses:
- Q lens: "What does this word need?"
- K lens: "What does this word advertise?"
- V lens: "What information does this word contain?"

### The Attention Process (High-Level Overview)

Here's what happens for EACH word (we'll use "I" as example):

**Step 1: Create Q, K, V for all words**
```
"I" creates:     Q_I, K_I, V_I
"love" creates:  Q_love, K_love, V_love
"pizza" creates: Q_pizza, K_pizza, V_pizza
```

**Step 2: "I" computes attention scores**
```
"I" compares its Query with everyone's Keys:
- How similar is Q_I to K_I? (How much should I attend to myself?)
- How similar is Q_I to K_love? (How much should I attend to "love"?)
- How similar is Q_I to K_pizza? (How much should I attend to "pizza"?)
```

**Step 3: Convert scores to probabilities**
```
Raw scores: [0.15, 0.42, 0.89]
After softmax: [19%, 31%, 50%]  ← These sum to 100%!
```

**Step 4: Create weighted combination of Values**
```
New representation of "I" = 
  19% × V_I + 31% × V_love + 50% × V_pizza
```

**Result:** The word "I" now has an UPDATED representation that incorporates information from all words (but mostly from "pizza" since it got 50% attention)!

**And here's the magic:** This happens for ALL words SIMULTANEOUSLY!
- "I" updates by looking at everyone
- "love" updates by looking at everyone  
- "pizza" updates by looking at everyone

All at the same time, in parallel! That's why transformers are so fast!

---

## Part 2: Multi-Head Attention (Why Multiple Perspectives?)

Before we dive into calculations, we need to understand a crucial design decision: **Why do we have multiple attention heads?**

### The Problem with Single-Head Attention

Imagine if you only had ONE attention mechanism. That single mechanism would have to learn:
- Grammatical relationships (subject-verb-object)
- Semantic relationships (synonyms, antonyms)
- Long-range dependencies (pronoun references)
- Modifier relationships (adjectives to nouns)
- Temporal relationships (before/after)
- Causal relationships (because/therefore)
- ... and many more!

That's asking one mechanism to do TOO MUCH! It would be like having one employee responsible for sales, marketing, engineering, customer support, and accounting all at once!

### The Solution: Multiple Attention Heads

**Key insight:** Different attention heads can specialize in different types of relationships!

Think of it like **having multiple people read the same sentence, each looking for something different:**
- **Person 1 (Head 1)** reads "I love pizza" and focuses on: "Who is doing what?" → connects "I" with "love"
- **Person 2 (Head 2)** reads "I love pizza" and focuses on: "What is being described?" → connects "love" with "pizza"

Each person notices different patterns, and together they build complete understanding!

**In our example** ($d_{\text{model}} = 6$, 2 heads):
- **Head 1** might learn: "Connect subjects to their verbs and objects" (grammatical structure)
- **Head 2** might learn: "Connect modifiers to what they modify" (descriptive relationships)

**In GPT-3** (96 heads!):
- Head 1 might focus on: Pronouns finding their referents
- Head 2 might focus on: Adjectives finding nouns
- Head 3 might focus on: Verbs finding subjects
- Head 4 might focus on: Understanding negation
- Head 5 might focus on: Numerical relationships
- ...and 91 more specialized patterns!

**The camera crew analogy:** Think of a news team covering a story:
- Camera 1: Wide shot showing the big picture
- Camera 2: Close-up of the main speaker
- Camera 3: Audience reactions
- Camera 4: Background context

Each camera has a different perspective. The final news segment combines all perspectives for complete understanding!

### How Multi-Head Attention Works

**Hyperparameters for our example:**

> **Wait, what's a "hyperparameter"?** A hyperparameter is a setting that *we* (the humans) choose before training. It's not something the model learns — it's something we decide. Think of it like choosing the number of floors in a building before construction begins. The building doesn't "decide" how many floors it has — the architect does.

- **Number of heads:** $h = 2$ (GPT-3 uses 96)
- **Head dimension:** $d_k = d_{\text{model}} / h = 6 / 2 = 3$

> **Wait, what does that mean?** Each of our word vectors has 6 numbers. We're splitting those 6 numbers between 2 heads, so each head gets to work with 3 numbers. It's like splitting a deck of 6 cards into 2 hands of 3 cards each.

**Each head works independently on different dimensions:**

> **What's a "dimension" here?** Remember, each word is represented by a list of 6 numbers (like `[0.01, 0.80, 0.30, 1.15, -0.05, 1.11]`). Each number in that list is one "dimension." So dimension 0 is the first number (0.01), dimension 1 is the second (0.80), and so on. "Dimensions" just means "how many numbers are in the list."

- **Head 1:** Uses dimensions [0, 1, 2] of each word (the first 3 numbers)
- **Head 2:** Uses dimensions [3, 4, 5] of each word (the last 3 numbers)

**Why split dimensions?** This forces each head to use different information! Head 1 looks at one aspect of the word meanings (the first 3 numbers), Head 2 looks at different aspects (the last 3 numbers). This encourages diversity in what they learn!

**Dividing our vectors:**

```
"I":     [0.01, 0.80, 0.30, | 1.15, -0.05, 1.11]
          ︸─────────────────︷  ︸──────────────────︷
              Head 1                 Head 2

"love":  [0.44, 1.14, 0.05, | 1.25,  0.90, 0.70]
          ︸─────────────────︷  ︸──────────────────︷
              Head 1                 Head 2

"pizza": [1.81, -0.52, -0.11, | 0.20,  0.50, 1.75]
          ︸──────────────────︷  ︸──────────────────︷
              Head 1                 Head 2
```

**The complete process:**
1. Head 1 computes attention using dimensions [0,1,2] → produces 3 numbers of output for each word
2. Head 2 computes attention using dimensions [3,4,5] → produces 3 numbers of output for each word
3. **Concatenate** (join/glue together): Stick the outputs back together → 6 numbers of output for each word
4. **Project** (transform): Mix the concatenated heads through a final transformation

**Why is this brilliant?**
- ✓ Each head can specialize
- ✓ Forces diversity (different input dimensions)
- ✓ Still combines into one coherent representation
- ✓ Parallelizable (all heads compute simultaneously)

**Computational Efficiency Note:**

An important detail: Having $h=2$ heads of size $d_k=3$ (total 6 dimensions) uses roughly the SAME computation as having 1 head of size 6!

> **Wait, really? Multiple heads for free?** Yes! Here's the intuition: imagine you have a pizza with 12 slices. You can give one person all 12 slices, or give 4 people 3 slices each. Either way, you're still working with the same 12 slices of pizza. Multi-head attention does the same thing with numbers — it divides the same total work among multiple heads instead of giving it all to one.

Here's why:
- **Single head** (6D): Each attention needs 6×6 weight matrices for Q, K, V
  - Parameters: 6×6 + 6×6 + 6×6 = 108
  
- **Two heads** (3D each): Each head needs 3×3 weight matrices
  - Parameters per head: 3×3 + 3×3 + 3×3 = 27
  - Total for 2 heads: 27 × 2 = 54
  - Plus output projection: 6×6 = 36
  - Total: 54 + 36 = 90 (approximately the same!)

> **What are "parameters"?** Parameters are the numbers the model learns during training. Think of them as the adjustable knobs on a mixing board — the model twists these knobs until it finds the right settings to understand language. The count above (108 vs 90) tells us how many learnable knobs each approach needs. More on this in Part 3!

**The key insight:** Multi-head attention is NOT $h$ times more expensive! It's roughly the same cost as single-head, but split into $h$ parallel specialized pathways. We get multiple perspectives "for free" (no significant extra computation)!

This is why having 96 heads in GPT-3 doesn't make it 96× slower than having 1 head — it's the same total computation, just organized differently.

---

## Part 3: The Mathematics (Step-by-Step Calculations)

Now let's compute everything with actual numbers! We'll focus on **Head 1** and show complete calculations. Head 2 works identically but with dimensions [3,4,5].

**Reading tip:** If you want the intuition first, you can skim the raw arithmetic, look at the final numbers, and then come back with a calculator. The point of this section is that every step is checkable, not that you must do every multiplication in one sitting.

### Key Vocabulary You'll Need for This Section

Before we start the math, let's define every term we'll use. **Don't skip this — it's your dictionary for everything that follows!**

> **Vector:** A vector is just a list of numbers. That's it. When we say "the word 'I' has a vector [0.01, 0.80, 0.30]", we mean the word "I" is represented by this list of 3 numbers. Think of it like coordinates — a point in a city might be described by [latitude, longitude]. A word is described by more numbers, but it's the same idea.

> **Matrix:** A matrix is a grid (table) of numbers — like a spreadsheet. It has rows (horizontal) and columns (vertical). A "3×3 matrix" has 3 rows and 3 columns, for a total of 9 numbers. Example:
> ```
> [0.2, 0.3, -0.1]    ← row 1
> [0.1, -0.2, 0.4]    ← row 2
> [-0.3, 0.1, 0.2]    ← row 3
>   ↑     ↑     ↑
>  col1  col2  col3
> ```

> **Weight:** A "weight" is a number that the model learns during training. Before training, weights start as small random numbers. During training, the model adjusts them over and over until they work well. A **weight matrix** is a grid of these learnable numbers.

> **Bias:** In machine learning, a "bias" is an extra number that gets added after a multiplication, like a starting offset. Think of it like the "base price" before extras. In attention, we mainly deal with weight matrices (no bias), but you'll see biases in other chapters.

> **Matrix Multiplication:** This is the operation of multiplying a vector (list of numbers) by a matrix (grid of numbers) to get a new vector. We'll show exactly how this works step-by-step below with tiny numbers, so don't worry!

> **Linear Transformation / Linear Layer:** This just means "multiply by a matrix (grid of numbers) and optionally add a bias (offset number)." It transforms (converts) your input numbers into new output numbers. Think of it like a recipe: "take your ingredients, mix them in specific proportions, and get something new."

> **Projection:** When we say "project" a vector, we mean "transform/convert it into a different representation." It's like translating the same information from one language to another. The word stays the same, but the numbers representing it change.

> **Parameters:** The total collection of all the numbers the model learns during training (all the weights and biases). When someone says "GPT-3 has 175 billion parameters," they mean the model has 175 billion learnable numbers.

### How Matrix Multiplication Works (Mini Tutorial)

Before we use matrix multiplication, let's see exactly how it works with tiny numbers. **This is the most important operation in this chapter**, so we'll go slow.

**The Setup:** You have a vector (list of 3 numbers) and a matrix (grid of 3×3 numbers). You want to get a new vector (list of 3 numbers).

**Tiny example:**

Vector: $[2, 1, 3]$

Matrix:
```
[1, 0, 2]
[0, 1, 1]
[1, 1, 0]
```

**How to compute the result — one output number at a time:**

To get the **first output number**: take your vector and multiply element-by-element with the **first column** of the matrix, then add them up:
```
First output = (2 × 1) + (1 × 0) + (3 × 1)
             =    2    +    0    +    3
             = 5
```

To get the **second output number**: take your vector and multiply element-by-element with the **second column**, then add them up:
```
Second output = (2 × 0) + (1 × 1) + (3 × 1)
              =    0    +    1    +    3
              = 4
```

To get the **third output number**: take your vector and multiply element-by-element with the **third column**, then add them up:
```
Third output = (2 × 2) + (1 × 1) + (3 × 0)
             =    4    +    1    +    0
             = 5
```

**Final result:** $[2, 1, 3] \times \text{matrix} = [5, 4, 5]$

> **Wait, what just happened?** We took our original 3 numbers and "mixed" them together in new ways using the matrix as a recipe. The matrix told us "for the first output, use 1 part of the first input, 0 parts of the second, 1 part of the third." Each column of the matrix is a different mixing recipe. The result is a brand-new list of 3 numbers that combines the original numbers in new proportions.

**That's all matrix multiplication is — mixing numbers together according to a recipe (the matrix)!**

### Step 1: Understand the Weight Matrices

Now back to attention. We need three weight matrices per head: $\mathbf{W}^Q$, $\mathbf{W}^K$, $\mathbf{W}^V$

**In plain English:** We need three different "recipe grids" — one for creating Queries (what each word is looking for), one for creating Keys (how each word advertises itself), and one for creating Values (what actual information each word carries).

**Why three different matrices?** Because a word needs to behave differently depending on the role it's playing:
- When **asking a question** (Query), the word emphasizes what it *needs*
- When **advertising itself** (Key), the word emphasizes what it *offers*
- When **providing information** (Value), the word contributes its *content*

It's like how YOU act differently when you're a customer asking questions vs. when you're a salesperson answering them vs. when you're actually handing over the product. Same you, three different roles.

**Where do these numbers come from?** These start **random** but follow a specific initialization strategy (Xavier/Glorot):

$$\text{weights} \sim \mathcal{N}\left(0, \frac{2}{d_{\text{in}} + d_{\text{out}}}\right)$$

> **Wait, what does all that notation mean?** Let's decode it piece by piece:
> - $\sim$ means "sampled from" or "drawn from" (like drawing names from a hat)
> - $\mathcal{N}(\mu, \sigma^2)$ means a **Normal distribution** — this is the bell curve you might have learned in school! Most values cluster near the middle, with fewer extreme values.
> - $\mu$ (mu) is the center of the bell curve — here it's 0, meaning our weights will be centered around zero
> - $\sigma^2$ (sigma squared) is the "spread" — how far the values typically wander from zero
> - $d_{\text{in}}$ and $d_{\text{out}}$ are the input and output sizes of the matrix
>
> **In everyday terms:** "Pick each weight randomly from a bell curve centered at zero, where the spread is carefully calculated so numbers aren't too big or too small."

**Why this specific formula?**

If we initialize with numbers too large (like all 10.0), signals explode through layers. Too small (like all 0.001), signals vanish. Xavier initialization is the "Goldilocks" formula that keeps signal strength roughly constant through layers.

For our $3 \times 3$ matrices: 
$$\sigma = \sqrt{\frac{2}{3+3}} = \sqrt{\frac{2}{6}} = \sqrt{0.333} = 0.577$$

So we sample each weight from a normal distribution centered at 0 with standard deviation 0.577. This means most weights will fall between roughly -0.6 and +0.6.

**Example of sampling:**
- Random sample 1: 0.2
- Random sample 2: -0.3
- Random sample 3: 0.15
- ... and so on for all 9 weights in a 3×3 matrix

But for simplicity in our hand calculations, let's use these small random values:

**Head 1 Weight Matrices (each $3 \times 3$):**

$$
\mathbf{W}^Q_1 = \begin{bmatrix}
0.2 & 0.3 & -0.1 \\
0.1 & -0.2 & 0.4 \\
-0.3 & 0.1 & 0.2
\end{bmatrix}, \quad
\mathbf{W}^K_1 = \begin{bmatrix}
0.1 & -0.2 & 0.3 \\
0.2 & 0.3 & -0.1 \\
0.4 & 0.1 & 0.2
\end{bmatrix}, \quad
\mathbf{W}^V_1 = \begin{bmatrix}
0.3 & 0.1 & 0.2 \\
-0.2 & 0.3 & 0.1 \\
0.1 & -0.1 & 0.3
\end{bmatrix}
$$

> **What are we looking at?** Three grids of 9 numbers each. $\mathbf{W}^Q_1$ is the "recipe" for making Queries. $\mathbf{W}^K_1$ is the "recipe" for making Keys. $\mathbf{W}^V_1$ is the "recipe" for making Values. All for Head 1. These are the **parameters** (learnable numbers) that the model will adjust during training to get better at language understanding.

### Step 2: Computing Q, K, V (Creating the Three Lenses)

Now we multiply each word's embedding (first 3 numbers only, since this is Head 1) by these weight matrices. This is where the matrix multiplication we just learned comes in!

**For "I" $[0.01, 0.80, 0.30]$:**

**Creating the Query** (what is "I" looking for?):

We multiply the vector $[0.01, 0.80, 0.30]$ by the query weight matrix $\mathbf{W}^Q_1$. Using the column-by-column method we learned:

```math
\begin{align}
\mathbf{Q}_I &= [0.01, 0.80, 0.30] \times \mathbf{W}^Q_1 \\
\end{align}
```

**First output number** (using column 1 of $\mathbf{W}^Q_1$: $[0.2, 0.1, -0.3]$):
```
(0.01 × 0.2) + (0.80 × 0.1) + (0.30 × -0.3)
= 0.002 + 0.08 + (-0.09)
= -0.008
```

**Second output number** (using column 2: $[0.3, -0.2, 0.1]$):
```
(0.01 × 0.3) + (0.80 × -0.2) + (0.30 × 0.1)
= 0.003 + (-0.16) + 0.03
= -0.127
```

**Third output number** (using column 3: $[-0.1, 0.4, 0.2]$):
```
(0.01 × -0.1) + (0.80 × 0.4) + (0.30 × 0.2)
= -0.001 + 0.32 + 0.06
= 0.379
```

$$\mathbf{Q}_I = [-0.008, -0.127, 0.379]$$

> **What just happened?** We took the 3 numbers representing "I" and mixed them together using the Query weight matrix. The result is a new list of 3 numbers that represents "what the word 'I' is looking for." The weight matrix decided how to mix the original numbers — that's all a linear transformation is!

**Creating the Key** (how does "I" advertise itself?):

Same process, but using $\mathbf{W}^K_1$:
```math
\begin{align}
\mathbf{K}_I &= [0.01, 0.80, 0.30] \times \mathbf{W}^K_1 \\
&= [0.001 + 0.16 + 0.12, \quad -0.002 + 0.24 + 0.03, \quad 0.003 - 0.08 + 0.06] \\
&= [0.281, 0.268, -0.017]
\end{align}
```

**Creating the Value** (what information does "I" actually carry?):

Same process, but using $\mathbf{W}^V_1$:
```math
\begin{align}
\mathbf{V}_I &= [0.01, 0.80, 0.30] \times \mathbf{W}^V_1 \\
&= [0.003 - 0.16 + 0.03, \quad 0.001 + 0.24 - 0.03, \quad 0.002 + 0.08 + 0.09] \\
&= [-0.127, 0.211, 0.172]
\end{align}
```

**For "love" $[0.44, 1.14, 0.05]$:**

Using the same multiply-and-add method as above:

$$
\begin{align}
\mathbf{Q}_{\text{love}} &= [0.088 + 0.114 - 0.015, \quad 0.132 - 0.228 + 0.005, \quad -0.044 + 0.456 + 0.010] \\
&= [0.187, -0.091, 0.422]
\end{align}
$$

$$\mathbf{K}_{\text{love}} = [0.044 + 0.228 + 0.020, \quad -0.088 + 0.342 + 0.005, \quad 0.132 - 0.114 + 0.010] = [0.292, 0.259, 0.028]$$

$$\mathbf{V}_{\text{love}} = [0.132 - 0.228 + 0.005, \quad 0.044 + 0.342 - 0.005, \quad 0.044 - 0.114 + 0.015] = [-0.091, 0.381, -0.055]$$

**For "pizza" $[1.81, -0.52, -0.11]$:**

$$\mathbf{Q}_{\text{pizza}} = [0.362 - 0.052 + 0.033, \quad 0.543 + 0.104 - 0.011, \quad -0.181 - 0.208 - 0.022] = [0.343, 0.636, -0.411]$$

$$\mathbf{K}_{\text{pizza}} = [0.181 - 0.104 - 0.044, \quad -0.362 - 0.156 - 0.011, \quad 0.543 + 0.052 - 0.022] = [0.033, -0.529, 0.573]$$

$$\mathbf{V}_{\text{pizza}} = [0.543 + 0.104 - 0.011, \quad 0.181 - 0.156 + 0.011, \quad 0.362 - 0.052 - 0.033] = [0.636, 0.036, 0.277]$$

**Let's pause and see what we've built so far:**

```
        QUERY (looking for)      KEY (advertising)        VALUE (actual info)
"I":    [-0.008, -0.127, 0.379]  [0.281, 0.268, -0.017]  [-0.127, 0.211, 0.172]
"love": [0.187, -0.091, 0.422]  [0.292, 0.259, 0.028]   [-0.091, 0.381, -0.055]
"pizza":[0.343, 0.636, -0.411]  [0.033, -0.529, 0.573]  [0.636, 0.036, 0.277]
```

Each word now has three "versions" of itself — a Question version, an Advertisement version, and an Information version. Next, we'll use these to figure out which words should pay attention to which!

---

## Part 4: Computing Similarity (The Dot Product)

Now we have Q, K, V for all words. The next step is: **How do we measure similarity between a Query and a Key?**

### Understanding Similarity in Everyday Life

**Before we talk about dot products**, let's think about how we measure "similarity" in real life:

**Example 1: Food preferences**

You like: [Pizza: 10/10, Sushi: 7/10, Broccoli: 2/10]
Friend A likes: [Pizza: 9/10, Sushi: 8/10, Broccoli: 1/10]

How similar are you? Very! You both love pizza and sushi, hate broccoli.

Friend B likes: [Pizza: 1/10, Sushi: 2/10, Broccoli: 10/10]

How similar are you? Not at all! You have opposite tastes!

**How would you calculate similarity numerically?**

**Intuitive approach:** Compare each category and add them up:
```
You vs Friend A:
Pizza: (10 × 9) = 90     ← Both love it!
Sushi: (7 × 8) = 56      ← Both like it!
Broccoli: (2 × 1) = 2    ← Both dislike it
Total: 90 + 56 + 2 = 148 (HIGH similarity!)

You vs Friend B:
Pizza: (10 × 1) = 10     ← You love it, they don't
Sushi: (7 × 2) = 14      ← You like it, they don't
Broccoli: (2 × 10) = 20  ← You hate it, they love it!
Total: 10 + 14 + 20 = 44 (LOW similarity)
```

> **Wait, what's happening here?** We multiply matching categories together, then add up all the products. When both people rate something similarly (both high or both low), the product is big. When they disagree (one high, one low), the product is small. Adding them all up gives a single number that captures overall similarity!

### The Dot Product (What It Is and Why We Use It)

**This multiplication-and-addition is called a DOT PRODUCT!** And it's exactly how we measure Query-Key similarity!

> **Dot Product definition for absolute beginners:** Take two lists of numbers that are the same length. Multiply the first numbers together, multiply the second numbers together, multiply the third numbers together (and so on). Then add up all those products. That's the dot product. One operation, one final number that tells you "how similar are these two lists?"

For vectors $\mathbf{a} = [a_1, a_2, a_3]$ and $\mathbf{b} = [b_1, b_2, b_3]$:
$$\mathbf{a} \cdot \mathbf{b} = a_1 \times b_1 + a_2 \times b_2 + a_3 \times b_3$$

**Concrete example with tiny numbers:**
```math
\begin{align}
[2, 3, 1] \cdot [4, 1, 2] &= (2)(4) + (3)(1) + (1)(2) \\
&= 8 + 3 + 2 \\
&= 13
\end{align}
```

**Identical lists give a high score:**
```math
\begin{align}
[1, 2, 3] \cdot [1, 2, 3] &= (1)(1) + (2)(2) + (3)(3) \\
&= 1 + 4 + 9 \\
&= 14 \quad \text{← Identical = high score!}
\end{align}
```

**Opposite lists give a negative score:**
```math
\begin{align}
[1, 2, 3] \cdot [-1, -2, -3] &= (1)(-1) + (2)(-2) + (3)(-3) \\
&= -1 - 4 - 9 \\
&= -14 \quad \text{← Opposite = negative score!}
\end{align}
```

**Completely unrelated lists give zero:**
```math
\begin{align}
[1, 0, 0] \cdot [0, 1, 0] &= (1)(0) + (0)(1) + (0)(0) \\
&= 0 + 0 + 0 \\
&= 0 \quad \text{← Nothing in common = zero!}
\end{align}
```

**Intuition summary:**
- **Large positive dot product** → lists point in same direction (very similar!)
- **Near zero** → lists are unrelated
- **Large negative** → lists point opposite directions (opposite meanings)

### Bringing It Back to Our Dating App

Remember our dating app profiles? Let's see this with actual numbers!

**Your preferences (Query):** [Pizza: 10, Marriage: 10, Hiking: 5]

**Alex's profile headline (Key):** [Pizza: 9, Marriage: 9, Hiking: 8]

**Compatibility (dot product):**
```math
\begin{align}
\text{score} &= [10, 10, 5] \cdot [9, 9, 8] \\
&= (10)(9) + (10)(9) + (5)(8) \\
&= 90 + 90 + 40 \\
&= 220 \quad \text{← High compatibility!}
\end{align}
```

**Blake's profile headline (Key):** [Pizza: 9, Marriage: 1, Hiking: 8]

**Compatibility (dot product):**
```math
\begin{align}
\text{score} &= [10, 10, 5] \cdot [9, 1, 8] \\
&= (10)(9) + (10)(1) + (5)(8) \\
&= 90 + 10 + 40 \\
&= 140 \quad \text{← Lower! Marriage mismatch hurt the score!}
\end{align}
```

See how the dot product naturally weights different features? The marriage dimension (10 × 1 = 10) contributed less than the pizza dimension (10 × 9 = 90)!

**This is exactly what happens in attention:** Query·Key computes how compatible/similar the word's question is with what each other word offers!

### Computing Attention Scores for "I love pizza"

Now let's use the Q and K vectors we computed earlier for our actual sentence. We're going to have the word "I" compute how much attention it should pay to each word (including itself).

**Attention scores for "I":**

**"I" looking at "I"** — Dot product of $\mathbf{Q}_I$ with $\mathbf{K}_I$:
```math
\begin{align}
\text{score}(I \to I) &= [-0.008, -0.127, 0.379] \cdot [0.281, 0.268, -0.017] \\
&= (-0.008)(0.281) + (-0.127)(0.268) + (0.379)(-0.017) \\
&= -0.0022 - 0.0340 - 0.0064 \\
&= -0.0426
\end{align}
```

**"I" looking at "love"** — Dot product of $\mathbf{Q}_I$ with $\mathbf{K}_{\text{love}}$:
```math
\begin{align}
\text{score}(I \to \text{love}) &= [-0.008, -0.127, 0.379] \cdot [0.292, 0.259, 0.028] \\
&= -0.0023 - 0.0329 + 0.0106 \\
&= -0.0246
\end{align}
```

**"I" looking at "pizza"** — Dot product of $\mathbf{Q}_I$ with $\mathbf{K}_{\text{pizza}}$:
```math
\begin{align}
\text{score}(I \to \text{pizza}) &= [-0.008, -0.127, 0.379] \cdot [0.033, -0.529, 0.573] \\
&= -0.0003 + 0.0672 + 0.2172 \\
&= 0.2841
\end{align}
```

**Summary of raw scores for "I":**
```
"I" → "I":     -0.0426  (low — "I" isn't very interested in itself)
"I" → "love":  -0.0246  (low — slightly more interested in "love")
"I" → "pizza":  0.2841  (highest — "I" finds "pizza" most relevant!)
```

### Scaling by $\sqrt{d_k}$ (Keeping Numbers Well-Behaved)

**Critical step!** We scale (divide) by $\sqrt{d_k} = \sqrt{3} = 1.732$

> **Wait, why are we dividing?** Here's the problem: in real transformers, vectors can have hundreds or thousands of numbers. When you compute a dot product with that many numbers, you're adding up hundreds of products, so the final sum can get HUGE. Huge numbers cause problems in the next step (softmax), creating extreme percentages like [0.001%, 0.001%, 99.998%]. That makes it nearly impossible for the model to learn nuanced patterns. Dividing by $\sqrt{d_k}$ shrinks the numbers back to a reasonable range. Think of it like adjusting the volume on a speaker — if it's too loud, you turn it down so you can hear the details.

**Why $\sqrt{d_k}$ specifically?** Because the variance of a dot product of two random vectors of length $d_k$ is proportional to $d_k$. Dividing by $\sqrt{d_k}$ normalizes this variance back to approximately 1, regardless of how many dimensions the vectors have. (If that sounds too technical: it's the mathematically exact "volume knob setting" that keeps things balanced.)

The formula:
```math
\text{scaled\_score} = \frac{\mathbf{Q} \cdot \mathbf{K}^T}{\sqrt{d_k}}
```

> **What does $\mathbf{K}^T$ (K-transpose) mean?** Transpose means "flip rows and columns." If you have a grid of numbers, imagine picking it up and rotating it so that what were rows become columns. For example:
> ```
> Original:       Transposed:
> [1, 2, 3]       [1, 4]
> [4, 5, 6]       [2, 5]
>                  [3, 6]
> ```
> In our formula, the transpose is a technical detail that makes the matrix multiplication work correctly for computing all dot products at once. The actual dot product math (multiply and add) stays exactly the same as what we've been doing — the transpose just arranges the numbers so the computer can do all words' dot products in one efficient batch operation.

**Scaled scores for "I":**
```math
\begin{align}
I \to I: & \quad -0.0426 / 1.732 = -0.0246 \\
I \to \text{love}: & \quad -0.0246 / 1.732 = -0.0142 \\
I \to \text{pizza}: & \quad 0.2841 / 1.732 = 0.1640
\end{align}
```

The scores are now a bit smaller — exactly what we wanted.

---

## Part 5: Converting Scores to Probabilities (Softmax)

We now have attention scores (similarity measurements), but they're just raw numbers that could be positive, negative, or zero. We need to convert them to **percentages that sum to 100%** so we know how much attention to pay to each word.

### The Cake Sharing Analogy

**Imagine three kids helped bake a cake:**

- Alice helped a lot: contribution score = 10
- Bob helped some: contribution score = 5
- Charlie helped a little: contribution score = 2

**Total help:** 10 + 5 + 2 = 17

**How should we divide the cake fairly?**

```
Alice gets: 10/17 = 59% of the cake (she did the most!)
Bob gets:   5/17 = 29% of the cake
Charlie gets: 2/17 = 12% of the cake

Total: 59% + 29% + 12% = 100% ✓ (whole cake divided!)
```

**This is the BASIC idea of softmax!** Convert raw scores to percentages that sum to 100%.

**But there's a problem with simple division:** What if scores are negative?

```
Attention scores: [-0.02, 0.12, -0.05]

Can't divide negatives into percentages! Alice can't get -15% of cake!
```

**Solution: Softmax uses exponentials to make everything positive first!**

> **What's an "exponential"?** It means raising a special number called $e$ (approximately 2.718) to a power. The key thing: $e$ raised to ANY number is always positive. $e^{10} = 22026$ (positive!), $e^{0} = 1$ (positive!), $e^{-5} = 0.0067$ (still positive!). This trick guarantees we never get negative percentages.

### Understanding Softmax Step by Step

**Softmax** turns any list of numbers (positive, negative, whatever) into percentages that add up to 100%. Here's how:

**Step 1 — Make positive:** Apply $e^x$ (exponential) to each score  
**Step 2 — Sum:** Add all the positive numbers together  
**Step 3 — Normalize:** Divide each by the sum to get percentages  

**Formula:**
$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j} e^{x_j}}$$

> **Wait, let me decode that notation piece by piece:**
>
> - $x_i$ = "the i-th number in our list." If our list is $[-0.02, 0.16, -0.01]$, then $x_1 = -0.02$, $x_2 = 0.16$, $x_3 = -0.01$
> - $e^{x_i}$ = "take the number 2.718... and raise it to the power of $x_i$." This makes every number positive.
> - $\sum_{j} e^{x_j}$ = "add up all the exponentials." The $\sum$ symbol (capital Greek letter sigma) just means "add them all up." So $\sum_{j=1}^{3} e^{x_j} = e^{x_1} + e^{x_2} + e^{x_3}$
> - The whole fraction: "divide this one exponential by the sum of all exponentials" — this gives us the percentage for each item
>
> **Translation to plain English:** "Make each score positive with $e^x$, then divide each by the total to get a percentage."

**Simple example to make sure the $\sum$ notation clicks:**

If $x = [10, 20, 30]$:
$$\sum_{i=1}^{3} x_i = 10 + 20 + 30 = 60$$

That's it! Just fancy notation for "add them up."

### Softmax Example With Cake Scores

Let's use our cake example with exponentials:

**Raw contribution scores:** [10, 5, 2]

**Step 1: Apply exponential (make positive, amplify differences)**
```math
\begin{align}
e^{10} &= 22,026 \\
e^{5} &= 148 \\
e^{2} &= 7.4
\end{align}
```

**Step 2: Sum**
$$\text{sum} = 22,026 + 148 + 7.4 = 22,181.4$$

**Step 3: Normalize (divide by sum)**
```math
\begin{align}
\text{Alice} &= 22,026 / 22,181.4 = 99.3\% \\
\text{Bob} &= 148 / 22,181.4 = 0.67\% \\
\text{Charlie} &= 7.4 / 22,181.4 = 0.03\%
\end{align}
```

**Notice what happened!** The differences got amplified:
- Before: Alice helped 2× more than Bob (10 vs 5)
- After softmax: Alice gets 148× more cake than Bob! (99.3% vs 0.67%)

**This is why softmax is perfect for attention:** It amplifies differences, making the model focus strongly on the most relevant words while still considering others slightly!

### Softmax Intuition

**Softmax is like a "fair but harsh" judge:**

- If you're the best by a little, you get rewarded A LOT
- If you're mediocre, you get very little
- If you're the worst, you get almost nothing (but never exactly zero!)

**In our dating app:**
- Alex (score 220) gets 85% of your attention
- Casey (score 180) gets 13% of your attention
- Blake (score 140) gets 2% of your attention

The differences are amplified, but everyone still gets at least a tiny bit of attention!

### Understanding $e^x$ (Euler's Number)

Before we apply softmax to our actual numbers, let's make sure we understand $e^x$:

**What is $e$?** Euler's number, $e \approx 2.71828...$, is a special mathematical constant. Like π (pi), it appears everywhere in nature and math!

**What does $e^x$ do?**
- $e^0 = 1$ (anything to power 0 is 1)
- $e^1 = 2.718$
- $e^2 = 7.389$
- $e^{-1} = 0.368$ (negative exponents make small numbers)
- $e^{-10} = 0.000045$ (very negative → very small)

**Key properties for softmax:**
- Always positive: $e^x > 0$ for any x (even negative x!)
- Preserves ordering: if $a > b$, then $e^a > e^b$
- Amplifies differences: small difference in input → bigger difference in output

Example: 
- Scores: [1.0, 1.1, 1.2]
- Exponentials: [2.718, 3.004, 3.320] — differences amplified!

### Applying Softmax to Our Attention Scores

Now let's apply softmax to the scaled attention scores for "I":

**Our scaled scores:** $[-0.0246, -0.0142, 0.1640]$

**Step 1: Calculate exponentials**

```math
\begin{align}
e^{-0.0246} &= 0.9757 \\
e^{-0.0142} &= 0.9859 \\
e^{0.1640} &= 1.1782
\end{align}
```

> **How to read these:** The first two scores were slightly negative, so their exponentials are slightly below 1. The third score was positive, so its exponential is slightly above 1. All three are positive — softmax guarantee!

**Step 2: Sum**
$$\text{sum} = 0.9757 + 0.9859 + 1.1782 = 3.1398$$

**Step 3: Normalize (divide each by the sum to get percentages)**
```math
\begin{align}
P(I \to I) &= 0.9757 / 3.1398 = 0.3107 \quad (31.07\%) \\
P(I \to \text{love}) &= 0.9859 / 3.1398 = 0.3140 \quad (31.40\%) \\
P(I \to \text{pizza}) &= 1.1782 / 3.1398 = 0.3753 \quad (37.53\%)
\end{align}
```

**Let's verify they sum to 100%:** 31.07% + 31.40% + 37.53% = 100% ✓

**Insight:** The word "I" pays most attention to "pizza" (37.53%)! This makes some sense — the subject often needs to understand what it's connected to later in the sentence.

> **Important reminder:** These attention scores (31%, 31%, 37%) are based on our **random initialization weights**! They're purely artifacts of the random numbers we chose for this example. 
>
> **After training** on billions of examples, the learned weights would produce meaningful attention patterns — like a subject word ("I") attending strongly to its verb ("love") and object ("pizza"), or a pronoun ("it") attending to its referent ("cat"). But our random weights here are just for demonstrating the calculation process, not showing real learned behavior!

### Weighted Sum of Values (The Final Mix)

Now we create the output by mixing Value vectors according to our attention percentages. This is the step where the word "I" actually **gathers information** from all the other words!

**In plain English:** "I" is going to read the Value (actual information) of every word, but spend time proportional to the attention percentages: 31% of time on its own info, 31% on "love"'s info, and 38% on "pizza"'s info.

$$
\begin{align}
\text{Output}_I &= 0.3107 \times \mathbf{V}_I + 0.3140 \times \mathbf{V}_{\text{love}} + 0.3753 \times \mathbf{V}_{\text{pizza}} \\
&= 0.3107 \times [-0.127, 0.211, 0.172] \\
&\quad + 0.3140 \times [-0.091, 0.381, -0.055] \\
&\quad + 0.3753 \times [0.636, 0.036, 0.277]
\end{align}
$$

> **Wait, what does "0.3107 × [-0.127, 0.211, 0.172]" mean?** It means multiply EACH number in the list by 0.3107:
> - $0.3107 \times -0.127 = -0.0395$
> - $0.3107 \times 0.211 = 0.0656$
> - $0.3107 \times 0.172 = 0.0534$
>
> Result: $[-0.0395, 0.0656, 0.0534]$
>
> This is called "scalar multiplication" — scaling every number in a list by the same amount.

Let's compute each piece:

```
0.3107 × V_I     = [-0.0395,  0.0656,  0.0534]   (31% of "I"'s info)
0.3140 × V_love  = [-0.0286,  0.1196, -0.0173]   (31% of "love"'s info)
0.3753 × V_pizza = [ 0.2387,  0.0135,  0.1040]   (38% of "pizza"'s info)
```

Now add them up (element by element — add all the first numbers, then all the second numbers, then all the third numbers):

```
First number:  -0.0395 + (-0.0286) + 0.2387 = 0.1706
Second number:  0.0656 +  0.1196   + 0.0135 = 0.1987
Third number:   0.0534 + (-0.0173) + 0.1040 = 0.1401
```

$$\text{Output}_I = [0.1706, 0.1987, 0.1401]$$

This is the **Head 1 output for "I"** — a list of 3 numbers that captures what "I" learned from attending to all words! It's no longer just "I" in isolation — it now contains a blend of information from "I", "love", and "pizza", weighted by how relevant each was.

### Complete Head 2 (Quick Version)

Head 2 works identically but uses dimensions [3, 4, 5] (the last 3 numbers of each word's vector) and different weight matrices. To keep the chapter from turning into a giant slab of arithmetic, I'll summarize the final result here. If you want, you can treat Head 2 as a perfect calculator exercise using the same exact method:

$$\text{Head 2 output for "I"} = [0.245, -0.089, 0.156]$$

### Concatenation (Gluing the Heads Together)

> **What's concatenation?** It just means "join end-to-end" or "glue together." If you have the list $[1, 2, 3]$ and the list $[4, 5, 6]$, concatenating them gives you $[1, 2, 3, 4, 5, 6]$. That's it!

Stick both head outputs together:

$$
\text{Concatenated output for "I"} = [0.1706, 0.1987, 0.1401, 0.245, -0.089, 0.156]
$$

Back to 6 numbers, but now with multi-perspective understanding! Head 1 contributed the first 3 numbers (its view of the sentence), Head 2 contributed the last 3 (a different view).

### Output Projection (Blending the Perspectives)

**Why do we need this?** The concatenated heads are just "stuck together" — they haven't interacted yet. It's like having two experts who each wrote their own report, but nobody has synthesized their findings into one coherent summary. The output projection learns how to blend insights from different heads.

> **What is a "projection" here?** It's another matrix multiplication — same thing we did earlier. We take our 6 numbers and multiply by a 6×6 weight matrix (grid of 36 learnable numbers) to get a new list of 6 numbers. The matrix learns the best way to combine the insights from both heads.

Weight matrix $\mathbf{W}^O$ (6×6, learned during training):
```math
\mathbf{W}^O = \begin{bmatrix}
0.1 & 0.2 & -0.1 & 0.3 & 0.1 & -0.2 \\
0.2 & -0.1 & 0.3 & 0.1 & 0.2 & 0.1 \\
-0.1 & 0.3 & 0.1 & -0.2 & 0.3 & 0.2 \\
0.3 & 0.1 & 0.2 & -0.1 & 0.1 & 0.3 \\
0.1 & -0.2 & 0.3 & 0.2 & -0.1 & 0.1 \\
-0.2 & 0.3 & 0.1 & 0.3 & 0.2 & -0.1
\end{bmatrix}
```

We multiply our concatenated vector by this matrix (same column-by-column method as before, just with 6 numbers instead of 3):

Final attention output (simplified result):
$$\text{Attention output for "I"} = [0.25, -0.31, 0.42, 0.18, -0.09, 0.33]$$

**What does this represent?** This is the NEW representation of the word "I" — it still has 6 numbers (same size as the input), but now those numbers encode not just "what 'I' means and where it is," but also "what 'I' learned by looking at every other word in the sentence." It's context-aware!

### The Complete Attention Formula

Everything we just did can be written in one elegant formula:

```math
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}
```

**Let's decode this formula, piece by piece, left to right:**

| Part of Formula | What It Does | Analogy |
|---|---|---|
| $\mathbf{Q}\mathbf{K}^T$ | Compute dot products between all Queries and all Keys | "How compatible is each word's question with each word's advertisement?" |
| $\div \sqrt{d_k}$ | Scale down to prevent extreme values | "Turn down the volume so we can hear the details" |
| $\text{softmax}(\ldots)$ | Convert scores to percentages summing to 100% | "Decide what fraction of attention to give each word" |
| $\ldots \times \mathbf{V}$ | Weighted sum of Values using those percentages | "Gather information proportional to attention" |

### The Multi-Head Perspective (Big Picture)

Think of multi-head attention like having multiple perspectives on a scene. Head 1 might focus on "who's doing what" — it learns to connect subjects with their verbs. Head 2 might focus on "what type of thing" — it learns to group nouns by category. Head 3 (in a bigger model) might focus on emotional tone, Head 4 on temporal relationships, and so on.

The output projection is like a film director with footage from multiple cameras. Camera 1 captured the action, Camera 2 got close-ups of faces, Camera 3 filmed the background. The director doesn't just show all three side-by-side — they intelligently blend them into one coherent scene, taking the best parts of each. That's what the output projection layer learns to do with the different attention heads.

---

### Chapter Summary

**Key Concepts:**
- **Self-attention** lets every word look at every other word to gather context
- **Query, Key, Value** are three different "lenses" on the same word: what it needs (Query/question), what it offers (Key/advertisement), and what it contains (Value/information)
- **Dot product** measures similarity between Query and Key vectors (multiply matching numbers, add them up)
- **Scaling by $\sqrt{d_k}$** prevents extreme softmax outputs (turns down the volume)
- **Softmax** converts raw scores into attention probabilities that sum to 100% (using exponentials to keep everything positive)
- **Multi-head attention** splits the work into parallel specialized heads, each learning different relationship types (like multiple cameras filming from different angles)
- **Output projection** blends the insights from all heads into one coherent representation (like a director combining footage)

**Key Vocabulary Recap:**
- **Vector** = a list of numbers
- **Matrix** = a grid/table of numbers
- **Weight** = a learnable number
- **Parameters** = all the learnable numbers in a model
- **Dot product** = multiply matching elements, add up the results
- **Transpose** = flip rows and columns in a grid
- **Softmax** = turn any numbers into positive percentages summing to 100%
- **Concatenation** = joining/gluing lists end-to-end
- **Projection** = transforming numbers via matrix multiplication
- **Linear transformation** = multiply by a matrix and (optionally) add a bias

**Remember:**
- Attention is directional (asymmetric) — "I" attending to "pizza" is different from "pizza" attending to "I"
- Multi-head attention is NOT $h$ times more expensive — same total computation, just split differently
- Random initialization means early attention patterns are meaningless; training makes them meaningful
- The complete formula: $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$

### What's Next?

We've built the core attention mechanism, but there's a critical problem: right now, every word can see every other word, including words that come *after* it in the sequence. For a generative model like GPT, that's cheating! In **Chapter 7: Causal Masking**, we'll learn how to restrict attention so each word can only look at itself and previous words — the constraint that makes autoregressive text generation possible.

---

**Course navigation:** [Previous: Chapter 5 - Positional Encoding](chapter-05-positional-encoding.md) | [Next: Chapter 7 - Causal Masking](chapter-07-causal-masking.md)
