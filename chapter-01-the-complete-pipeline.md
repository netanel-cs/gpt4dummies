## Chapter 1: The Complete Pipeline at a Glance

Before we start building, let's look at the whole picture.

Imagine you're about to drive across a country you've never visited. Would you just start driving and hope for the best? Of course not—you'd look at a map first. You'd trace the route, note the major cities, and get a feel for the journey. *Then* you'd start driving, confident you know where each road leads.

That's exactly what this chapter does. We're going to trace our example—**"I love pizza"**—through the *entire* transformer pipeline, from raw text to a prediction about the next word. No math, no formulas, no code. Just the big picture.

By the end of this chapter, you'll know every stop on the journey. Then, starting in Chapter 2, we'll zoom into each stop and understand exactly how it works.

---

### The Pipeline: From Text to Prediction

A transformer takes in text and produces a prediction for the next word. Here's every stage of that process.

---

#### Stage 1: Text to Numbers (Chapters 2–3)

**The problem:** Computers don't understand words. They only understand numbers.

**The solution:** We build a **vocabulary**—a dictionary that assigns a unique number to every word (or word piece) the model knows. Then we **tokenize** our text: split it into pieces and look up each piece's number.

**Our example:**
```
"I love pizza"
    ↓ split into tokens
["I", "love", "pizza"]
    ↓ look up each token in the vocabulary
[123, 567, 999]
```

That's it! We now have three numbers. But these numbers are just IDs—like jersey numbers on a sports team. The number 123 doesn't *mean* anything yet. It's just a label that says "this is the word I."

---

#### Stage 2: Numbers to Meaning (Chapter 4)

**The problem:** A single number (like 123) can't capture the rich meaning of a word. How do you squeeze everything about the word "pizza" into one number?

**The solution:** We use **embeddings**—we replace each token ID with a *list* of numbers that captures its meaning. Instead of one number, each word gets described by dozens (or hundreds) of numbers.

**Our example:**
```
123  →  [0.2, -0.1, 0.5, 0.3, -0.4, 0.1]     (6 numbers describing "I")
567  →  [0.8,  0.3, -0.2, 0.1,  0.7, 0.4]     (6 numbers describing "love")
999  →  [0.1,  0.6, 0.9, -0.3,  0.2, 0.8]     (6 numbers describing "pizza")
```

Think of it like describing a person. A single name ("Alice") tells you very little. But a list of traits—height, age, hair color, interests—paints a much richer picture. Embeddings do the same thing for words.

Real transformers use lists of 768 or more numbers per word. We're using 6 here to keep things simple.

---

#### Stage 3: Adding Position (Chapter 5)

**The problem:** So far, the model has no idea what *order* the words are in. To the model, "I love pizza" and "pizza love I" look identical—they're the same three embeddings, just shuffled.

**The solution:** We add **positional encoding**—a special pattern of numbers that tells the model where each word sits in the sentence.

**Our example:**
```
"I"     is at position 0  →  add position signal to its embedding
"love"  is at position 1  →  add position signal to its embedding
"pizza" is at position 2  →  add position signal to its embedding
```

It's like numbering seats in a movie theater. Without seat numbers, people would sit randomly. With seat numbers, everyone knows their place—and so does the model.

After this stage, each word's representation carries both its *meaning* and its *position*.

---

#### Stage 4: Words Talk to Each Other (Chapters 6–7)

**The problem:** Right now, each word only knows about itself. "I" doesn't know it's followed by "love," and "love" doesn't know it's talking about "pizza." Words exist in isolation.

**The solution:** **Self-attention**—a mechanism that lets every word look at every other word and decide which ones are relevant.

**Our example:**

Imagine each word can ask a question: "Which other words should I pay attention to?"
- "love" looks at "I" and thinks: "Ah, someone is doing the loving—that's important"
- "pizza" looks at "love" and "I" and thinks: "Someone loves me—good context"

Through attention, each word builds a richer understanding by borrowing information from the words around it.

There's one crucial rule: **causal masking**. In a language model, words can only look *backward*, never *forward*. When the model is processing "love," it can see "I" (which came before) but NOT "pizza" (which comes after). This makes sense—when predicting the next word, you shouldn't be allowed to peek at the answer!

Think of it like a test: you can review your previous answers, but you can't flip ahead to see what's coming.

---

#### Stage 5: Individual Processing (Chapter 8)

**The problem:** After the group discussion (attention), each word has gathered information from other words. But it hasn't had time to *process* that information individually.

**The solution:** A **feed-forward network**—a small neural network that each word passes through independently.

Think of it like this: after a group brainstorming session at work, each person goes back to their desk to think quietly and process what they heard. The group discussion (attention) surfaces the information; the individual processing (feed-forward) makes sense of it.

---

#### Stage 6: Keeping Things Stable (Chapters 9–10)

**The problem:** As data flows through many processing stages, numbers can get wildly large or small. Also, the model might memorize training data instead of learning general patterns.

**The solution:** Three stability tricks:

1. **Residual connections** — Information highways that let data skip over processing stages. Imagine a highway with exits: you can take an exit to visit a town (processing layer), but you also keep copies of your original directions. This prevents information from getting lost as it travels through many layers.

2. **Layer normalization** — After each stage, we adjust all the numbers to keep them in a reasonable range. Like a thermostat keeping temperature stable, normalization keeps the numbers from exploding or vanishing.

3. **Dropout** — During training, we randomly turn off some neurons (set them to zero). This sounds destructive, but it forces the model to not rely on any single neuron too much. It's like a sports team that practices with random players sitting out—the team becomes more resilient because everyone learns to contribute.

---

#### Stage 7: Going Deeper (Chapter 11)

**The problem:** One round of attention + feed-forward gives the model a shallow understanding. It can spot simple patterns, but it can't handle complex reasoning.

**The solution:** We **stack** multiple transformer blocks on top of each other. Each block is the same structure—attention, feed-forward, normalization, residual connections—but the understanding gets deeper with each layer.

```
Block 1:  Learns basic patterns     → "pizza is a noun"
Block 2:  Understands relationships  → "love connects I to pizza"
Block 3:  Captures nuance            → "this is about food preference"
  ...
Block 12: Complex reasoning          → "the next word is probably about taste"
```

GPT-2 has 12 blocks. GPT-3 has 96. More blocks = deeper understanding (up to a point).

---

#### Stage 8: Making a Prediction (Chapter 12)

**The problem:** After all that processing, we have a rich numerical representation of each word. But we need an actual answer: what's the next word?

**The solution:** The **output head** takes the final representation and converts it into a probability for *every word in the vocabulary*.

**Our example:**
```
After processing "I love pizza", the model predicts:

  "delicious"  → 42.7%
  "and"        → 18.3%
  "is"         → 12.1%
  "because"    →  8.5%
  "!"          →  6.2%
  ... (thousands more words with tiny probabilities)
```

The model picks from this distribution. That's how ChatGPT generates text—one word at a time, each time looking at everything it's generated so far.

---

#### Stage 9: Learning (Chapters 13–14)

**The problem:** A brand-new transformer produces random garbage. It hasn't learned anything yet.

**The solution:** **Training**—we show the model billions of sentences and, for each one, we ask it to predict the next word. When it gets it wrong, we calculate how wrong it was and nudge all the numbers (called **weights**) slightly in the right direction. Repeat millions of times, and the model gradually gets better.

After training, we use the model for **inference**—giving it a prompt and letting it generate new text, one word at a time.

---

### The Full Flow

Here's every stage in one picture:

```
                        THE TRANSFORMER PIPELINE
                        ========================

    "I love pizza"
         │
         ▼
  ┌──────────────────┐
  │  1. TOKENIZE     │   Split text into tokens, look up IDs
  │     "I" → 123    │   "love" → 567    "pizza" → 999
  └────────┬─────────┘
           ▼
  ┌──────────────────┐
  │  2. EMBED        │   Each ID → list of numbers (meaning)
  │     123 → [0.2, -0.1, 0.5, ...]
  └────────┬─────────┘
           ▼
  ┌──────────────────┐
  │  3. ADD POSITION │   Encode where each word sits
  │     pos 0, 1, 2  │
  └────────┬─────────┘
           ▼
  ┌─────────────────────────────────────────┐
  │         TRANSFORMER BLOCK (×N)          │
  │  ┌───────────────────────────────────┐  │
  │  │  4. SELF-ATTENTION                │  │
  │  │     Words look at each other      │  │
  │  │     (with causal masking)         │  │
  │  ├───────────────────────────────────┤  │
  │  │  5. FEED-FORWARD NETWORK          │  │
  │  │     Each word processes privately │  │
  │  ├───────────────────────────────────┤  │
  │  │  + Residual connections           │  │
  │  │  + Layer normalization            │  │
  │  │  + Dropout                        │  │
  │  └───────────────────────────────────┘  │
  │         ↑ repeat N times ↑              │
  └────────┬────────────────────────────────┘
           ▼
  ┌──────────────────┐
  │  6. OUTPUT HEAD  │   Convert to probabilities
  │     → "delicious" 42.7%
  │     → "and"       18.3%
  │     → "is"        12.1%
  └──────────────────┘
```

That's the entire transformer, start to finish. Every chapter in this course zooms into one of these boxes and shows you exactly what's happening inside.

---

### The Running Example

Throughout this entire course, we'll follow the same sentence:

> **"I love pizza"**

Why this example?
- It's short (just 3 words), so the numbers stay manageable
- It's easy to reason about ("what word comes after 'I love pizza'?")
- It uses common, everyday words
- It's memorable—you won't forget it halfway through a chapter

Every time we learn a new concept, we'll apply it to "I love pizza" so you can see the actual numbers at every stage. No hand-waving, no "imagine this happens"—you'll see it happen.

We'll use simplified numbers throughout (like 6-dimensional embeddings instead of 768-dimensional), but the math works exactly the same way. The principles don't change when you scale up—only the size of the numbers changes.

---

### How to Read This Course

This course is designed to be worked through, not just read. Here's how to get the most out of it:

1. **Grab a pencil.** Seriously. When we show calculations, try them yourself. Understanding comes from doing, not just reading.

2. **Follow the numbers.** Every chapter shows concrete numbers flowing through the transformer. Trace them step by step. If a result surprises you, go back and figure out why.

3. **Don't skip ahead.** Each chapter builds on the one before. If you jump to attention without understanding embeddings, you'll be lost.

4. **It's okay to re-read.** Some concepts (especially self-attention) take more than one pass. That's normal. Even researchers re-read papers multiple times.

5. **Use the running example.** Whenever you're confused, go back to "I love pizza" and trace through what happens to it at the stage you're studying.

6. **Ask "why," not just "what."** For every formula, ask: *why does this work?* We'll always explain the intuition before the math.

---

### Chapter Summary

- A transformer processes text through a series of stages: **tokenize → embed → add position → self-attention → feed-forward → output prediction**
- This sequence is called the **transformer pipeline**, and every chapter in this course digs into one stage
- **Self-attention** (words communicating with each other) and the **feed-forward network** (individual processing) form a single **transformer block**, which gets repeated many times
- Stability tricks—**residual connections**, **layer normalization**, and **dropout**—keep everything running smoothly
- The final **output head** converts the model's understanding into a probability for every word in the vocabulary
- During **training**, the model learns from billions of examples; during **inference**, it generates new text
- We'll use **"I love pizza"** as our running example throughout the entire course

---

### What's Next?

Now that you've seen the full map, it's time to zoom in. Our first stop is the very beginning of the pipeline: how do we build the vocabulary that converts text into numbers? In Chapter 2, we'll create our word dictionary from scratch.

---

**Course navigation:** [Previous: Chapter 0 - What Are Transformers?](chapter-00-what-are-transformers.md) | [Next: Chapter 2 - Building Our Vocabulary](chapter-02-building-our-vocabulary.md)
