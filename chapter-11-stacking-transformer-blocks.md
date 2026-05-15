## Chapter 11: Stacking Transformer Blocks

### What You'll Learn

By the end of this chapter, you'll understand:
- What "stacking" means (spoiler: repeating the same process multiple times, each time building on the previous result)
- Why repeating transformer blocks makes the model smarter — and what each repetition learns
- How understanding builds up layer by layer, from simple patterns to deep reasoning
- Why models like GPT-3 repeat this process 96 times (and what each repetition contributes)

### Building on Previous Chapters

In **Chapters 6–10**, we built one complete **transformer block** — a single processing unit that contains:
- **Multi-head attention** (words gather context from each other)
- **Causal masking** (ensuring tokens only look at past words, not future ones)
- **Feed-forward network** (each word processes its gathered information independently)
- **Residual connections + LayerNorm** (shortcuts and balancing that make deep networks possible)
- **Dropout** (randomly turning off neurons during training to prevent memorization)

That single block can already do useful work — but one block alone is like reading a book only once. You get the basic plot, but you miss the subtleties, the character motivations, the hidden themes. To truly understand something, you need to go through it **multiple times**, each pass building on what you learned before.

That's exactly what we'll do now: **stack** (repeat) these blocks multiple times to create a model that understands language deeply.

### Where We Are in the Pipeline

```
Input Text → Tokenization → Embeddings + Positional Encoding
                                    ↓
                    ┌──────────────────────────────┐
                    │  Transformer Block 1         │ ← Built in Ch 6-10
                    │  ├─ Multi-Head Attention     │
                    │  ├─ Causal Masking           │
                    │  ├─ Residual + LayerNorm     │
                    │  ├─ Feed-Forward Network     │
                    │  ├─ Dropout                  │
                    │  └─ Residual + LayerNorm     │
                    └──────────────────────────────┘
                                    ↓
                    ┌──────────────────────────────┐
                    │  Transformer Block 2         │
                    │  (same structure, different   │
                    │   learned numbers inside)    │
                    └──────────────────────────────┘
                                    ↓
                                   ...
                                    ↓
                    ┌──────────────────────────────┐
                    │  Transformer Block N  ← YOU ARE HERE
                    │  (Repeat N times total!)     │
                    └──────────────────────────────┘
                                    ↓
                            Output Layer → Predictions
```

---

### What Does "Stacking" Actually Mean?

When we say **"stacking transformer blocks"**, we simply mean: **take the output of one block and feed it as the input to the next block**. Then repeat.

Think of it like an **assembly line in a factory**. Every station on the assembly line has the same set of tools (a welder, a painter, a quality checker), but each station does something **different** with those tools:
- Station 1 welds the frame together
- Station 2 welds the doors on
- Station 3 welds the roof on

Same tools, different jobs. Each station takes what the previous station produced and makes it better.

In a transformer, each "station" (block) has the same structure — attention, masking, feed-forward network, residual connections, LayerNorm, dropout — but the **learned numbers** inside each block are different. Each block has discovered its own specialty during training.

> **Wait, what does "same structure, different learned numbers" mean?**
>
> Every transformer block has the exact same *architecture* — the same arrangement of attention, feed-forward network, etc. But each block has its own set of **parameters** (the numbers the model learns during training). Think of it like multiple classrooms that all have the same layout — desks, whiteboard, projector — but each classroom has a different teacher who teaches a different subject. Same room design, different knowledge inside.

---

### The Complete Block (Quick Reminder)

Before we stack, let's remind ourselves what's inside ONE transformer block — the thing we're going to repeat:

```
Input (word representations from previous block)
  ↓
Multi-Head Attention    ← Words look at each other to gather context
  ↓
Dropout                 ← Randomly turn off some connections (training only)
  ↓
Add (Residual) + LayerNorm  ← Add shortcut, then re-balance
  ↓
Feed-Forward Network    ← Each word processes what it learned
  ↓
Dropout                 ← Randomly turn off some connections (training only)
  ↓
Add (Residual) + LayerNorm  ← Add shortcut, then re-balance
  ↓
Output (improved word representations)
```

Now imagine copying this entire block and lining up multiple copies end-to-end. That's stacking!

---

### How Stacking Works: The Flow

Here's the full picture of data flowing through a stack of blocks:

```
"I love pizza"
      ↓
  [Embeddings + Positional Encoding]
      ↓
      ↓  Initial word representations (numbers for each word)
      ↓
┌─────────────────────────────────────────┐
│  BLOCK 1                                │
│  Attention → FFN → Residual → LayerNorm │
│  (Learns: basic grammar, word types)    │
└─────────────────────────────────────────┘
      ↓  Slightly improved word representations
      ↓
┌─────────────────────────────────────────┐
│  BLOCK 2                                │
│  Attention → FFN → Residual → LayerNorm │
│  (Learns: word relationships, phrases)  │
└─────────────────────────────────────────┘
      ↓  Even better word representations
      ↓
┌─────────────────────────────────────────┐
│  BLOCK 3                                │
│  Attention → FFN → Residual → LayerNorm │
│  (Learns: meaning, intent, tone)        │
└─────────────────────────────────────────┘
      ↓  Rich, deeply understood representations
      ↓
  [Output Layer → Predictions]
```

Each block takes in word representations, improves them a little, and passes them to the next block. By the end, the word representations have been refined many times and capture deep, nuanced meaning.

> **Wait, what are "word representations"?**
>
> Remember from earlier chapters: each word is represented as a list of numbers (a vector). These numbers encode information about the word. As the data flows through more blocks, these numbers get updated to encode **more and more information** — not just "what word is this?" but "what does this word mean in this specific context?"

---

### Why Stack? The Power of Depth

**Depth** means the number of times we repeat the block — how many blocks we stack on top of each other. But why does repeating the same type of processing help?

Here's the key insight: **each repetition builds a higher level of understanding on top of the previous one.** This is like how humans learn to read:

1. **First, you learn letters:** A, B, C...
2. **Then you combine letters into words:** C-A-T = "cat"
3. **Then you combine words into sentences:** "The cat sat on the mat."
4. **Then you understand what sentences mean:** Someone is describing where a cat is sitting.
5. **Then you understand WHY someone said it:** Maybe they're writing a children's book, or describing a scene.

You can't skip steps. You can't understand the meaning of a sentence without first knowing what the words are. You can't know the words without first knowing the letters. Each level of understanding **depends on the one below it**.

This layered understanding is what we call a **feature hierarchy** — a stack of increasingly sophisticated levels of understanding, where each level builds on the one before it. The word "feature" here just means "something the model has learned to recognize."

> **Wait, what does "feature hierarchy" mean in plain English?**
>
> It's like a pyramid of understanding. The bottom level recognizes simple things (individual letters, basic patterns). The middle level recognizes medium-complexity things (words, phrases, grammar). The top level recognizes complex things (meaning, sarcasm, logical reasoning). Each level is built on top of the levels below — that's what makes it a "hierarchy."

Each time we add another block, we add another level to this pyramid. More blocks = deeper understanding. That's why **depth matters**.

---

### What Does Each Layer Actually Learn?

Let's get concrete. Here's what different blocks tend to learn, using our example sentence: **"I love pizza"**

#### Block 1: The Basics (Grammar and Word Types)

The first block learns the simplest patterns — like recognizing that "I" is a pronoun, "love" is a verb, and "pizza" is a noun.

```
After Block 1:
  "I"     → [It's a pronoun. It's the subject. It's at the start.]
  "love"  → [It's a verb. It's in present tense.]
  "pizza" → [It's a noun. It's a thing.]
```

This is purely mechanical — recognizing patterns without truly understanding meaning. Like a child who can identify letters but doesn't really understand the story yet.

#### Block 2: Relationships and Phrases

The second block builds on Block 1's work. Now that it knows the word types, it can understand how words **relate to each other**.

```
After Block 2:
  "I"     → [Subject of the sentence, connected to the verb "love"]
  "love"  → [Positive emotion verb, connects subject "I" to object "pizza"]
  "pizza" → [Object being loved, it's a food, connected to verb "love"]
```

Now the model understands phrases: "love pizza" means enjoying pizza. The words aren't isolated anymore — they're connected.

#### Blocks 3–6: Deeper Meaning, Context, Tone, and Intent

With more blocks, the model builds up to abstract understanding:

```
After Block 3+:
  "I"     → [Someone expressing a personal food preference, casual/informal tone]
  "love"  → [Strong positive preference (not literal romantic love), implies 
              repeated positive experiences with pizza]
  "pizza" → [The end of a preference statement, the model expects the 
              conversation might continue with related food discussion]
```

The model now understands not just WHAT the words are, but what the speaker MEANS. It understands tone (casual), intent (expressing a preference), and can even anticipate what might come next.

> **Wait, how does repeating the same structure lead to different understanding?**
>
> Remember: each block has its own set of learned parameters (numbers). During training, Block 1's parameters naturally settle into recognizing basic patterns because that's what's most useful for Block 2 to build on. Block 2's parameters settle into recognizing relationships because that's most useful for Block 3. And so on. The blocks **self-organize** into a hierarchy during training — nobody programs each block to learn specific things. It happens naturally!

---

### Real-World Scale: How Deep Are Actual Models?

The **depth** (number of stacked blocks) is a **hyperparameter** — a design choice that humans make before training. Here's how deep popular models are:

| Model | Number of Blocks (Depth) | Total Parameters |
|-------|--------------------------|-----------------|
| GPT-2 Small | 12 | 117 million |
| GPT-2 Medium | 24 | 345 million |
| GPT-2 Large | 36 | 774 million |
| GPT-2 XL | 48 | 1.5 billion |
| GPT-3 | 96 | 175 billion |
| GPT-4 | Not publicly disclosed | Believed to be significantly larger |

> **Wait, what are "parameters"?**
>
> Parameters are **the numbers the model learns** during training. Every weight in every attention head, every number in every feed-forward network, every value in every LayerNorm — these are all parameters. More blocks = more parameters = more capacity to learn. Think of parameters as the model's "brain cells" — more brain cells means more capacity for knowledge, but also more data and time needed to train.

Notice the pattern: doubling the depth roughly triples the parameter count (because each block adds millions of learned numbers). This is why bigger models are so much more capable — they have more "levels" in their understanding pyramid.

---

### The Abstraction Ladder: A 96-Layer Deep Dive

For a massive model like GPT-3 with 96 blocks, the layers organize into three major zones. **Abstraction** here means higher-level understanding — like going from seeing individual pixels, to recognizing shapes, to identifying faces, to understanding emotions on those faces.

#### Early Blocks (1–20): Learning the Alphabet and Grammar

**What happens here:** The model learns the building blocks of language.

**Like a child learning to read:**
- Age 2–3: "A is for Apple! B is for Ball!"
- Recognizes individual letters and sounds
- Can identify simple word patterns

**What the model learns:**
- **Blocks 1–3:** "This is the letter 't', this is 'h', together they make a pattern"
- **Blocks 4–7:** "These patterns form parts of speech — nouns, verbs, adjectives"
- **Blocks 8–12:** "Subjects usually come before verbs in English"
- **Blocks 13–20:** "These words often appear together: 'peanut butter', 'New York'"

**Example:** After Block 10, when seeing "The cat":
```
Model thinks: "Okay, 'The' is a determiner (article), 'cat' is a noun.
This is a noun phrase pattern."
```

Still very mechanical — recognizing patterns, not understanding meaning!

#### Middle Blocks (20–60): Understanding What Words Mean

**What happens here:** The model starts connecting words to concepts and meanings.

**Like a child in elementary school:**
- Age 7–10: Reads full sentences and understands stories
- Learns that "big", "large", "huge" mean similar things
- Understands relationships: "A dog is an animal", "Paris is a city in France"

**What the model learns:**
- **Blocks 20–30:** "Dog, puppy, canine all refer to the same type of creature"
- **Blocks 31–40:** "Bank (financial) is different from bank (river edge) based on context"
- **Blocks 41–50:** "Paris is the capital of France — entity relationships"
- **Blocks 51–60:** "If it's raining, people use umbrellas — causal understanding"

**Example:** After Block 40, when seeing "The cat sat on the":
```
Model thinks: "Cat is a specific type of animal. They sit on physical objects. 
Next word is probably a noun like 'mat', 'chair', 'sofa' — something 
cat-sized and sittable."
```

Now understanding MEANING, not just patterns!

#### Late Blocks (60–96): Abstract Reasoning and Logic

**What happens here:** The model performs complex reasoning and makes inferences.

**Like a teenager or adult:**
- Age 15+: Can debate, understand metaphors, make logical arguments
- Understands implied information
- Can reason about hypotheticals

**What the model learns:**
- **Blocks 60–70:** "If A implies B, and B implies C, then A must imply C" (logical chains)
- **Blocks 71–80:** "The keys that I put on the table this morning are gone" (tracking information across long distances)
- **Blocks 81–90:** Understanding sarcasm, tone, implied meanings
- **Blocks 91–96:** Complex multi-step reasoning, integrating knowledge across domains

**Example:** After Block 90, when seeing "The lawyer said the contract was ironclad, but":
```
Model thinks: "'Ironclad' means very strong/unbreakable. 'But' signals a 
contradiction coming. Next word likely expresses doubt or finding a problem: 
'unfortunately', 'however', 'the', 'she'...
This requires understanding legal contexts, metaphor ('ironclad'), 
and discourse structure ('but')."
```

Performing genuine abstract reasoning!

---

### Visualizing the Abstraction Pyramid

```
Block 96 →  Philosophy & Abstract Reasoning
Block 80 →  Complex Understanding & Inference
Block 60 →  Meaning & Concepts  
Block 40 →  Word Relationships & Semantics
Block 20 →  Grammar & Syntax Patterns
Block 10 →  Parts of Speech
Block 1  →  Basic Word Patterns

Input: Raw word embeddings + positions
```

**Each block builds on the previous!** Just like you can't do calculus before learning algebra, the model can't do reasoning (Block 90) without first learning word meanings (Block 40).

---

### Watching It Happen: "I love pizza" Through 3 Blocks

Let's use a small example with $N = 3$ blocks to see this in action. Watch how the numbers representing "I" evolve as they pass through each block:

**After Block 1:** $[0.583, -1.651, 1.185, 0.214, -1.010, 0.680]$
- The model has gathered basic information: "I" is a pronoun, it's at the start of a sentence, it's the subject

**After Block 2:** $[0.721, -0.893, 0.567, 0.991, -0.445, 0.289]$
- Now it knows: "I" is connected to "love," which suggests positive sentiment; "pizza" comes later, indicating this is about food preferences

**After Block 3:** $[0.834, -0.671, 0.403, 1.124, -0.289, 0.156]$
- The representation has been refined: "I" in the context of "I love pizza" conveys enthusiasm about food, informal conversational tone, personal preference statement

Notice how the numbers change after each block! Each set of numbers encodes **more information** than the previous one. The final numbers capture not just "this word is 'I'" but "this is someone casually expressing enthusiasm about pizza."

> **Wait, how can a list of 6 numbers encode all of that?**
>
> In real models, each word is represented by **thousands** of numbers (GPT-3 uses 12,288 numbers per word!). We're using 6 here just to keep the example readable. With thousands of numbers, there's plenty of room to encode grammar, meaning, tone, intent, and more.

---

### Why Residual Connections Make Stacking Possible

You might wonder: if we're stacking 96 blocks, won't the information from early blocks get lost or distorted by the time it reaches Block 96?

This is exactly why we need **residual connections** (the "shortcuts" from Chapter 8). Each block adds its improvements **on top of** the original input rather than replacing it. So even at Block 96, the model still has access to the basic patterns learned in Block 1. Without residual connections, stacking more than about 10 blocks would cause the model to stop learning effectively — the signal would get too distorted.

---

### The Key Takeaway: Same Structure, Growing Understanding

Think of stacking like **reading a book multiple times**:

- **First read** (Block 1): You understand the basic plot — who the characters are and what happens.
- **Second read** (Block 2): You notice the character motivations, the foreshadowing, the subplots.
- **Third read** (Block 3): You understand the themes, the author's message, the symbolism.
- **Fourth read** (Block 4): You appreciate the writing style, the word choices, the cultural references.

Each read uses the **same process** (reading words on a page), but each time you extract **deeper meaning** because you're building on what you understood from the previous read.

That's exactly what stacking transformer blocks does. Same structure, repeated. Each repetition builds on the last. The result is deep, nuanced understanding of language.

---

### Chapter Summary

**Key Concepts:**
- **Stacking** means repeating the same transformer block multiple times, each time feeding the output of one block as the input to the next
- **Each block has identical architecture but different parameters** — same structure (attention + FFN + residual + LayerNorm + dropout), but each block learns its own unique set of numbers during training
- **Depth** (the number of stacked blocks) determines how sophisticated the model's understanding can be
- **Feature hierarchy** — understanding builds up level by level, like letters → words → sentences → meaning
- **Early blocks (1–20):** Learn grammar, word types, simple patterns
- **Middle blocks (20–60):** Learn meanings, relationships, disambiguation
- **Late blocks (60–96):** Perform abstract reasoning, understand sarcasm, draw complex inferences
- **Residual connections** are essential — without them, we couldn't stack more than ~10 blocks effectively

**Remember:**
- Depth is crucial — more blocks = more sophisticated understanding
- Each block refines the word representations incrementally
- The blocks self-organize during training: nobody manually assigns "Block 1 learns grammar" — it emerges naturally
- Without residual connections, we couldn't stack this many blocks effectively

### What's Next?

We've built and stacked our transformer blocks. Next, we'll learn how to convert the final representations into actual word predictions with the output head — the component that transforms rich contextual vectors into a probability distribution over the entire vocabulary.

---

**Course navigation:** [Previous: Chapter 10 - Dropout](chapter-10-dropout.md) | [Next: Chapter 12 - The Output Head](chapter-12-output-head.md)
