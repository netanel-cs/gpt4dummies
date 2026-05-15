## Chapter 2: Building Our Vocabulary (The Dictionary)

Before a transformer can understand language, it needs a dictionary — a fixed set of tokens it recognizes. This chapter builds that dictionary from scratch, explaining why we choose 50,000 tokens, what trade-offs that involves, and how every word (or word piece) gets a unique numeric ID. Think of it as printing the student roster before the first day of school.

### What You'll Learn

- Why computers need a finite vocabulary to process text
- How vocabulary size affects model cost and expressiveness
- What special tokens are and why they exist
- The trade-off between vocabulary size and embedding table memory

### Building on Previous Chapters

In **Chapter 1 — The Complete Pipeline**, you saw the full transformer journey from raw text to predicted output. This chapter zooms into the very first step of that pipeline: turning human language into a numbered list the computer can work with.

### Where We Are in the Pipeline

```
Input Text
    ↓
┌───────────────────────────┐
│   VOCABULARY (Chapter 2)  │  ◄── YOU ARE HERE
└─────────────┬─────────────┘
              ↓
     Tokenization (Ch. 3)
              ↓
       Embeddings (Ch. 4)
              ↓
  Positional Encoding (Ch. 5)
              ↓
    Self-Attention (Ch. 6)
              ↓
        ... more layers ...
              ↓
          Output
```

---

### Our Vocabulary Setup

Let's build a vocabulary of **50,000 tokens**. Why exactly 50,000?

First, understand that a "token" can be a whole word, part of a word, or even a single letter. The number 50,000 is a sweet spot:

- **Too few tokens (e.g., 10,000):** Many words wouldn't fit, so we'd break everything into tiny pieces. "Unbelievable" might become "un", "believ", "able"—harder for the model to understand
- **Too many tokens (e.g., 500,000):** We'd have a word for everything, but it creates a HUGE lookup table that's expensive to store and search through
- **50,000 is just right:** Covers most common English words plus frequent subwords, without being wasteful

Real systems use similar sizes: GPT-3 uses 50,257, and some frontier systems use vocabularies on the order of 100,000 tokens.

Here's what our vocabulary looks like:

```
Token ID    Token
--------    -----
0           <pad>     (special: padding)
1           <start>   (special: start of text)
2           <end>     (special: end of text)
...         ...
123         "I"
567         "love"
999         "pizza"
1234        "the"
2001        "cat"
5678        "running"
...         ... (up to 50,000)
```

Imagine organizing a massive library. You could shelve books by title alphabetically, but that's slow to search. Instead, you give each book a unique number—book #42 is always in the same spot. When someone wants "Pride and Prejudice," you look up its number (say, #15,234) and go straight to it. Same idea here: "pizza" is always token #999.

**The trade-off:** Smaller vocabularies mean less memory (fewer entries to store), but words get chopped into more pieces. Larger vocabularies keep words intact, but the lookup table gets huge. Modern transformers need to multiply every single vocabulary entry by their embedding size, so 50,000 × 12,288 dimensions = 614 million numbers just for the vocabulary! That's why size matters.

---

### Chapter Summary

- A vocabulary is a fixed mapping from tokens (words or sub-words) to integer IDs.
- We chose **50,000 tokens** as a practical sweet spot between coverage and memory cost.
- Special tokens like `<pad>`, `<start>`, and `<end>` handle structural needs.
- The vocabulary table is the very first thing built — everything downstream depends on it.
- Real models (GPT-3, etc.) use similar vocabulary sizes.

### What's Next?

We now have a dictionary, but we haven't yet decided *how* to chop up arbitrary input text into tokens that appear in that dictionary. What happens when someone types "cryptocurrency" — a word that isn't in our 50,000-entry list? In **Chapter 3: Tokenization**, we'll learn Byte-Pair Encoding (BPE), the clever algorithm that breaks unknown words into known pieces so every input can be represented.

---

**Course navigation:** [Previous: Chapter 1 - The Complete Pipeline](chapter-01-the-complete-pipeline.md) | [Next: Chapter 3 - Tokenization](chapter-03-tokenization.md)
