## Chapter 21: Quick Quizzes (Test Yourself!)

You've journeyed through the entire transformer architecture—from embeddings to ChatGPT. This chapter is your self-assessment checkpoint: fifteen questions that cover every major concept in the course. Use them to confirm what you've internalized and to spot any topics worth revisiting.

### What You'll Learn

By the end of this chapter, you'll be able to:
- **Verify** your understanding of every core transformer concept
- **Identify gaps** in your knowledge for targeted review
- **Articulate** key design decisions in your own words

### Building on Previous Chapters

These questions span the full course: embeddings (Chapter 4), positional encoding (Chapter 5), attention (Chapter 6), causal masking (Chapter 7), feed-forward networks (Chapter 8), residual connections (Chapter 9), dropout (Chapter 10), stacking (Chapter 11), the output head (Chapter 12), training (Chapter 13), inference (Chapter 14), hyperparameters (Chapter 15), troubleshooting (Chapter 16), advanced techniques (Chapter 17), the complete pipeline (Chapter 18), pre-training and fine-tuning (Chapter 19), and the three architectures (Chapter 20).

---

### Quick Check

1. **Why do we add position signals?**
   - So the model knows "I love pizza" is different from "pizza love I."

2. **What's attention like?**
   - A word looking around the sentence and listening most closely to the words that matter most.

3. **Why do residual connections help?**
   - They preserve the original signal and give gradients a direct path backward through deep stacks.

4. **What does dropout do?**
   - It randomly removes some pathways during training so the model learns more robust patterns instead of relying too heavily on one path.

5. **What's softmax?**
   - It turns raw scores into a probability distribution that adds up to 100%.

6. **Why scale attention by $\sqrt{d_k}$?**
   - To keep dot products from getting too large and making softmax overly extreme.

7. **What's the computational complexity of self-attention?**
   - Roughly $O(n^2 d)$, where $n$ is sequence length and $d$ is dimension.

8. **Why is LayerNorm useful in transformers?**
   - It normalizes each token's features independently, which keeps activations stable even when sequence lengths and batch contents vary.

9. **What's the purpose of multi-head attention?**
   - It lets the model look for multiple kinds of relationships at the same time, then combine those perspectives.

10. **Which transformer architecture did we learn?**
   - Decoder-only (GPT-style), used for text generation, chatbots, and code completion.

11. **What's the main difference between encoder and decoder?**
   - Encoders can see the full input at once; decoders only see the past and generate step by step.

12. **When would encoder-decoder be useful?**
    - When you want to read one complete input and produce a different output, such as translation, summarization, or text transformation.

13. **What's the difference between pre-training and fine-tuning?**
    - Pre-training builds general language ability; fine-tuning adapts that ability to a specific task or domain.

14. **How is a ChatGPT-style assistant different from a base GPT model?**
    - ChatGPT adds instruction tuning and alignment training so it follows requests and behaves more helpfully.

15. **Do you need millions of dollars to use transformers for your project?**
    - No. Training frontier models from scratch is expensive, but using or adapting existing models is much more accessible.

---

### Chapter Summary

These fifteen questions cover the core ideas of the entire course. If you can answer each one confidently in your own words, you have a solid understanding of transformer architecture, training, inference, and deployment.

### What's Next?

Head to Chapter 22 for recommended resources, next steps, and ideas for where to take your transformer knowledge from here!

---

**Course navigation:** [Previous: Chapter 20 - Three Transformer Architectures](chapter-20-three-transformer-architectures.md) | [Next: Chapter 22 - Going Further](chapter-22-going-further.md)
