# Reading research papers

How I read a paper so that I actually understand it, plus one note per paper I read (copy [TEMPLATE.md](TEMPLATE.md)).

```mermaid
flowchart LR
    P1["Pass 1 · 10 min<br/>title, abstract, intro,<br/>headings, conclusion<br/>→ the five Cs"] --> D{"worth it?"}
    D -- no --> S["one line in<br/>the list below"]
    D -- yes --> P2["Pass 2 · 1 h<br/>figures, method, results<br/>→ 3-sentence summary"]
    P2 --> M["Maths pass<br/>derive the key equation<br/>on paper, check shapes"]
    M --> P3["Pass 3 · rebuild<br/>re-implement the smallest<br/>piece, reproduce 1 number"]
    P3 --> O["Output<br/>3 open questions<br/>1 extension idea → IDEAS.md"]
```

## The method

Based on S. Keshav, *How to Read a Paper* (2007, the "three-pass method"), with two passes added for depth:
deriving the maths and reproducing a result in code.

### Pass 1: the bird's-eye view (5–10 minutes)
Read **only** the title, abstract, introduction, section and sub-section headings, the conclusion, and glance at the
references. Then answer the **five Cs**:
**Category** (new method? analysis? system?), **Context** (which papers is it built on?), **Correctness** (do the
assumptions look valid?), **Contributions** (what is claimed to be new?), **Clarity** (is it well written?).
Most papers stop here, and that is fine.

### Pass 2: the content (about 1 hour)
- **Figures and tables first.** The main figure usually *is* the paper. For each plot: what are the axes, what is
  compared, and is the difference bigger than the noise?
- Read the method as a **pipeline**: input → steps → output. Sketch it.
- Skip proofs and long derivations for now; **mark** them.
- Mark unknown terms and the references you'd need. Look up a term only when it blocks understanding.
- End with the **3-sentence summary in my own words**: problem, key idea, evidence. If I can't write it, I
  haven't understood it yet: re-read the intro and the main figure.

### Maths pass: derive the key equation (30–60 minutes)
Find the **one** equation the method rests on (the loss, the update rule, the approximation). Write every symbol
with its **shape**, then derive it on paper as I do for backprop. Check one step numerically in NumPy when possible.
Most "I don't get this paper" moments are one unexplained symbol.

### Pass 3: rebuild it (hours, only for key papers)
Keshav calls this *virtually re-implementing* the paper: make the same assumptions and recreate the work. My
version is to **actually** re-implement the smallest piece and reproduce one number or one figure (on MNIST, or on
the ESP32). This finds the hidden assumptions and missing details, and it is the strongest kind of understanding.

### Read critically, every time
For efficient-ML papers in particular:
- **Fair comparison?** Same base model, same accuracy, same training budget; baselines tuned, not straw men.
- **Real measurements?** Latency and energy measured on actual hardware, or only FLOPs / MACs / parameter counts
  (which often don't predict speed; see the roofline entry in the [FAQ](../FAQ.md)).
- **Variance:** several seeds and error bars, or one lucky run?
- **Ablations:** which component actually produces the gain?
- **Scale:** only MNIST / CIFAR, or also ImageNet-scale data or real deployments?
- **What is missing?** What would I have measured that they didn't?

### What every paper should leave behind
1. A note from [TEMPLATE.md](TEMPLATE.md) in this folder.
2. **Three questions that the paper does not answer.** These are the seeds of research.
3. **One extension idea**, logged in [IDEAS.md](../IDEAS.md) with a prediction written before testing.

## Habits
- **One paper a week** with this framework beats five skimmed papers.
- **Find related work** with Semantic Scholar (citations and references), Connected Papers (a graph of
  neighbours) and Google Scholar's "cited by" (what came *after* the paper).
- **Read the newest version** on arXiv, and look for the official code and the talk video: a 15-minute talk
  is often the best Pass 1.
- **Keep a reference manager** (Zotero, free) so notes and PDFs stay together.
- **Don't fall into the reference rabbit hole:** read a cited paper only when its idea blocks understanding of this one.

## Papers read

| Paper | Year | Passes | One-line takeaway | Note |
|---|---|---|---|---|
| | | | | |
