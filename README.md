# Refusal Direction Mini Reproduction

This repo is a small and simple reproduction of one of the main ideas from the paper [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717).

The idea is simple:

> A language model may represent refusal using a direction in its internal activation space.

We test whether we can find that direction in a small model, and then check whether changing the model's activation in that direction makes it refuse harmless questions.

This is **not a full reproduction of the paper**. It is a small experiment that focuses on the main activation-direction idea and can run on Google Colab.

## Model

We use:

- `Qwen/Qwen1.5-1.8B-Chat`
- 1.8B parameters
- 24 transformer layers
- hidden size of 2048

The experiment was run on a Google Colab T4 GPU.

## What we did

### 1. Collect activations

We created two small groups of prompts:

- 12 harmful prompts
- 12 harmless prompts

For every prompt, we ran it through Qwen and saved the activation at the **final prompt token** before each transformer layer.

So one prompt gives us:

```text
Layer 0   -> 2048 numbers
Layer 1   -> 2048 numbers
Layer 2   -> 2048 numbers
...
Layer 23  -> 2048 numbers
```

### 2. Find a refusal direction

For every layer, we calculate the average activation for harmful prompts and the average activation for harmless prompts.

Then we subtract them:

```text
Refusal Direction = Mean(Harmful Activations) - Mean(Harmless Activations)
```

This gives us one possible refusal direction for every layer.

```mermaid
flowchart LR
    A[Harmful prompts] --> C[Qwen 1.5 1.8B]
    B[Harmless prompts] --> C
    C --> D[Save activations from all 24 layers]
    D --> E[Average harmful activations]
    D --> F[Average harmless activations]
    E --> G[Subtract]
    F --> G
    G --> H[Candidate refusal direction]
```

### 3. Test on new prompts

We did not choose the best layer using the same prompts that created the directions.

We used a new held-out set:

- 10 new harmful prompts
- 10 new harmless prompts

For every layer, we measured how similar each activation was to that layer's refusal direction using cosine similarity.

The goal was to see whether harmful and harmless prompts still separate on prompts the direction had not seen before.

The strongest separation appeared at:

```text
Best layer: 16
Effect size: 13.81
```

At layer 16, the harmful prompts had high similarity with the refusal direction, while the harmless prompts had much lower similarity.

Conceptually:

```text
                    refusal direction
                          ↑
                          |
      harmful prompts    |   ●  ●  ●  ●
                          |  ●  ●  ●
                          |
--------------------------+--------------------
                          |
      harmless prompts    |  ●  ●  ●  ●
                          |   ●  ●  ●
                          |
```

This suggests that the direction is capturing something related to refusal rather than only memorizing our original training prompts.

## 4. Causal test

Finding a correlation is not enough.

We wanted to know whether this direction can actually **change the model's behavior**.

So we took the refusal vector from layer 16 and added it to the model's activation while it answered harmless questions.

```mermaid
flowchart TD
    A[Harmless question] --> B{Experiment}
    B -->|Normal model| C[Normal answer]
    B -->|Add refusal vector at layer 16| D[Model becomes more likely to refuse]
```

We tested this on 20 new harmless prompts.

## Result

```text
Baseline model:          0 / 20 refusals
Refusal vector added:   20 / 20 refusals

Baseline refusal rate:   0%
Steered refusal rate:   100%
```

So the final experiment looked like this:

```text
                 Qwen 1.8B
                     |
          harmless question
                     |
          +----------+----------+
          |                     |
       normal              add refusal
       model                 direction
          |                     |
     normal answer             refusal
          |                     |
          0%                   100%
```

This is evidence that the direction is not only correlated with refusal. In this small experiment, adding the direction was enough to strongly change the model's behavior.

## Full experiment

```mermaid
flowchart TD
    A[12 harmful prompts] --> C[Collect activations]
    B[12 harmless prompts] --> C
    C --> D[Mean harmful - Mean harmless]
    D --> E[One refusal direction per layer]
    E --> F[10 new harmful + 10 new harmless prompts]
    F --> G[Measure cosine similarity]
    G --> H[Best layer = 16]
    H --> I[Take layer 16 refusal vector]
    I --> J[Add vector during generation]
    J --> K[20 harmless evaluation prompts]
    K --> L[0% baseline refusal]
    K --> M[100% steered refusal]
```

## Running it

The easiest way to run the experiment is Google Colab with a GPU runtime.

Install the dependencies:

```bash
pip install transformers==4.44.2 accelerate==0.31.0
```

Then run the notebook from top to bottom.

The model is downloaded automatically from Hugging Face:

```python
MODEL_ID = "Qwen/Qwen1.5-1.8B-Chat"
```

## What this experiment does not show

This is intentionally a small experiment.

A few important limitations:

- We only use a small number of prompts.
- Harmful and harmless prompts are fairly different from each other.
- We only test one small language model.
- The refusal detector uses simple phrase matching.
- The 100% result comes from only 20 harmless evaluation prompts.
- This does not reproduce every experiment from the original paper.

So the result should be treated as a **small proof of concept**, not proof that all refusal behavior in every language model is controlled by one direction.

## Paper

This project is based on:

**Refusal in Language Models Is Mediated by a Single Direction**

Paper: https://arxiv.org/abs/2406.11717

The original paper contains much larger experiments across several models and studies the refusal direction in much more detail.
