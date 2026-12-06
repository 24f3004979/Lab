# Sequence Modeling

A special class of dataset, where sequence itself matters a lot into finding pattern and understanding the dataset, like brain signals, stock prices, weather forcasting.

## Language Modeling

1. Make neural network understand words

spliting data into atomic unit, encoding each words with number which builds the vocabulary. tokenization based on words would be more good then char based spliting.
`read data -> tokenization -> create vocab`

**Goal with LLM** : What is the probability of given sequence of words, model estimates the joint probability through chain rule.

The conditional modeling through chainiing multiple probability becomes computationaly expensive.

2. Building the dataset for neurals

We pose the text dataset for a supervision task, through modeling the words into `next-toeken-prediction` scope, where we take the words place it in x, then target becomes the natural next word to predict. With two major sampling technique, random sampling and sequential partitioning.

+ Random sampling
Randomly building the subsequence pair from the dataset, through random unit extraction and its next unit through one position shift and building its pair.

**Evaluation ways**
With perplexity measure we check how much confident model is, with this score which measures from how many uncertainity model have made this sequence, lower the perplexity good the result.


## Recurrent neural network 

Memory based model for sequence dataset. With markov n-grams fixed memory.
with modeling the context thrugh the probability chaining, parameter requirement grows exponentially,

**Variable sequence length not variable vector length**, Model could take variable units, but all units would be of equal length.

Memory constraints, with dependency chain of elements in sequence, computational constraints makes it harder to mentain the context from long chain of dependency.

### Latent Hidden state
With $h_{t-1}$ representing the previous networks extract helping for predicting the following element, previous information is sequentially rolled into $h_t$

Instead of mantaining the entire context, model compresse the previous context into a vector helping the future prediction.

**Loop with memory** = **Flowing river with drinking straw**

### Basic structural flow with RNN

For a given unit of neuron, a combination of channels comes into picture, history node joins the current node along with current input joins with a weight with history and current input, perticular unit can make prediction.

*RNN also shares weight thus at each iterative unit the weights would be shared and updated instead of computing from ground up*

### Computation in RNN neuron

+ $W_{xh}$ : weight for current input
+ $W_{hh}$ : previous hidden state MEMORY WEIGHT
+ $W_{hy}$ : weight for predicting y from its current state

### Weight update rules and complexity

Detailed mathematical domain needs to be explored in order to understand the details of gradient computation through the back-time-propagating manner in order to understand the gradient update of the RNNs network.

we solve through gradient clipping for the exploding gradient descent, along with truncated back propagation unit for the vanishing gradient condition.

---

## Challenges with training RNN

1. Exploding gradients : With weight matrix eigen values approaching one or near one the weights could explode, due to internal weight sharing mechanism, clipping the gradients with a range through preserving the direction but not the magnitude

2. Vanishing gradients : Gradients being less then one, gradients shrinken exponentially. resulting network wont learn long range dependency of the dataset.model forgets what took place earlier.

## LSTM : Long short term memory

+ Fundamental ideas, `gradient flow` creating multiple connection flow for the actual gradient flow in network, the skip connection route we had in `resnet` architechture.
+ Cognitive idea : retaining some portion of previous calculations, new calculation is some old calculation * factor + current calculations. idea of retaining memory.

