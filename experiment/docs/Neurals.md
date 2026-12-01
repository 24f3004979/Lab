# Neural networks

"Machine of this kind behave in very complicated manner when number of unit is large"

Neural network are the fundamental unit for learning pattern from dataset. Used in many areas for modeling complicated patterns from dataset. With multiple units working in separate layers we term it **Neural network** since they are connected to each other layer in a mesh, With multiple  such units working together termed as *Deep neural network* for learning patterns.

Mathematical structure is really simmilar with logisitc regression but with hidden layer non-linear activation function it makes the difference into learning pattern in more nice way.

Investigation topic : <br>
+ **Single neuron based model can perform good then logistic regresion model how and why ?**
+ What is the mathematical strcutrue of simple neuron and how does it learns pattern ?

---

### Neural special

With usual machine learning we buid the final model through personal crafted features for feeding the model, which in case of neural network dont need to make that extraction pipeline for network to work well,
Deep network can already do representational learning at really good level.

Q : What if we provide rich set of features from the dataset, How would this help the neural network to learn the better way ?, since if we implement simple feature extraction pipeline before hand then the actual core networks would learn more deep structure or extract the more required patterns without being heavy enough to infer from ?


## 1.0 Working of neural unit

With one single computation unit, it makes *weighted sum of input vector* pass through its activation function for next set of values for the forward pass in a Linear function seting.

$$
z = b + \sum{w_i.x_i}
$$

With non-linear activation function combined with Linear affine transformation neural network can learn patterns from dataset, we would try out with *XOR* problem which cant solved with linear function as perceptron to make its modeling.


How neural network is different from perceptrons ?, due to non-linear activation function combined with weighted sum of the input layers, in simple neural network case, the activation function combined with weighted sum makes it the network learning from the input signals to find patterns.

## 1.1 Feed forward neural network 

With multiple computation unit working together for forwarding the input signal through multiple layer of weighted sum and non-linear activation transformation. We can simplify the networks through simple matrix representation.

here $x$ is the input vector and $h$ is the output values from the given hidden layer for the next layer processing. Applying to each of the element of the computed output.
$$
h = \sigma(Wx + b)
$$

TODO: Make the working backpropagation network for the neural MLP unit already present therre.

We can also attempt to build a simple digit based CNN based generator and discriminator such that i would better understand the logic behind the CNN workflow