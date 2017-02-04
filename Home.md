Welcome to the Machine-Learning-Murphy-Notes wiki!

## Naive Bayes
We call it *Naive* because we assume conditional independence, i.e. 
\begin{align}
Pr(\boldsymbol{x} \mid y = c, \boldsymbol{\theta}) = \prod_{j=1}^D Pr(x_j \mid y = c, \theta_{jc})
\end{align}

We use the same assumptions for **x** and $\boldsymbol{\theta}$, and we define $Pr(y = c \mid \boldsymbol{\theta}, \boldsymbol{\alpha}) \equiv \pi_c$.

To make more explicit the way the assumptions flow, imagine we are looking at different classes of documents (y) with different distributions of k words (**x**)
1. We pick a document of class $c$. The likelihood of picking this document is $\pi_c$.
2. We want to know which of these words is present/absent so we use a binomial likelihood.
2. We believe that documents of type $c$ follow a binomial for each word, i.e. $N_{c, j} \sim Bin(n, \theta_{c,j})$.

Our MLE for $\hat{\pi}_c$ is independent of the distribution of words. In fact, because we're not Bayesian, it is just the empirical mean,
\begin{align}
\hat{\pi}_c = \frac{N_c}{N}
\end{align}
where $N_c$ is the number of occurences of document $c$ out of $N$ documents.

Similarly, our MLE for that a document of type $c$ contains word $j$ is $\hat{\theta}_{c,j} = \frac{N_{c,j}}{N_c}$

### Adding Priors
So you want to go Bayesian!

To make more explicit the way the assumptions flow, imagine we are looking at different classes of documents (y) with different distributions of k words (**x**)

We use a Dirichlet prior for the document distribution and a Beta for each word distribution,
\begin{align}
\boldsymbol{\pi}\mid D & \sim Dir(N_1 + \alpha_1, ..., N_C + \alpha_C) \\
\theta_{cj} \mid D & \sim Beta((N_c-N_{cj}) + \beta_0, N_{cj} + \beta_1)
\end{align}

### The Posterior Predictive
We can predict by a similar argument as the abbreviated posterior predictive argument we did above,
\begin{align}
Pr(y = c \mid \boldsymbol{x}, D) &\propto Pr(y = c \mid D) \prod_{j=1}^D Pr(x_j \mid y = c, D) \\
& = \begin{cases}
\mathbb{E} (\pi_c \mid D) \prod_{j=1}^D \mathbb{E} (\theta_{c,j} \mid D) & x_j = 1 \\
\mathbb{E} (\pi_c \mid D) \prod_{j=1}^D \mathbb{E} (1-\theta_{c,j} \mid D) & x_j = 0 
\end{cases}  \\
\end{align}

And,
\begin{align}
\mathbb{E} (\pi_c \mid D)& = \hat{\pi}_c = \frac{N_c+\alpha_c}{N+\alpha_0} \\
\mathbb{E} (\theta_c \mid D)& = \hat{\theta}_{c,j} = \frac{N_{c,j} + \beta_{c,1}}{N_c + \beta_{c,0} + \beta_{c,1}}
\end{align}

Note that we define $\boldsymbol{x} = (x_1, x_2, ..., x_j,..., x_k)$, so the product is just an expansion of the  $\boldsymbol{x}$ vector.