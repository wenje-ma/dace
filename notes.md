## 2.2 Gaussian Process Models for Real-Valued Output

### 2.2.1 Introduction

> Nonsingular multivariate normal distributions have the advantage that it is easy to compute the conditional distribution of one (or several) of the $Y(\boldsymbol{x}_i)$ variables given the remaining $Y(\boldsymbol{x}_j)$.

**What's the details of "compute"?**

Let $\boldsymbol{Y}\sim\mathcal{N}_p(\boldsymbol\mu,\boldsymbol\Sigma)$, where

$$
\boldsymbol{Y}=\begin{bmatrix}\boldsymbol{Y}_1\\\boldsymbol{Y}_2\end{bmatrix},
\boldsymbol\mu=\begin{bmatrix}\boldsymbol\mu_1\\\boldsymbol\mu_2\end{bmatrix},
\boldsymbol\Sigma=\begin{bmatrix}\boldsymbol\Sigma_{11}&\boldsymbol\Sigma_{12}\\
\boldsymbol\Sigma_{21}&\boldsymbol\Sigma_{22}\end{bmatrix}.
$$

Let $\boldsymbol\Sigma_{22}$ be the covariance matrix of $\boldsymbol{Y}_2$, and it is nonsingular.

Let $\boldsymbol{Y}_2=\boldsymbol{y}_2$, the condictional distribution of $\boldsymbol{Y}_1$ is still a multivariate normal distribution:

$$
\boldsymbol{Y}_1\mid\boldsymbol{Y}_2=\boldsymbol{y}_2\sim\mathcal{N}(\boldsymbol\mu_{1\mid2},\boldsymbol\Sigma_{1\mid2}),\text{~where};\boldsymbol\mu_{1\mid2}=\boldsymbol\mu_1+\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}(\boldsymbol{y}_2-\boldsymbol\mu_2),;\boldsymbol\Sigma_{1\mid2}=\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}.
$$

Hence, if we have known the distuibution of $\boldsymbol{Y}_1$, we can easily compute the distribution of $\boldsymbol{Y}_2$. So as $Y(\boldsymbol{x}_i)$ and $Y(\boldsymbol{x}_j)$.

### 2.2.2 Some Correlation Functions for GP Models

> *Example 2.2*. Arguably the simplest application of (2.2.6) is when $d=1$ and $f(w)$ is the uniform density over a symmetric interval which is taken to be $(-1/\xi,+1/\xi)$ for a given $\xi>0$. Thus the spectral density is $$f(w)=\begin{cases}\xi/2,&-1/\xi<{}w<1/\xi,\\0,&\text{otherwise}.\end{cases}$$ The corresponding correlation function is $$R(h\mid\xi)=\int_{-1/\xi}^{+1\xi}\frac\xi2\cos(hw)dw=\begin{cases}\frac{\sin(h/\xi)}{h/\xi},&h\ne0,\\1,&h=0,\end{cases}$$ which has scale parameter $\xi$. Figure 2.5, which plots $R(h\mid\xi=1/4\pi)$ over $[-1,+1]$, shows that this correlation can be used to describe processes that have both positive and negative correlations.

**Why does the author emphasize "both positive and negative correlations"?**

The reason is that many popular correlation functions usually only have positive correlations. Such as

$$
R(h)=\exp(-\frac{\lvert{}h\rvert^2}{\xi^2})\text{~and~}R(h)=\exp(-\frac{\lvert{}h\rvert}{\xi}).
$$

Besides, $R(h\mid\xi)$ which have both positive and negative correlations means the plot of $R(h\mid\xi)$ acrossing $y=0$.

> The product of two valid correlation functions, $R_1(\cdot)$ and $R_2(\cdot)$, is a valid correlation function, but their sum is not (notice that $R_1(\boldsymbol0)+R_2(\boldsymbol0)=2$, which is not possible for a correlation function). Note, however, a convex combination of two valid correlation functions is a valid correlation function.

A convex combination means that a combination $R_{\mathrm{mix}}$ which seems like

$$
R_{\mathrm{mix}}=\alpha{}R_1(h)+(1-\alpha)R_2(h),\text{~where~}\alpha\in[0,1].
$$

In the case above, $\alpha{}R_1(\boldsymbol0)+(1-\alpha)R_2(\boldsymbol0)=1$, which is still a valid correlation function.

> Calculation gives $$R(h\mid\xi)=\int_{-\infty}^{+\infty}\cos(hw)\frac1{\sqrt{2\pi}\sqrt{2\xi}}\exp\{-w^2/(4\xi)\}dw=\exp{-\xi{}h^2},h\in\mathbb{R},\tag{2.2.7}$$ which has rate parameter $\xi$.

> These are $$\exp\{-(h/\theta)^2\}=\rho^{h^2}=\rho_*^{Ch^2}=\exp\{-10^\tau{}h^2\}\tag{2.2.9}$$ where $C>0$ is a given constant (often $C=4$ in examples) with (valid) values of the parameters being $\theta>0$, $p\in(0,1)$, $p_*\in(0,1)$, and $\tau\in(-\infty,+\infty)$. In words, $\theta$ is the scale parameter version of (2.2.7), $\rho$ is the correlation between two inputs for which $\lvert{}h\rvert=1$, and $\rho_*$ is the the correlation between two inputs for which $\lvert{}h\rvert=1/\sqrt{C}$ (e.g., when $C=4$ and $d=1$, $\rho_*=\operatorname{Cor}[Y(0),Y(1/2)]$). Using simple algebra, the parameter defining any of these correlations can be expressed in terms of any of the other four parameters.

**What do the "rate" and "scale" mean?**

$\xi$ has the same dimension as $h$, and that is why it called the rate parameter, which means the rate of the attenuation of $R(h\mid\xi)$.

While $\theta$ has not the same dimension as $h$, and that is why it call the (general) scale parameter.

So-called simple algebra: let $\rho=\exp\{-1/\theta^2\}$, which means $R(\lvert{}h\rvert=1)$ (that is why the text claimed that "for which $\lvert{}h\rvert=1$"), then $\exp\{-(h/\theta)^2\}=\rho^{h^2}$. Similarly, let $\rho_*=\exp\{-1/\theta^2C\}$, which means $R(\lvert{}h\rvert=1/\sqrt{C})$, then $\exp\{-(h/\theta)^2\}=\rho^{Ch^2}$. Besides, when $C=4$ and $d=1$, $\rho_*=\exp\{-(1/2\theta)^2\}=R(\lvert{}h\rvert=1/2)=R(\lvert0-1/2\rvert)=\operatorname{Cor}[Y(0),Y(1/2)]$.

## 3.2 BLUP and Minimum MSPE Predictors

### 3.2.2 Best MSPE Predictors

> Let $\hat{Y}_0=\operatorname{E}[Y_0\mid\boldsymbol{Y}_{\operatorname{tr}}]$ and $Y_0^*=Y_0^*(\boldsymbol{Y}_{\operatorname{tr}})$, then $$\operatorname{E}[(Y_0^*-\hat{Y}_0)(\hat{Y}_0-Y_0)]=\operatorname{E}[(Y_0^*-\hat{Y}_0)\operatorname{E}[(\hat{Y}_0-Y_0)\mid\boldsymbol{Y}_{\operatorname{tr}}]]=\operatorname{E}[(Y_0^*-\hat{Y}_0)(\hat{Y}_0-\operatorname{E}[Y_0\mid\boldsymbol{Y}_{\operatorname{tr}}])]=\operatorname{E}[(Y_0^*-\hat{Y}_0)\times0]=0.$$

**Why does the second line hold?**

The law of total expectation:

$$
\operatorname{E}[X]=\operatorname{E}[\operatorname{E}[X\mid\boldsymbol{Y}_{\operatorname{tr}}]];
$$

The properity of conditional expection: If random variable $Z$ is measured with respect to $\mathcal{G}$, then

$$
\operatorname{E}[ZW\mid\mathcal{G}]=Z\operatorname{E}[W\mid\mathcal{G}].
$$

Hence, we have

$$
\operatorname{E}[(Y_0^*-\hat{Y}_0)(\hat{Y}_0-Y_0)]=\operatorname{E}[\operatorname{E}[(Y_0^*-\hat{Y}_0)(\hat{Y}_0-Y_0)\mid\boldsymbol{Y}_{\operatorname{tr}}]]=\operatorname{E}[(Y_0^*-\hat{Y}_0)\operatorname{E}[(\hat{Y}_0-Y_0)\mid\boldsymbol{Y}_{\operatorname{tr}}]].
$$

## 3.3 Empirical Best Linear Unbiased Prediction of Univariate Simulator Output

### 3.3.1 Introduction

> All except the "cross-validation" estimator of $\boldsymbol\kappa$ require that the training data satisfy $$[\boldsymbol{Y}^{\operatorname{tr}}|\boldsymbol\beta,\sigma_Z^2,\boldsymbol\kappa]\sim\mathcal{N}_{n_s}(\boldsymbol{F}_{\operatorname{tr}}\boldsymbol\beta,\sigma_Z^2\boldsymbol{R}_{\operatorname{tr}}).$$

**Why should we except the "cross-validation"?**

The essence of MLE, REML is to maximize the log-likelihood of the multivariate normal distribution, while cross-validation is not. The reason is that the criterion of cross-validation is **prediction loss criterion**, not probability density or likelihood.

### 3.3.3 Restricted Maximum Likelihood EBLUPs

> Restricted maximum likelihood estimation (REML) of variance and covariance parameters was introduced by Patterson and Thompson (1971) as a method of determining less biased estimates of such parameters than maximum likelihood estimation.
> 
> ...
> 
> Assuming that $\boldsymbol{F}^{\operatorname{tr}}$ is of full column rank $p$, this method first chooses an $(n_s−p)\times{}n_s$ matrix $\boldsymbol{C}$ of full row rank, $n_s−p$, that satisfies $C\boldsymbol{F}^{\operatorname{tr}}=0$. The REML estimator of $\boldsymbol\kappa$ is the maximizer of the likelihood of the linearly transformed "data": $$\boldsymbol{W}\equiv\boldsymbol{C}\boldsymbol{Y}^{\operatorname{tr}}\sim\mathcal{N}(\boldsymbol{C}\boldsymbol{F}_{\operatorname{tr}}\boldsymbol\beta=\boldsymbol0,\sigma_Z^2\boldsymbol{C}\boldsymbol{R}_{\operatorname{tr}}(\boldsymbol\kappa)\boldsymbol{C}^{\top}).$$ Notice $\boldsymbol{W}$ has the disadvantage that it contains $p$ fewer "observations" than $\boldsymbol{Y}^{\operatorname{tr}}$, but it has the advantage that the distribution of $\boldsymbol{W}$ does not depend on the unknown $\boldsymbol\beta$.

**Why is it called "less biased"?**

When we use the Maximum Likelihood EBLUPs, we will estimate $\boldsymbol\beta$ by losing $p$ degrees of freedom. However, the denominator of (3.3.5) is still using $n_s$, and that will produce a bias; Restricted Maximum Likelihood EBLUPs reduce $p$ degrees of freedom actively, so the denominator of $\hat{\sigma_Z^2}$ is $n_s-p$ rather than $n_s$. Taht's why it says "less biased", and solve the conflict between "less biased" and "contains $p$ fewer 'observations'".

### 6.3.4 Expected Improvement Algorithms for Optimization
