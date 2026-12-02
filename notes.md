## 2.2 Gaussian Process Models for Real-Valued Output

### 2.2.1 Introduction

> Nonsingular multivariate normal distributions have the advantage that it is easy to compute the conditional distribution of one (or several) of the $Y(\bs{x}_i)$ variables given the remaining $Y(\bs{x}_j)$.

**What's the details of "compute"?**

Let $\bs{Y}\sim\cal{N}_p(\bs\mu,\bs\Sigma)$, where

$$
\bs{Y}=\begin{bmatrix}\bs{Y}_1\\\bs{Y}_2\end{bmatrix},
\bs\mu=\begin{bmatrix}\bs\mu_1\\\bs\mu_2\end{bmatrix},
\bs\Sigma=\begin{bmatrix}\bs\Sigma_{11}&\bs\Sigma_{12}\\
\bs\Sigma_{21}&\bs\Sigma_{22}\end{bmatrix}.
$$

Let $\bs\Sigma_{22}$ be the covariance matrix of $\bs{Y}_2$, and it is nonsingular.

Let $\bs{Y}_2=\bs{y}_2$, the condictional distribution of $\bs{Y}_1$ is still a multivariate normal distribution:

$$
\bs{Y}_1\mid\bs{Y}_2=\bs{y}_2\sim\cal{N}(\bs\mu_{1\mid2},\bs\Sigma_{1\mid2}),\text{~where};\bs\mu_{1\mid2}=\bs\mu_1+\bs\Sigma_{12}\bs\Sigma_{22}^{-1}(\bs{y}_2-\bs\mu_2),;\bs\Sigma_{1\mid2}=\bs\Sigma_{11}-\bs\Sigma_{12}\bs\Sigma_{22}^{-1}\bs\Sigma_{21}.
$$

Hence, if we have known the distuibution of $\bs{Y}_1$, we can easily compute the distribution of $\bs{Y}_2$. So as $Y(\bs{x}_i)$ and $Y(\bs{x}_j)$.

### 2.2.2 Some Correlation Functions for GP Models

> *Example 2.2*. Arguably the simplest application of (2.2.6) is when $d=1$ and $f(w)$ is the uniform density over a symmetric interval which is taken to be $(-1/\xi,+1/\xi)$ for a given $\xi>0$. Thus the spectral density is $$f(w)=\begin{cases}\xi/2,&-1/\xi<{}w<1/\xi,\\0,&\text{otherwise}.\end{cases}$$ The corresponding correlation function is $$R(h\mid\xi)=\int_{-1/\xi}^{+1\xi}\fr\xi2\cos(hw)\rm{d}w=\begin{cases}\fr{\sin(h/\xi)}{h/\xi},&h\ne0,\\1,&h=0,\end{cases}$$ which has scale parameter $\xi$. Figure 2.5, which plots $R(h\mid\xi=1/4\pi)$ over $[-1,+1]$, shows that this correlation can be used to describe processes that have both positive and negative correlations.

**Why does the author emphasize "both positive and negative correlations"?**

The reason is that many popular correlation functions usually only have positive correlations. Such as

$$
R(h)=\exp(-\fr{\lv{}h\rv^2}{\xi^2})\text{~and~}R(h)=\exp(-\fr{\lv{}h\rv}{\xi}).
$$

Besides, $R(h\mid\xi)$ which have both positive and negative correlations means the plot of $R(h\mid\xi)$ acrossing $y=0$.

> The product of two valid correlation functions, $R_1(\cdot)$ and $R_2(\cdot)$, is a valid correlation function, but their sum is not (notice that $R_1(\bs0)+R_2(\bs0)=2$, which is not possible for a correlation function). Note, however, a convex combination of two valid correlation functions is a valid correlation function.

A convex combination means that a combination $R_{\rm{mix}}$ which seems like

$$
R_{\rm{mix}}=\alpha{}R_1(h)+(1-\alpha)R_2(h),\text{~where~}\alpha\in[0,1].
$$

In the case above, $\alpha{}R_1(\bs0)+(1-\alpha)R_2(\bs0)=1$, which is still a valid correlation function.

> Calculation gives $$R(h\mid\xi)=\int_{-\infty}^{+\infty}\cos(hw)\fr1{\sqrt{2\pi}\sqrt{2\xi}}\exp\{-w^2/(4\xi)\}\rm{d}w=\exp{-\xi{}h^2},h\in\bb{R},\tag{2.2.7}$$ which has rate parameter $\xi$.

> These are $$\exp\{-(h/\theta)^2\}=\rho^{h^2}=\rho_*^{Ch^2}=\exp\{-10^\tau{}h^2\}\tag{2.2.9}$$ where $C>0$ is a given constant (often $C=4$ in examples) with (valid) values of the parameters being $\theta>0$, $p\in(0,1)$, $p_*\in(0,1)$, and $\tau\in(-\infty,+\infty)$. In words, $\theta$ is the scale parameter version of (2.2.7), $\rho$ is the correlation between two inputs for which $\lv{}h\rv=1$, and $\rho_*$ is the the correlation between two inputs for which $\lv{}h\rv=1/\sqrt{C}$ (e.g., when $C=4$ and $d=1$, $\rho_*=\rm{Cor}[Y(0),Y(1/2)]$). Using simple algebra, the parameter defining any of these correlations can be expressed in terms of any of the other four parameters.

**What do the "rate" and "scale" mean?**

$\xi$ has the same dimension as $h$, and that is why it called the rate parameter, which means the rate of the attenuation of $R(h\mid\xi)$.

While $\theta$ has not the same dimension as $h$, and that is why it call the (general) scale parameter.

So-called simple algebra: let $\rho=\exp\{-1/\theta^2\}$, which means $R(\lv{}h\rv=1)$ (that is why the text claimed that "for which $\lv{}h\rv=1$"), then $\exp\{-(h/\theta)^2\}=\rho^{h^2}$. Similarly, let $\rho_*=\exp\{-1/\theta^2C\}$, which means $R(\lv{}h\rv=1/\sqrt{C})$, then $\exp\{-(h/\theta)^2\}=\rho^{Ch^2}$. Besides, when $C=4$ and $d=1$, $\rho_*=\exp\{-(1/2\theta)^2\}=R(\lv{}h\rv=1/2)=R(\lv0-1/2\rv)=\rm{Cor}[Y(0),Y(1/2)]$.

## 3.2 BLUP and Minimum MSPE Predictors

### 3.2.2 Best MSPE Predictors

> Let $\hat{Y}_0=\rm{E}[Y_0\mid\bs{Y}_\rm{tr}]$ and $Y_0^*=Y_0^*(\bs{Y}_\rm{tr})$, then $$\rm{E}[(Y_0^*-\hat{Y}_0)(\hat{Y}_0-Y_0)]=\rm{E}[(Y_0^*-\hat{Y}_0)\rm{E}[(\hat{Y}_0-Y_0)\mid\bs{Y}_\rm{tr}]]=\rm{E}[(Y_0^*-\hat{Y}_0)(\hat{Y}_0-\rm{E}[Y_0\mid\bs{Y}_\rm{tr}])]=\rm{E}[(Y_0^*-\hat{Y}_0)\times0]=0.$$

**Why does the second line hold?**

The law of total expectation:

$$
\rm{E}[X]=\rm{E}[\rm{E}[X\mid\bs{Y}_\rm{tr}]];
$$

The properity of conditional expection: If random variable $Z$ is measured with respect to $\cal{G}$, then

$$
\rm{E}[ZW\mid\cal{G}]=Z\rm{E}[W\mid\cal{G}].
$$

Hence, we have

$$
\rm{E}[(Y_0^*-\hat{Y}_0)(\hat{Y}_0-Y_0)]=\rm{E}[\rm{E}[(Y_0^*-\hat{Y}_0)(\hat{Y}_0-Y_0)\mid\bs{Y}_\rm{tr}]]=\rm{E}[(Y_0^*-\hat{Y}_0)\rm{E}[(\hat{Y}_0-Y_0)\mid\bs{Y}_\rm{tr}]].
$$

## 3.3 Empirical Best Linear Unbiased Prediction of Univariate Simulator Output

### 3.3.1 Introduction

> All except the "cross-validation" estimator of $\bs\kappa$ require that the training data satisfy $$[\bs{Y}^\rm{tr}|\bs\beta,\sigma_Z^2,\bs\kappa]\sim\cal{N}_{n_s}(\bs{F}_\rm{tr}\bs\beta,\sigma_Z^2\bs{R}_\rm{tr}).$$

**Why should we except the "cross-validation"?**

The essence of MLE, REML is to maximize the log-likelihood of the multivariate normal distribution, while cross-validation is not. The reason is that the criterion of cross-validation is **prediction loss criterion**, not probability density or likelihood.

### 3.3.3 Restricted Maximum Likelihood EBLUPs

> Restricted maximum likelihood estimation (REML) of variance and covariance parameters was introduced by Patterson and Thompson (1971) as a method of determining less biased estimates of such parameters than maximum likelihood estimation.
> 
> ...
> 
> Assuming that $\bs{F}^\rm{tr}$ is of full column rank $p$, this method first chooses an $(n_s−p)\times{}n_s$ matrix $\bs{C}$ of full row rank, $n_s−p$, that satisfies $C\bs{F}^\rm{tr}=0$. The REML estimator of $\bs\kappa$ is the maximizer of the likelihood of the linearly transformed "data": $$\bs{W}\equiv\bs{C}\bs{Y}^\rm{tr}\sim\cal{N}(\bs{C}\bs{F}_\rm{tr}\bs\beta=\bs0,\sigma_Z^2\bs{C}\bs{R}_\rm{tr}(\bs\kappa)\bs{C}^{\top}).$$ Notice $\bs{W}$ has the disadvantage that it contains $p$ fewer "observations" than $\bs{Y}^\rm{tr}$, but it has the advantage that the distribution of $\bs{W}$ does not depend on the unknown $\bs\beta$.

**Why is it called "less biased"?**

When we use the Maximum Likelihood EBLUPs, we will estimate $\bs\beta$ by losing $p$ degrees of freedom. However, the denominator of (3.3.5) is still using $n_s$, and that will produce a bias; Restricted Maximum Likelihood EBLUPs reduce $p$ degrees of freedom actively, so the denominator of $\hat{\sigma_Z^2}$ is $n_s-p$ rather than $n_s$. Taht's why it says "less biased", and solve the conflict between "less biased" and "contains $p$ fewer 'observations'".

### 6.3.4 Expected Improvement Algorithms for Optimization
