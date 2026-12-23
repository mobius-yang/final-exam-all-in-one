\documentclass[11pt]{article}
\usepackage[a4paper,margin=1in]{geometry}
\usepackage{amsmath,amssymb,mathtools}
\usepackage{booktabs}
\usepackage{enumitem}
\usepackage{hyperref}
\usepackage{xcolor}
\usepackage{microtype}

\title{Assignment 1: Exploring Dictionary Learning}
\author{DATA 8014 --- Fall 2026}
\date{Deadline: October 1, 2026, 11:59 PM HKT}

\newcommand{\R}{\mathbb{R}}
\newcommand{\norm}[1]{\left\lVert #1\right\rVert}
\newcommand{\abs}[1]{\left\lvert #1\right\rvert}
\newcommand{\E}{\mathbb{E}}

\begin{document}
\maketitle

\section*{Overview}
Given data $\mathbf X\in\R^{N\times D}$ with rows $\mathbf x_i^\top$, seek a dictionary $\mathbf A\in\R^{m\times D}$ and sparse codes $\mathbf Z\in\R^{N\times m}$ such that
\begin{equation}
  \mathbf X=\mathbf Z\mathbf A+\mathbf E,\qquad \norm{\mathbf z_i}_0\ll m.
\end{equation}
The dictionary is \emph{complete} when $m=D$ and \emph{overcomplete} when $m\gg D$. In the complete case, assume $\mathbf A$ is orthogonal. Resource limits are $D\le64$, $m\le256$, and $N\le20000$.

\section{Part 0: Setup}
\subsection{(a) Data generator}
Generate independent Bernoulli--Gaussian coefficients
\begin{equation}
 z_k\sim \operatorname{Bern}(\theta)\,\mathcal N(0,1/\theta),
\end{equation}
so that $\operatorname{Var}(z_k)=1$ and $\E\norm{\mathbf z}_0=m\theta$. Generate $\mathbf A$ from the $Q$ factor of a Gaussian QR decomposition in the complete case. In the overcomplete case, draw independent Gaussian rows and normalize every row to unit $\ell^2$ norm. Draw $\mathbf E$ i.i.d. Gaussian with noise level $\sigma$. Expose $D,m,N,\theta,\sigma$, a random seed, and a complete/overcomplete flag.

\subsection{(b) Metrics}
\begin{itemize}[leftmargin=*]
\item \textbf{Evaluation loss:} $\norm{\mathbf X-\widehat{\mathbf Z}\widehat{\mathbf A}}_F^2/N_{\rm val}$ on validation samples from the same ground-truth dictionary.
\item \textbf{Recovery:} normalize all atoms and define
\begin{equation}
 s_k=\max_j\abs{\langle\mathbf a_k,\widehat{\mathbf a}_j\rangle}.
\end{equation}
Report $m^{-1}\sum_k s_k$ and the fraction with $s_k>0.9$. State whether duplicate matches are reported or a one-to-one matching is enforced.
\end{itemize}

\subsection{(c) Algorithms}
Implement ISTA for the known-dictionary case. Implement MSP (Eq.~2.2.18) in the complete regime. In the overcomplete regime implement alternating minimization (Eqs.~2.3.18--2.3.21) with ISTA as the inner solver. Use blocks with $L=30$ ISTA steps and one dictionary update ($T=1$) per block; report iteration in blocks. Warm-start codes from the preceding block. Recompute
\begin{equation}
 \eta=\frac{1}{2\norm{\mathbf A_+}_2^2},\qquad
 \nu=\frac{1}{2\norm{\mathbf Z_+}_2^2}
\end{equation}
at every block.

\subsection{(d) ISTA warm-up}
Use $N=2000,D=16,m=32,\theta=0.1,\lambda=0.6,\sigma=0$ and the true dictionary. For
\begin{equation}
 f(\widetilde{\mathbf Z})=\norm{\mathbf X-\widetilde{\mathbf Z}\widetilde{\mathbf A}}_F^2+\lambda\norm{\widetilde{\mathbf Z}}_1,
\end{equation}
define $f^*=\min f$. Plot $f(\widetilde{\mathbf Z}_t)-f^*$ and the theoretical convex convergence bound. Decide whether the observed decay eventually becomes faster, and explain the role of the stabilized support of the LASSO solution.

\subsection{(e) Why orthogonality costs no generality}
Assume coefficients follow the generator, $\mathbf A$ is invertible, and $\mathbf E=0$. Show that the complete orthogonal assumption can be made without loss of generality.

\paragraph{MSP sanity check.} With $\sigma=0,\theta=0.2,D=16,N=8000$, MSP should obtain $s_k>0.99$ for essentially every atom within about 30 iterations.

\section{Part 1: Optimization convergence and sample-size scaling}
Use
\begin{equation}
 \text{eval loss}=\frac1{N_{\rm val}}\norm{\mathbf X_{\rm val}-\widehat{\mathbf Z}_{\rm val}\widehat{\mathbf A}}_F^2,
 \qquad \text{recovery error}=1-\frac1m\sum_k s_k.
\end{equation}
Infer validation codes with ISTA by solving
\begin{equation}
 \widehat{\mathbf Z}_{\rm val}\approx\arg\min_{\mathbf Z}\norm{\mathbf X_{\rm val}-\mathbf Z\widehat{\mathbf A}}_F^2+\lambda\norm{\mathbf Z}_1.
\end{equation}
Unless stated otherwise use $D=16,\theta=0.1,\lambda=0.6$ and at least three random seeds.

\subsection{(a) Optimization convergence (the $T$-axis)}
Set $\sigma=0,N=8000$, run MSP, and measure both errors versus fitting iterations $T$. Plot each on semilogy and log--log axes. Fit and compare
\begin{equation}
 e_T\propto T^{-\alpha}\qquad\text{and}\qquad e_T\propto\rho^T,\quad0<\rho<1.
\end{equation}
Estimate the decay and explain any difference between evaluation loss and recovery error.

\subsection{(b) Sample-size scaling (the $N$-axis)}
Set $\sigma=0$, use at least six $N$ values spanning two orders of magnitude, and optimize each run. Study
\begin{equation}
 \mathcal E(N)-\mathcal E_\infty\approx cN^{-\beta}.
\end{equation}
Take $\mathcal E_\infty=0$ for recovery error. For evaluation loss, estimate the floor using the ground-truth dictionary and the validation LASSO. Fit the smallest two-thirds of $N$, predict the largest value, report $\beta$ and extrapolation error, and assess the power-law fit.

\section{Part 2: A phase transition in identifiability}
Use the complete regime with $D=16,\sigma=0,N=8000$ and at least three seeds per point.
\subsection{2.1 Cost of density}
For $\theta\in\{0.2,0.4,0.6,0.7,0.8,0.85\}$, measure $T_\star(\theta)$, the iterations needed for at least 95\% of atoms to satisfy $s_k>0.9$. Plot the mean and seed spread; discuss the effect of denser codes.
\subsection{2.2 The transition}
For $\theta\in\{0.88,0.90,0.91,0.92,0.93,0.95,1.0\}$, report the fraction with $s_k>0.9$ and assess evidence of a phase transition.
\subsection{2.3 Can the loss see it?}
For each $\theta$, report held-out reconstruction loss and compare its behavior with the recovery transition.
\subsection{2.4 Why there?}
\begin{enumerate}[label=\alph*.]
\item Compute $\E[z_k^2]$, $\E[z_k^4]$, and $\kappa(\theta)=\E[z_k^4]/\E[z_k^2]^2-3$. Evaluate it at the observed transition and at $\theta=1$.
\item Show that the dictionary is unidentifiable at $\theta=1$.
\item MSP maximizes $\norm{\mathbf X\widetilde{\mathbf A}^{\top}}_4^4$ over the orthogonal group. Explain the non-Gaussian statistical structure used and why its signal vanishes as $\theta\to1$.
\end{enumerate}

\section{Part 3: Real-data dictionary learning}
Use MNIST or CIFAR10 (first color channel only), flatten images, and reserve 2000 test images.
\subsection{(a) Spectrum and projection}
Plot the eigenvalue spectrum of $\operatorname{Cov}(\mathbf x)$ on log axes. Report the number of principal directions explaining 80\%, 90\%, and 99\% variance. Choose $k\le64$ (recommended $k=32$), project onto the top eigendirections, and precondition as in Remark 2.8 and Part 0(e). Verify approximately identity covariance.
\subsection{(b) Alternating minimization}
Run the algorithm for $m=2k$ and $m=4k$, using one $\lambda$ (recommended $\lambda=2$), single precision, and at least three seeds.
\begin{itemize}[leftmargin=*]
\item \textbf{$T$-axis:} with $N=12000$, run 400 blocks, record held-out loss and training objective every five blocks, plot semilogy and log--log curves, and compare with Part 1(a).
\item \textbf{$N$-axis:} use $N\in\{200,400,800,1600,3200,6400,12800\}$. Stop when the relative objective change over the preceding 50 blocks is below $10^{-5}$, with a 1000-block cap. Fit a free asymptotic floor, report $\beta$ and prediction error, and compare with synthetic scaling.
\item Compare with a random normalized Gaussian dictionary and report the loss ratio and fraction of nonzero code entries.
\end{itemize}
\subsection{(c) Interpret the atoms}
Map learned atoms back through inverse preconditioning into pixel space and display atoms for $m=2k$ and $m=4k$. Discuss interpretability and the effect of overcompleteness.

\section{Part 4: Spectral bias in dictionary recovery (Bonus)}
Use the complete regime $m=D$, with $\mathbf A$ from Gaussian QR. Generate
\begin{equation}
 z_k=b_kg_k,\qquad b_k\sim\operatorname{Bern}(p_k),\quad g_k\sim\mathcal N(0,v_k),\quad p_k=ck^{-\alpha},\quad v_k=1,
\end{equation}
without rescaling $v_k$. Let $\tau_k=p_kv_k$ and generate $\mathbf x_i=\mathbf A^\top\mathbf z_i+\boldsymbol\epsilon_i$, $\boldsymbol\epsilon_i\sim\mathcal N(0,\sigma^2\mathbf I)$. Use $c=0.45,\alpha=1,D=m=16,N=12000,\sigma=0.01,\lambda=0.6,T=120,L=30$ and at least three seeds. Report empirical coordinate variances and verify variation across $k$.
\subsection{4.1 Derivation}
Derive: (a) expected sparsity versus $\alpha$; (b) $\E[\mathbf z]=0$ and $\E[\mathbf z\mathbf z^\top]=\operatorname{diag}(\tau_k)$; (c) $\operatorname{Cov}(\mathbf x)=\mathbf A^\top\operatorname{diag}(\tau_k)\mathbf A+\sigma^2\mathbf I$; (d) eigenvectors/eigenvalues in the orthogonal complete case; (e) consequences of $v_k=1/p_k$.
\subsection{4.2 Ordering}
For $\alpha\in\{0.75,1.0,1.25\}$, plot recovery time $t_k$ (first iteration with $s_k>0.8$) versus $\tau_k$ on log--log axes for alternating minimization. Show unrecovered atoms separately, report seed variation, and assess whether higher-energy atoms recover earlier.
\subsection{4.3 Does the algorithm matter?}
Repeat at $\alpha=1$ with MSP on identical data. Show MSP and alternating-minimization plots side by side, report recovery-time ranges, and explain the role of MSP in the observed ordering.

\section*{Writeup and submission}
Prepare a LaTeX writeup compiled to PDF containing the private repository URL, a brief code-change description, all required plots and explanations, and an AI-usage disclosure. Push the final code to GitHub, upload the PDF at \url{https://data8014.com}, enter the repository name and full SHA from \texttt{git rev-parse HEAD}, click \emph{Submit current work}, and verify the submission receipt. Uploading alone does not submit the assignment.

\section*{Grading (12 questions)}
Repository/setup (10); Part 0(a)--(b) generator and metrics (10); Part 0(c) algorithms (10); Part 0(d)--(e) warm-ups (10); Part 1(a) convergence (10); Part 1(b) sample scaling (10); Part 2.1--2.3 transition (10); Part 2.4 explanation (10); Part 3(a)--(b) real data projection/optimization (10); Part 3(b)--(c) scaling/atoms (10); writeup (10); optional Part 4 bonus (10).

\end{document}
