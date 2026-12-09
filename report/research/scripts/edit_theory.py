p='neurips_2026.tex'
s=open(p,encoding='utf-8').read()
def R(old,new):
    global s
    assert s.count(old)==1,(s.count(old),old[:60])
    s=s.replace(old,new)

# abstract
R(r"但三者都没有带来可分辨的准确率提升（第~\ref{sec:round2}~节）。",
  r"但三者都没有带来可分辨的准确率提升（第~\ref{sec:round2}~节）。分析和日志实测表明，动态采样在期望上只是缩放梯度，梯度又以噪声为主，这些规则在 200 次更新内的预期增益低于 3 个种子能检测的差异（第~\ref{sec:noise}~节）。")
# intro bullet
R(r"""  \item 完成第二轮五组对照，每组 3 个种子：三种能减少零优势组的做法都没有带来可分辨的准确率提升（第~\ref{sec:round2}~节）。
""",r"""  \item 完成第二轮五组对照，每组 3 个种子：三种能减少零优势组的做法都没有带来可分辨的准确率提升（第~\ref{sec:round2}~节）。
  \item 证明动态采样在期望上等于缩放梯度，并用日志实测梯度噪声和学习速度，解释这些规则的效应为何测不出来（第~\ref{sec:noise}~节）。
""")
# clip
R(r"本组的基线采用这种聚合方式，裁剪范围为 $[0.8, 1.28]$，不加 KL 项。",
  r"本组的基线采用这种聚合方式，裁剪范围为 $[0.8, 1.28]$，不加 KL 项。每批只更新一次，训练完全 on-policy，日志中裁剪比例全程为 0，所以裁剪实际上不起作用。")
# move implementation paragraph
a=s.index("实现上，三种方式都通过逐样本缩放优势完成。")
b=s.index(r"\subsection{Neyman 分配}")
impl=s[a:b].strip()
s=s[:a].rstrip()+"\n\n"+s[b:]
# move Neyman subsection
a=s.index(r"\subsection{Neyman 分配}")
b=s.index(r"\section{实验结果}")
ney=s[a:b].strip()
s=s[:a].rstrip()+"\n\n\n"+s[b:]
R(r"\item \textbf{H2（Neyman 分配）：} 先定目标权重 $w_q$，再按 $n_q \propto w_q\sigma_q$ 分配采样，",
  r"\item \textbf{H2（Neyman 分配）：} 先定目标权重 $w_q$，再按 $n_q \propto w_q\sigma_q$ 分配采样（推导见附录~\ref{app:theory}），")
# figure caption
R(r"第 80 步以后曲线变平，都在 36\%--40\%，200 步内组间差距一直小于单次评测的标准误。",
  r"第 80 步以后上升变慢，但到第 200 步仍未走平，200 步内组间差距一直小于单次评测的标准误。")
# drop two H1 bullets into appendix
a=s.index(r"  \item \textbf{生成量和时间：} G2、G3 比 G0 少生成")
b=s.index(r"\end{itemize}",a)
h1extra=s[a:b]
s=s[:a]+s[b:]
# new subsection
R(r"""\section{结论}
\label{sec:conclusion}
""",r"""\subsection{为什么这些规则拉不开准确率}
\label{sec:noise}

两轮负结果有共同的原因，完整推导见附录~\ref{app:theory}。

\textbf{动态采样在期望上只是缩放。} 一组回答的梯度之和为 $\sqrt{k(n-k)}\,(\bar s_{\text{对}}-\bar s_{\text{错}})$，全对或全错时自然为 0，零优势组本来没有抽到信号。过滤后题的分布多乘一个 $\pi(p)=1-p^n-(1-p)^n$，条件期望又除以同一个 $\pi(p)$，两者抵消，得到 $\mathbb{E}[\hat g_{\text{DS}}]=\mathbb{E}[\hat g_{\text{GRPO}}]/Z$。Adam 又基本抵消常数 $1/Z$，动态采样的实际作用只剩减小噪声。

\textbf{梯度以噪声为主。} 噪声主导时，还原 token-mean 分母后的梯度平方范数应正比于有效组数 $N$。G0、G10、G1 的 $N$ 为 65、90、128，$(\|g\|T)^2/N$ 分别为 $1.59$、$1.52$、$1.57\times 10^7$，几乎不变。拟合得到信号只占平方范数的 0.5\%（95\% 区间上限 2.3\%）。

\textbf{学习速度约正比于 $\alpha\sqrt{N}$。} 噪声主导时，Adam 沿信号方向的速度约为 $\alpha\sqrt{N}\,\mu/\sigma$。G1 的训练准确率确实是 G0 的加速版：时间伸缩倍数为 1.21（按熵为 1.35），上限预测是 1.40，而 G0 种子之间只有 0.94--1.06。

\textbf{预期效应低于检测下限。} 27 次运行合并后，第 100--200 步准确率仍以每步 0.014 个点上升，由此得到 G1、G10、G7 的增益上限约 $+1.2$、$+0.5$、$+0.2$ 个点，实测为 $+0.6$、$+0.7$、$-0.2$。种子标准差合并后是 0.70，组间 $F(8,18)=1.01$，3 对 3 的最小可检测差异是 2.1 个点。所以负结果只说明这些规则的效应在此设置下测不出来，不说明它们无效。

\section{结论}
\label{sec:conclusion}
""")
# conclusion
R(r"在这个规模和 200 步内，减少零优势组本身不足以提高验证集准确率；选题在少用约 8\% token 的同时没有变差，动态采样则多花了一倍以上的生成量。",
  r"原因是全程只有 200 次更新且 lr 较小，梯度以噪声为主，这些规则只能以约 $\sqrt{N}$ 提高学习速度，预期增益低于检测下限。选题在少用约 8\% token 的同时没有变差，动态采样则多花了一倍以上的生成量。")
R(r"测试集尚未评测，H2 和 H3 尚未检验。VIP",
  r"测试集尚未评测，H2 和 H3 尚未检验；提高学习速度后准确率会继续上升还是遇到上限，也还不知道，更高学习率的判定实验正在运行。VIP")
# appendix
R(r"""\section{时间安排、算力预算与风险}
\label{app:plan}
""",r"""\section{方法补充与数学分析}
\label{app:theory}

"""+ney.replace(r"\subsection{Neyman 分配}",r"\subsection{Neyman 分配（H2，尚未运行）}")+r"""

\subsection{权重控制的实现}

"""+impl+r"""

\subsection{第一轮的其他观测}

\begin{itemize}
"""+h1extra+r"""\end{itemize}

\subsection{一道题的期望梯度}

设题 $q$ 的正确率为 $p$，$s=\nabla\log\pi(o\mid q)$。由 $\mathbb{E}[s]=0$ 可得
\begin{equation}
  \nabla p = p(1-p)\,u_q,\qquad u_q=\mathbb{E}[s\mid\text{对}]-\mathbb{E}[s\mid\text{错}].
\end{equation}
奖励取 $\pm1$，$n$ 条回答中 $k$ 条答对时（忽略长度差异），组内优势加权梯度之和为 $\sqrt{k(n-k)}\,(\bar s_{\text{对}}-\bar s_{\text{错}})$。取期望得 $n\,h(p,n)\,u_q$，其中 $h(p,n)=\mathbb{E}_k[\sqrt{k(n-k)}]/n\approx\sqrt{p(1-p)}$（表~\ref{tab:hpn}）。$k=0$ 或 $k=n$ 的情况已经包含在 $h$ 里。增加采样数只在 $p$ 很小时明显提高 $h$，例如 $p=0.05$ 时从 0.117 升到 0.155。

\begin{table}[H]
  \caption{组梯度系数 $h(p,n)$ 和 $n=8$ 时一组有信号的概率。}
  \label{tab:hpn}
  \centering
  \small
  \begin{tabular}{@{}lccccc@{}}
    \toprule
    $p$ & 0.02 & 0.05 & 0.10 & 0.20 & 0.50 \\
    \midrule
    $h(p,8)$ & 0.050 & 0.117 & 0.209 & 0.337 & 0.464 \\
    $h(p,16)$ & 0.071 & 0.155 & 0.256 & 0.375 & 0.484 \\
    $\pi(p)$，$n=8$ & 0.149 & 0.337 & 0.570 & 0.832 & 0.992 \\
    \bottomrule
  \end{tabular}
\end{table}

\subsection{动态采样与缩放}

记 $\pi(p)=1-p^n-(1-p)^n$。动态采样保留非零组后，题的分布正比于 $\mu(q)\pi(p_q)$，保留组的条件期望梯度是 $n\,h(p_q,n)\,u_q/\pi(p_q)$。两者相乘后 $\pi$ 消去：
\begin{equation}
  \mathbb{E}[\hat g_{\text{DS}}]=\frac{1}{Z}\,\mathbb{E}_{q\sim\mu}\big[n\,h(p_q,n)\,u_q\big]=\frac{1}{Z}\,\mathbb{E}[\hat g_{\text{GRPO}}],\qquad Z=\mathbb{E}_\mu[\pi(p_q)].
\end{equation}
这里把 token-mean 的分母视为常数，所以等式精确到回答长度的差异。选题和分配不同，它们把 $\mu$ 换成另一个分布，确实改变期望方向。

\subsection{噪声主导下的学习速度}

设各组梯度独立，则 $\|\sum_{i\le N}x_i\|^2\approx aN+bN^2$，$a$ 对应噪声，$b$ 对应信号。用 $\|g\|\cdot T$ 还原分母，取 G0、G10、G1 第 100--200 步拟合，$N=65$ 时信号占比 0.5\%，按运行 bootstrap 的 95\% 区间为 $[-1.2\%, 2.3\%]$；G0 运行内部 $\log\|g\|T$ 对 $\log N$ 的弹性是 0.52（纯噪声为 0.5，纯信号为 1）。

每个坐标上，批梯度的均值为 $\mu_i$，噪声标准差为 $\sigma_i/\sqrt N$。信噪比很低时 $\sqrt{v_i}\approx\sigma_i/\sqrt N$，于是
\begin{equation}
  \Delta\theta_i\approx\alpha\sqrt N\,\frac{\mu_i}{\sigma_i}+\text{零均值噪声}.
\end{equation}
这是近似结果，假设信号方向不变且远离稳定边界。它给出三个杠杆：学习率乘以 $c$，速度乘以 $c$，不增加 token；每批拆成 $K$ 次更新，速度乘以 $\sqrt K$，但脱离严格 on-policy；有效组数乘以 $r$，速度乘以 $\sqrt r$。

\begin{table}[H]
  \caption{学习速度和增益。$\lambda$ 由 $\text{acc}_g(t)\approx\text{acc}_{\text{G0}}(\lambda t)$ 拟合，只有题分布与 G0 相同的组才能用训练准确率比较。预测增益 $=0.0143\times200\times(\sqrt r-1)$，$r$ 是有效组数之比，是速度部分的上限估计。组差的标准误为 0.57。}
  \label{tab:speed}
  \centering
  \small
  \begin{tabular}{@{}lcccc@{}}
    \toprule
    组 & 有效组比 $r$ & 拟合 $\lambda$ & 预测增益 & 实测增益 \\
    \midrule
    G1 & 1.96 & 1.21（种子配对 1.14--1.30） & $+1.15$ & $+0.60$ \\
    G10 & 1.38 & 不可比 & $+0.50$ & $+0.71$ \\
    G7 & 1.13 & 不可比 & $+0.18$ & $-0.18$ \\
    G8 & 1.13 & 不可比 & $+0.18$ & $-0.47$ \\
    G9 & 1.01 & 0.91 & $+0.01$ & $-0.07$ \\
    G4 & 1.00 & 1.00 & 约 0 & $-0.36$ \\
    \bottomrule
  \end{tabular}
\end{table}

\subsection{检测下限}

27 次运行的种子标准差合并后是 0.70，种子均值分别为 38.44、38.36、38.40，配对几乎不提高功效。3 对 3 的最小可检测差异是 2.1 个点，检测 1 个点大约要每组 8 个种子，0.5 个点约 30 个。

事后看，把指标换成第 20--200 步全部评测的平均，种子标准差降到 0.29，G1 和 G10 比 G0 高 0.52 和 0.53 个点（约 2.2 倍标准误）。这个指标是看过数据后选的，多组比较也没有校正，只作线索。

\subsection{尚未回答的问题}

27 次运行的合并曲线在第 0、20、$\dots$、200 步为 25.9、32.0、33.8、36.0、37.0、37.3、37.4、37.7、38.2、38.4、38.6。把时间放大 4 倍，对数外推是 42.9，幂律是 40.8，指数是 38.5。现有数据分不开速度瓶颈和上限瓶颈。G0 的采样准确率从约 11\% 升到 38\%，贪心验证准确率从 25.8\% 升到 38.5\%，两者差距几乎消失，说明增益大部分来自把采样分布收紧到贪心解；继续上涨需要翻转贪心答案。

\section{时间安排、算力预算与风险}
\label{app:plan}
""")
open(p,'w',encoding='utf-8').write(s)
