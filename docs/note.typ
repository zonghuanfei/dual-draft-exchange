#set document(title: "双候选投机解码中的稀疏名次交换", author: "宗焕斐 / Huanfei Zong")
#let ink=rgb("#192f46")
#let blue=rgb("#264e84")
#let accent=rgb("#a45522")
#let muted=rgb("#50637a")
#let border=rgb("#c8d2dd")
#let bodyface=("Libertinus Serif", "Times New Roman", "SimSun")
#let display=("Arial","Microsoft YaHei","SimHei")
#let label(s)=text(font:display, size:8.6pt, fill:muted, s)
#set page(paper:"a4", margin:(top:21mm,bottom:20mm,left:21mm,right:21mm),
 header:context [
  #grid(columns:(1fr,auto),label[宗焕斐   /   TECHNICAL NOTE   01],label[DUAL DRAFT EXCHANGE    ·    v0.1.0])
  #v(-4pt)#line(length:100%,stroke:0.6pt+border)
 ],
 footer:context [
  #line(length:100%,stroke:0.6pt+border)
  #v(-5pt)#grid(columns:(1fr,auto),label[Huanfei Zong     ·     2026.12.17],label[#counter(page).display("01")  /  04])
 ])
#set text(font:bodyface,size:12.2pt,lang:"zh",fill:ink)
#set par(leading:.82em,justify:true,spacing:9pt)
#show strong: set text(font:display,weight:"bold",fill:blue)
#show link: set text(fill:blue)
#let eyebrow(s)=block(below:7pt,text(font:display,weight:"bold",size:9pt,fill:accent,tracking:.7pt,s))
#let title(s)=block(above:0pt,below:13pt,text(font:display,weight:"bold",size:21pt,fill:ink,s))
#let sub(s)=block(above:17pt,below:10pt,text(font:display,weight:"bold",size:13pt,fill:blue,s))
#let note(s)=block(width:100%,above:6pt,below:9pt,inset:(left:10pt,right:10pt,y:8pt),fill:rgb("#f1f4f8"),stroke:(left:2pt+blue),text(size:11pt,s))
#let small(s)=block(text(size:10.3pt,fill:muted,s))
#let tab(widths,..cells)=block(width:100%,above:5pt,below:6pt)[
 #set text(size:11pt)
 #table(columns:widths, align:(x,y)=>if x==0{left}else{right}, stroke:(x,y)=>(bottom:.45pt+border), inset:(x:5pt,y:6pt), fill:(x,y)=>if y==0{rgb("#e5ebf3")}else{none},..cells)
]
#eyebrow[01     /     研究动机与主要结果]
#title[双候选投机解码中的稀疏名次交换]
#text(font:display,size:13pt,fill:blue)[Sparse Rank Exchange for Two Distinct Draft Tokens]
#v(5pt)
#text(font:display,size:10pt)[宗焕斐   Huanfei Zong    ·    技术报告初版    ·    2026 年 12 月 17 日]
#v(5pt)
小模型为下一个位置提出两个候选词，大模型也给出了自己的概率。即使两个词里有一个很好，选择规则仍可能把它错过。能否只改变两个候选之间的选择概率，让更多已经算过的草稿继续派上用场？

#sub[一个只用三个词就能复算的例子]
设草稿和目标都在 A、B、C 上均匀分布。每次抽出两个不同的词。如果总选字母靠后的，A 永远赢不了。为了保证输出均匀，就要把部分 C 改成 A。有时手里的组合是 BC，补回 A 虽然正确，却丢掉了这次草稿。允许两个词的临时名次按概率互换，就能在同样的输出分布下把这类失误消掉。
#image("pair.svg",width:100%)
#small[图 1　枚举六种有序候选对。固定排序加校正命中 5/6，稀疏交换命中 6/6。右边是两者共同的输出分布。均匀选人也能解决这个小例子，真正的问题在于任意不均匀的预测。]

#sub[一次调用大模型，能多确认几个词]
在 RTX 4070 Laptop 上，用 SmolLM2-135M 为 1.7B 起草。取 Spec-Bench 六类共 480 条首问，温度 1，两端各保留概率最高的 32 个词并重新归一化。草稿树深度 3。每个提示用三个种子，每个种子验证 16 轮。每轮最多接受三个草稿词，再给出一次额外采样或校正。每轮产出量衡量一次目标模型调用推进了多少步。

#tab((2.15fr,1.2fr,1fr,1.1fr),
 [方法],[每轮产出 $tau$],[批 token/s],[相对吞吐],
 [Vanilla RRSw],[2.8166],[525.01],[−5.04%],
 [UniVer 本地复现],[2.9824],[552.88],[基线],
 [逐层交换],[3.0042],[560.59],[+1.40%],
 [*交换接入 UniVer*],[*3.0504*],[*568.68*],[*+2.86%*])
#note[*主要发现*　同样是 23,040 个请求轮次，组合版合计产出 70,281 个 token，比 UniVer 多 1,566 个。每轮产出提高 2.28%。这是本机固定配置下的解码收益，不能直接换算成任意部署的请求延迟。]

#pagebreak()
#eyebrow[02     /     构造与适用范围]
#title[把重复候选的概率先加回，再扣除]
#sub[先把抽样律写清楚]
以 $p$ 表示给定前缀时目标模型的下一词分布。$q$ 表示实际用于抽取草稿的归一化权重，支持集上为正。主实验从草稿概率 $d_i$ 出发，取 $q_i prop d_i / (1-d_i)$。极端集中时采用平滑处理。抽样和验证必须使用同一套权重。目标可以在草稿支持集以外保留质量。

$ Z=1-sum_i q_i^2, quad Pr(I=i,J=j)=q_i q_j / Z quad (i != j). $

实现时按 $q_i (1-q_i)$ 抽第一个词，排除它后按剩余权重抽第二个。这样得到两个互异的条件泊松样本。若第一步直接按 $q_i$ 抽，得到的会是另一种抽样律。

#sub[把重复质量放在等式两侧]
设想先独立抽两次。若两个词都是 $i$，无论临时名次怎么变化，最后选中的真实身份一定是 $i$。这部分质量恰为 $q_i^2$。于是可在辅助问题中把目标改成 $p'_i = Z p_i + q_i^2$。按 $p'_i / q_i$ 递增排序，定义
$ Q_i = sum_(j<=i) q_j, quad b_i = Q_i^2 - Q_(i-1)^2, quad h_i = b_i / q_i. $
从两个候选里先取名次较大的词，$b_i$ 是它在辅助问题里的获胜概率。依次扫描 $b_i-p'_i$，先把负差记入队列。遇到正差，只填排在它前面的缺口。若从 $j$ 向 $i$ 转移 $f_(i j)$，把对称矩阵的两项设为
$ M_(i j) = M_(j i) = f_(i j) / (h_j - h_i). $
对角填足每一行的 $q_i$。因为每条边满足 $h_i < p'_i/q_i <= p'_j/q_j < h_j$，两端交换总质量都不超过各自权重。每次至少耗尽一个端点，因此至多有 $n-1$ 条无向边。排序后队列扫描为线性时间。该复杂度指顺序构造，GPU 另用固定宽度的并行扫描。

#sub[名次可以变，词的身份保留]
候选 $i$ 按 $M_(i,:)/q_i$ 取得临时名次，高者胜，平手取先出现者。辅助赢家边缘为 $w=M h$，真实去重后的概率为 $v_i=(w_i-q_i^2)/Z$。按 $min(1,p_i/v_i)$ 接受，拒绝则按 $(p-v)_+$ 归一化补采样。接受质量为 $min(p_i,v_i)$，补采样补足其余缺口，两者相加恰为 $p_i$。
#note[*最优性的范围*　扫描留下的正差总量是最大前缀盈余 $max_k (Q_k^2 - sum_(i<=k) p'_i)_+$。除以 $Z$ 得拒绝率。任一前缀中两词同时落入的质量超过目标质量的部分都必然失配，因此构造达到该抽样律下已知的单步上限。该结论不覆盖整棵树和墙钟时间。]

#pagebreak()
#eyebrow[03     /     实验与消融]
#title[把抽词、交换和跨层验证分开看]
主实验中的两种交换方法使用相同的双候选抽法。逐层版直接在当前节点决策。组合版采用 UniVer 的跨层规则，若一个节点的前缀到达概率为 $t$，在该节点用 $t p$ 代替 $p$，将 $1-t$ 视为虚拟拒绝质量。两个兄弟分别得到 $a,b$ 后，左子树按 $a$ 处理，右子树在左侧失败条件下按 $b/(1-a)$ 处理。$a=1$ 时不走右侧。

#sub[主实验的六种对照]
#tab((2.1fr,1.6fr,1.1fr,1fr),
 [方法],[每轮均值 ± 标准差],[token/s],[产出对 RRSw],
 [Vanilla RRSw],[2.8166 ± 0.0146],[525.01],[基线],
[Traversal],[2.8617 ± 0.0190],[530.29],[+1.60%],
[Hu Greedy],[2.9397 ± 0.0054],[547.26],[+4.37%],
[UniVer],[2.9824 ± 0.0245],[552.88],[+5.89%],
[逐层交换],[3.0042 ± 0.0146],[560.59],[+6.66%],
[交换接入 UniVer],[3.0504 ± 0.0121],[568.68],[+8.30%])
#small[表 1　标准差按三个种子的每轮均值计算。吞吐按全部产出除以同步计时总和。每批 1 至 22 条，共 59 批。含草稿、目标前向、树验证和缓存更新，排除加载、预填充和冷却。各方法都由本项目在同一后端复现。组合版对 UniVer 的三次独立种子吞吐增幅为 2.13%、3.15%、3.28%。]

#sub[如果不交换，结果会怎样]
额外固定六类各 16 条、三组新种子，每条 12 轮。关闭名次交换时，抽样律、树和跨层机制保留，接受及补采样所需的概率按新赢家分布重新计算。若补采样恰好落在另一个候选上，仍计为命中。
#tab((2.1fr,1fr,1fr,1.2fr),
 [同一复测组],[每轮产出],[token/s],[对关交换增益],
 [关闭交换],[2.8608],[379.70],[基线],
 [开启交换],[3.0333],[396.37],[+4.39%],
 [UniVer],[2.9812],[402.92],[+6.12%])
开启交换后每轮产出提高 6.03%，吞吐提高 4.39%。三个种子的每轮产出增幅分别为 7.08%、4.85%、6.15%。六个任务类别的均值均上升。这项比较支持交换机制的独立作用。它并不把组合版相对 UniVer 的全部差异都归给交换。
#note[*同时保留相反证据*　复测中组合版相对 UniVer 每轮多产出 1.75%，实际吞吐却低 1.63%。保留尾部比例的实现与原版在这组的每轮产出完全相同，计时仍相差 3.59%。短时间硬件测量中的小幅差别需要谨慎解释。]
#small[直接自回归基线在相同主实验分桶中为 407.28 token/s，每条生成 48 个 token，单独计时。组合版相对直接生成的吞吐为 1.396 倍。该比较包含整套投机解码的收益。]

#pagebreak()
#eyebrow[04     /     负结果与后续工作]
#title[什么时候值得打开交换]
#sub[先看题型，再看重复实验]
主实验相对 UniVer 的每轮产出变化如下。数学首测偏低，其他五类均值更高。
#tab((1fr,1fr,1fr,1fr,1fr,1fr),
 [对话首问],[翻译],[摘要],[问答],[数学],[检索增强],
 [+3.39%],[+3.69%],[+2.00%],[+3.35%],[−2.75%],[+3.79%])
原 80 道数学题更换四组种子后，每轮产出由首次落后转为领先 1.12%。追加 160 道不重复的 GSM8K 测试题，差距为 +0.08%。按题等权合并全部 240 题和各自重复，每轮差距 −0.14%。目前将数学场景视作近似持平。

#sub[低温下固定首选仍有竞争力]
五层二叉树、温度 0.3 时，初测 48 题单种子慢 4.55%。原题换四组种子后快 2.37%。另取 96 条、三个种子，原版慢 2.79%，保留尾部比例后慢 1.23%，当首选概率达到一半就沿用 UniVer 的版本快 0.42%。三个种子中仅一组切换版每轮领先。因此低温下可继续使用固定首选策略。温度 0 时，同一棵树上只需跟随目标模型确定的路径。

#sub[从小模型可以推断到哪里]
360M 目标的首次 FP16 运行有非有限值，整组排除。96 条提示、三组种子用 BF16 重测，组合版对 UniVer 的每轮产出变化为 +1.98%，吞吐变化为 +2.39%。 Qwen3.5-Base 只计算 480 个首轮提示末尾的单步概率。温度 1、两端 top-32 时，相对固定首选，0.8B 辅助 2B、0.8B 辅助 4B、2B 辅助 4B 分别增加 1.41、1.05、0.24 个百分点。最后一组温度 0.6 时反而低 0.50 个百分点。没有在 Qwen 上测量整段生成速度。
#note[*边界*　严格概率守恒针对给定的目标分布和精确算术。两层小树枚举的三词联合分布最大总变差小于 $7 times 10^(-15)$。温度 0 的独立检查中，48 条有 45 条逐词一致。另 3 条在首次分歧时，至少一侧的半精度目标分数前两名并列。未验证 7B 以上目标、训练式草稿头或不规则树。]

#sub[贡献归属与参考资料]
#small[单步最优值及条件泊松抽样引用 Hu 等。两阶段校正、随机名次、前缀配对和跨层验证各有先例。本项目提出供复核的具体组合是对角质量补偿、稀疏对称名次交换和去重后校正。同类方法和源码位置详见仓库的相关工作说明。]
#small[
#link("https://arxiv.org/abs/2502.18779")[Hu et al.   Towards Optimal Multi-draft Speculative Decoding.]   ICLR 2025, v2. \
#link("https://arxiv.org/abs/2410.18234")[Khisti et al.   Multi-Draft Speculative Sampling.]   ICLR 2025. \
#link("https://arxiv.org/abs/2605.04543")[Weng et al.   UniVer.]   NeurIPS 2026. \
#link("https://arxiv.org/abs/2511.15898")[Global Resolution.]   ICLR 2026.     #link("https://aclanthology.org/2024.findings-acl.456/")[Xia et al.   Spec-Bench.]   ACL Findings 2024.
]
