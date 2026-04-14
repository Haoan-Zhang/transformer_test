const chapter = {
  title: '第一章 大模型的预训练',
  sections: [
    {
      id: 'transformer-pretrain',
      nav: '1. Transformer 预训练架构',
      title: 'Transformer 预训练架构',
      concept: String.raw`
        <div class="content-card">
          <p class="lead">Transformer 不是“大语言模型时代”才突然出现的东西。它原本是一个通用的序列建模架构，用来替代 RNN 和 CNN 在长距离依赖建模上的局限。真正让它成为预训练时代底座的原因，是它把<strong>信息流、并行性和训练目标</strong>三件事统一了：模型可以在 GPU 上高效并行训练，又能通过注意力直接建立 token 与 token 之间的依赖关系，还能非常自然地承接自监督预训练。</p>

          <figure class="image-figure">
            <img src="assets/transformer-official.png" alt="Transformer 官方结构图" />
            <figcaption>官方图示：原始 Transformer 总体结构图，左侧为编码器堆栈，右侧为解码器堆栈。来源：Vaswani 等，《Attention Is All You Need》Figure 1。<a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">原论文</a></figcaption>
          </figure>

          <h4>1.1 这套架构真正改变了什么</h4>
          <p>在 RNN 里，句子通常是按时间步从左往右一格一格读进去的。这样的好处是因果关系天然成立，但坏处也很明显：训练时很难并行，长依赖传播路径长，信息容易衰减。Transformer 的改法不是“让循环更快”，而是直接去掉循环，让每个位置的表示都通过注意力去看整段序列。这样一来，训练阶段的矩阵运算可以大规模并行，模型又能显式地学习“我在当前位置应该关注哪里”。</p>
          <p>从预训练角度看，Transformer 的关键不是只有一个“注意力模块”，而是它提供了三种可以延展成不同大模型路线的骨架：只用编码器、只用解码器，或者保留完整的编码器—解码器。后来 BERT、GPT、T5 走向不同，并不是因为某一派“更先进”，而是因为它们选择了不同的信息流方向和不同的自监督目标。</p>

          <h4>1.2 架构层面最值得面试官追问的三件事</h4>
          <p>第一件事是<strong>输入如何进入模型</strong>。原始 Transformer 会先把 token 映射成词嵌入，再加上位置编码。因为注意力本身不包含顺序信息，所以如果不额外注入位置信息，模型无法区分“我爱你”和“你爱我”这种顺序不同却词表相同的句子。</p>
          <p>第二件事是<strong>每一层如何更新表示</strong>。一个标准子层通常由多头注意力、残差连接、层归一化和前馈网络组成。注意力负责跨位置聚合上下文，前馈网络负责在每个位置上做非线性变换，残差和归一化保证深层训练稳定。</p>
          <p>第三件事是<strong>训练目标如何与架构绑定</strong>。双向编码器更适合被掩码词恢复任务，单向解码器更适合下一个 token 预测，编码器—解码器则更自然地做输入到输出的 text-to-text 学习。这就是“架构不是孤立选型，而是和预训练目标耦合”的真正含义。</p>

          <div class="formula-block">
            <div class="formula-title">注意力的核心计算</div>
            <p>在一层标准的缩放点积注意力中，给定查询矩阵、键矩阵和值矩阵，输出写成：</p>
            <div class="equation">\[
              \operatorname{Attention}(Q, K, V)
              = \operatorname{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt{d_k}}\right)V
            \]</div>
            <p>这里，<strong>Q</strong> 表示 Query，<strong>K</strong> 表示 Key，<strong>V</strong> 表示 Value，<strong>d_k</strong> 表示键向量维度。分母中的 \(\sqrt{d_k}\) 不是装饰，它的作用是避免维度变大后点积值尺度过大，导致 softmax 过于尖锐、梯度不稳定。</p>
          </div>

          <h4>1.3 预训练目标不是一个附属件，而是架构的一部分</h4>
          <p>如果把“预训练”只理解成“先拿大数据训练一下”，那就会答得很虚。更准确的说法是：预训练目标决定模型被迫学到什么能力。Transformer 常见的三类目标分别对应三种路线。</p>
          <div class="formula-block">
            <div class="formula-title">三类典型自监督目标</div>
            <p>第一类是自回归语言模型目标：</p>
            <div class="equation">\[
              \mathcal{L}_{\text{CLM}}(\theta)
              = -\frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{T_i}
              \log p_{\theta}\!\left(x_{i,t}\mid x_{i,1},x_{i,2},\dots,x_{i,t-1}\right)
            \]</div>
            <p>第二类是掩码语言模型目标：</p>
            <div class="equation">\[
              \mathcal{L}_{\text{MLM}}(\theta)
              = -\frac{1}{M}\sum_{m \in \mathcal{M}}
              \log p_{\theta}\!\left(x_m \mid x_{\setminus \mathcal{M}}\right)
            \]</div>
            <p>第三类是 text-to-text 去噪目标：</p>
            <div class="equation">\[
              \mathcal{L}_{\text{seq2seq}}(\theta)
              = -\sum_{t=1}^{T}
              \log p_{\theta}\!\left(y_t \mid x, y_1, y_2, \dots, y_{t-1}\right)
            \]</div>
            <p>第一条目标学的是“给定历史，预测下一个 token”；第二条学的是“给定其余上下文，恢复被遮住的位置”；第三条学的是“把输入映射成目标输出序列”。BERT、GPT、T5 的分化就是这么来的。</p>
          </div>

          <h4>1.4 为什么它最终成为大模型时代的底座</h4>
          <p>第一，因为它能扩。无论是层数、隐藏维度、上下文窗口，还是多头注意力头数，Transformer 都比 RNN 更适合走向大规模并行训练。第二，因为它和现代硬件友好，大量算子可以被归并为矩阵乘法。第三，因为它的自监督目标设计空间大，可以服务于理解、生成、多模态和工具调用等不同场景。第四，因为它是一个可组合的框架，后来的 RoPE、GQA、MoE、KV Cache、FlashAttention 都是在 Transformer 主干上不断改造，而不是重起炉灶。</p>

          <div class="source-box">
            <h5>本节推荐资料</h5>
            <div class="source-links">
              <a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">Attention Is All You Need</a>
              <a href="https://arxiv.org/html/1706.03762v7" target="_blank" rel="noreferrer">论文 HTML 版</a>
            </div>
          </div>
        </div>
      `,
      interview: String.raw`
        <div class="content-card">
          <h3>Transformer 预训练架构：面经速通</h3>

          <div class="qa-box">
            <div class="qa-title">问题一：Transformer 为什么能替代 RNN 成为预训练主流架构？</div>
            <div class="answer-label">面试版回答</div>
            <p>因为它把序列建模改造成了注意力驱动的并行计算。RNN 必须沿时间步递推，训练阶段难并行，长距离依赖路径也长；Transformer 允许每个位置直接和所有相关位置交互，因此一方面更适合 GPU 上的大规模矩阵计算，另一方面更容易建模长程依赖。到了预训练时代，这种并行性和建模能力的组合，使它天然更适合在超大语料上扩模型、扩数据、扩上下文。</p>
          </div>

          <div class="qa-box">
            <div class="qa-title">问题二：为什么说“预训练架构”不只是指网络层怎么堆，而是信息流方向和训练目标的组合？</div>
            <div class="answer-label">面试版回答</div>
            <p>因为同样是 Transformer 主干，只要信息流方向变了，模型学到的能力就会明显不同。双向信息流更适合理解任务，通常配 MLM；单向信息流更适合生成任务，通常配 CLM；编码器—解码器则更适合明确的输入输出变换，通常配 text-to-text 目标。所以面试里如果只回答“Transformer 有多头注意力和前馈网络”，不够；更完整的回答要补上它是怎么和预训练任务耦合的。</p>
          </div>

          <div class="qa-box">
            <div class="qa-title">问题三：大模型时代为什么 decoder-only 路线胜出？这是否说明 encoder 或 encoder-decoder 已经过时？</div>
            <div class="answer-label">面试版回答</div>
            <p>decoder-only 胜出的根本原因是它的训练方式和推理方式高度一致，都是按前缀预测后一个 token，这使它非常适合通用生成、对话和代码补全。但这不意味着另外两条路线过时。encoder-only 依然在分类、检索、匹配、双塔召回等理解任务里很强；encoder-decoder 在翻译、摘要、问答等显式条件生成任务里依然合理。所以更好的表述不是“谁淘汰了谁”，而是“谁更适合当前主流通用大模型的使用方式”。</p>
          </div>
        </div>
      `
    },
    {
      id: 'encoder',
      nav: '2. 编码器部分',
      title: '编码器部分',
      concept: String.raw`
        <div class="content-card">
          <p class="lead">编码器的任务不是把答案一步一步写出来，而是把输入表示得足够清楚。它本质上是在做一件事：让每个 token 在更新自己表示时，能够充分利用整段输入中与自己有关的上下文。</p>

          <h4>2.1 编码器究竟在“编码”什么</h4>
          <p>很多人会把编码器简单理解成“把词变成向量”，这太浅。更准确地说，编码器产生的是<strong>上下文化表示</strong>。同一个词在不同语境里的意义不同，比如“bank”在金融语境里是银行，在地理语境里可能是河岸。编码器通过多层自注意力，让这个词的表示在不同句子里发生变化，因此输出不再是静态词表向量，而是带着上下文语义的动态表示。</p>
          <p>这件事对理解任务非常重要。分类、实体识别、问答抽取、语义匹配和文档检索，本质上都不是在做“继续往后写”，而是在做“输入表达得是否足够准确”。这正是编码器的优势所在。</p>

          <h4>2.2 一个标准编码器层的内部结构</h4>
          <p>一个标准编码器层通常由两大子层组成。第一子层是多头自注意力，用来跨 token 聚合上下文。第二子层是位置前馈网络，用来在每个位置上独立地做非线性变换。每个子层外面会包残差连接和层归一化，以确保深层训练稳定。</p>
          <p>如果用矩阵形式写，一个编码器层的典型前向可以抽象为：</p>
          <div class="formula-block">
            <div class="equation">\[
              H' = \operatorname{LayerNorm}\!\left(H + \operatorname{MHA}(H)\right)
            \]</div>
            <div class="equation">\[
              H^{\ast} = \operatorname{LayerNorm}\!\left(H' + \operatorname{FFN}(H')\right)
            \]</div>
            <p>这里，\(H\) 是当前层输入，\(\operatorname{MHA}\) 表示多头自注意力，\(\operatorname{FFN}\) 表示前馈网络。编码器不是只做一次这样的更新，而是多层堆叠，让表示越来越抽象、越来越语义化。</p>
          </div>

          <h4>2.3 编码器为什么天然适合理解，不天然适合开放式生成</h4>
          <p>关键在于信息流。编码器中的自注意力一般是双向的，也就是说，一个位置在更新表示时可以同时看到左边和右边。这样做对理解当然有利，因为语义判断常常需要完整上下文。但如果你让它直接拿去做“下一个 token 生成”，就会发生未来信息泄漏：当前位置可以偷看后文，那训练目标就不成立了。</p>
          <p>这也是为什么 BERT 很适合理解任务，但不适合原生自回归生成。不是因为 BERT 不强，而是因为双向信息流和开放式生成的约束不一致。</p>

          <h4>2.4 BERT 为什么是编码器路线的代表</h4>
          <p>BERT 的核心不是“用了 Transformer”，而是它把 Transformer 的编码器堆栈拿来做双向预训练。预训练目标是 Masked Language Modeling，也就是随机遮住一部分 token，让模型利用其余上下文恢复原词。这个目标迫使模型同时利用左文和右文，因此学到的是深度双向表示。</p>
          <div class="formula-block">
            <div class="formula-title">掩码语言模型目标</div>
            <div class="equation">\[
              \mathcal{L}_{\text{MLM}}(\theta)
              = -\frac{1}{|\mathcal{M}|} \sum_{m \in \mathcal{M}}
              \log p_{\theta}\!\left(x_m \mid x_{\setminus \mathcal{M}}\right)
            \]</div>
            <p>其中，\(\mathcal{M}\) 表示被遮住的位置集合，\(x_m\) 表示第 \(m\) 个位置的真实 token，\(x_{\setminus \mathcal{M}}\) 表示其余可见上下文。这个目标和 CLM 最大的不同，是预测位置可以结合左右文，而不是只看左侧历史。</p>
          </div>

          <h4>2.5 编码器在大模型链路里并没有消失</h4>
          <p>虽然通用聊天大模型大量采用 decoder-only，但编码器并没有退出舞台。相反，它在很多系统里仍然承担关键角色。最常见的是嵌入模型和检索模型：用户问题和文档片段都通过编码器映射到向量空间，再进行相似度计算。再比如 reranker、双塔召回、句向量模型，背后常常仍然是编码器或编码器变体。也就是说，编码器不一定站在聚光灯中心，但它在现代 AI 系统里一直在做“把输入表示清楚”的脏活累活。</p>

          <div class="source-box">
            <h5>本节推荐资料</h5>
            <div class="source-links">
              <a href="https://arxiv.org/abs/1810.04805" target="_blank" rel="noreferrer">BERT 原论文</a>
              <a href="https://arxiv.org/html/1810.04805v2" target="_blank" rel="noreferrer">BERT HTML 版</a>
            </div>
          </div>
        </div>
      `,
      interview: String.raw`
        <div class="content-card">
          <h3>编码器部分：面经速通</h3>

          <div class="qa-box">
            <div class="qa-title">问题一：编码器为什么适合理解任务？</div>
            <div class="answer-label">面试版回答</div>
            <p>因为编码器在每层自注意力里通常采用双向信息流，每个位置都可以同时结合左边和右边上下文更新表示，这特别适合理解语义、做匹配和判断。理解类任务更关心“输入表达得准不准”，而不是“答案如何一步一步生成出来”，所以编码器天然契合分类、检索、实体识别、阅读理解这类任务。</p>
          </div>

          <div class="qa-box">
            <div class="qa-title">问题二：BERT 和 GPT 从架构角度最本质的区别是什么？</div>
            <div class="answer-label">面试版回答</div>
            <p>BERT 本质上是 encoder-only，采用双向上下文建模，预训练目标主要是 MLM；GPT 本质上是 decoder-only，采用单向自回归建模，预训练目标是 CLM。前者更擅长表示学习和理解任务，后者更擅长开放式生成。面试时如果只说“一个是编码器，一个是解码器”还不够，最好进一步补上信息流方向和训练目标的差异。</p>
          </div>

          <div class="qa-box">
            <div class="qa-title">问题三：既然现在主流大模型多是 decoder-only，为什么我们还要学编码器？</div>
            <div class="answer-label">面试版回答</div>
            <p>因为真实系统里并不是只有生成。RAG、搜索、语义匹配、向量召回、rerank、双塔检索、句向量建模等场景都强依赖编码器能力。很多时候，生成模型负责最后一跳回答，但前面把问题理解清楚、把资料检回来、把候选排序好，靠的往往还是编码器路线。所以从系统视角看，编码器不是过时，而是角色变了。</p>
          </div>
        </div>
      `
    },
    {
      id: 'decoder',
      nav: '3. 解码器部分',
      title: '解码器部分',
      concept: String.raw`
        <div class="content-card">
          <p class="lead">解码器的本质任务，是在“已经看过的前缀”条件下，预测“接下来最可能出现什么”。这件事看起来简单，但它恰好和开放式生成的真实使用方式完全一致，因此 decoder-only 才会成为通用大语言模型的主流路线。</p>

          <h4>3.1 解码器最重要的结构特征：因果约束</h4>
          <p>在原始 Transformer 的解码器里，自注意力并不是像编码器那样毫无限制地看全句，而是要施加<strong>因果掩码</strong>。所谓因果，意思就是第 \(t\) 个位置只能访问自己和前面的 token，不能访问未来位置。这个约束不是一个工程小细节，而是整个自回归生成成立的前提。</p>
          <p>如果没有因果掩码，模型在训练时就会偷看答案。第 \(t\) 个位置原本应该根据前缀猜下一个词，但如果它能直接看到第 \(t+1\)、\(t+2\) 位置，损失当然会虚假地更低。这样的模型到了真实推理时，因为未来 token 根本不存在，性能就会崩掉。</p>

          <div class="formula-block">
            <div class="formula-title">自回归语言模型目标</div>
            <div class="equation">\[
              \mathcal{L}_{\text{CLM}}(\theta)
              = -\frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{T_i}
              \log p_{\theta}\!\left(x_{i,t}\mid x_{i,1},x_{i,2},\dots,x_{i,t-1}\right)
            \]</div>
            <p>这条式子的含义非常明确：在每个样本中，模型都必须仅依据历史前缀去提高当前 token 的正确概率。训练时这样做，推理时也这样做，这就是 decoder-only 路线最大的统一性。</p>
          </div>

          <h4>3.2 从原始解码器到 decoder-only 的变化</h4>
          <p>原始 Transformer 解码器有三部分：带掩码的自注意力、编码器—解码器交叉注意力、前馈网络。到了 GPT、LLaMA、BLOOM 这类通用语言模型里，通常会保留“带因果掩码的自注意力 + 前馈网络”，但去掉交叉注意力，因为此时模型并不是在显式处理“源序列 → 目标序列”的翻译任务，而是在同一个上下文流里持续往后写。</p>
          <p>也就是说，decoder-only 不是“比原始解码器少一块所以更简单”这么浅显，而是它把整个建模对象变成了单一的自回归 token 流。这种形式与提示词、对话历史、系统指令、工具返回结果天然兼容，所以特别适合现代 LLM。</p>

          <h4>3.3 为什么它适合 in-context learning</h4>
          <p>大模型的 few-shot、one-shot 和 zero-shot 能力，本质上并不是模型临时学会了一个新优化算法，而是自回归预训练让模型在大量文本模式中见过“给定前文，再续写后文”这种结构。只要你把任务描述、样例、约束和输入拼到同一个上下文里，模型就会把它当作“一个新的条件续写问题”来完成。这种能力和 decoder-only 的训练方式高度一致，因此模型规模一大，in-context learning 往往就会自然涌现。</p>

          <h4>3.4 推理阶段为什么一定会提到 KV Cache</h4>
          <p>虽然 KV Cache 不改变模型数学定义，但它决定了 decoder-only 是否能高效服务化。因为解码器在生成第 \(t\) 个 token 时，需要访问前面所有历史 token 的 Key 和 Value。如果每一步都从头算一遍，复杂度和时延都非常高。KV Cache 的做法是把历史步骤的 Key 和 Value 缓存下来，新 token 到来时只算自己的那一小块，再与历史缓存拼接参与注意力计算。</p>
          <p>所以面试里如果被问“decoder-only 为什么适合生成”，不要只回答训练目标，也可以顺带补一句：这种结构还天然受益于 KV Cache，使得在线逐 token 解码更可行。</p>

          <div class="code-block">
            <div class="formula-title">因果掩码的极简代码示例</div>
            <pre><code>import torch

T = 6
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
scores = torch.randn(T, T)
scores = scores.masked_fill(mask, float("-inf"))
probs = torch.softmax(scores, dim=-1)</code></pre>
          </div>

          <h4>3.5 一句话总结解码器部分</h4>
          <p>编码器强调“把输入看懂”，解码器强调“按因果约束把输出写出来”。一旦主任务是开放式生成，后者就会天然更占优势。也正因如此，GPT 系列之后的主流通用大模型，大多沿着 decoder-only 这条路线继续扩模型、扩数据和扩上下文。</p>

          <div class="source-box">
            <h5>本节推荐资料</h5>
            <div class="source-links">
              <a href="https://arxiv.org/abs/2005.14165" target="_blank" rel="noreferrer">GPT-3 原论文</a>
              <a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">Transformer 原论文</a>
            </div>
          </div>
        </div>
      `,
      interview: String.raw`
        <div class="content-card">
          <h3>解码器部分：面经速通</h3>

          <div class="qa-box">
            <div class="qa-title">问题一：为什么 decoder-only 会成为主流大语言模型架构？</div>
            <div class="answer-label">面试版回答</div>
            <p>因为它的训练目标和推理方式高度一致。训练时做自回归 next-token prediction，推理时也按前缀逐 token 生成，所以预训练学到的能力可以直接迁移到对话、写作、摘要、代码补全等开放式生成任务。相比之下，encoder-only 更擅长表示学习，encoder-decoder 更适合显式条件生成，而通用大模型最核心的使用方式恰好是开放式生成。</p>
          </div>

          <div class="qa-box">
            <div class="qa-title">问题二：causal mask 的作用是什么？</div>
            <div class="answer-label">面试版回答</div>
            <p>causal mask 的作用是阻止当前位置访问未来 token，保证训练时的信息流与推理时一致。如果没有这层约束，模型在训练中会偷看后文，损失值会显得很好看，但这是虚假的，因为真实生成时未来词根本还不存在。换句话说，causal mask 不是优化小技巧，而是自回归语言建模成立的必要条件。</p>
          </div>

          <div class="qa-box">
            <div class="qa-title">问题三：为什么大模型推理里几乎一定会提到 KV Cache？</div>
            <div class="answer-label">面试版回答</div>
            <p>因为 decoder-only 推理是逐 token 展开的，如果每次生成一个新 token 都把历史所有位置的 Key 和 Value 重算一遍，时延会非常高。KV Cache 通过缓存历史 K/V，只对新 token 计算增量部分，使得在线解码的吞吐和延迟都大幅改善。它不改变模型定义，但极大改变系统可用性，所以是面试里经常从“原理”追问到“工程”的一个桥点。</p>
          </div>
        </div>
      `
    },
    {
      id: 'moe',
      nav: '4. MoE（专家混合模型）',
      title: 'MoE（专家混合模型）',
      concept: String.raw`
        <div class="content-card">
          <p class="lead">MoE 不是把模型“随便分成几块”那么简单，它真正做的是把“大量参数”与“每个 token 实际动用的计算量”解耦。模型总参数可以非常大，但一次前向传播里，每个 token 只会激活少数几个专家，因此激活计算成本不会随着总参数线性增长。</p>

          <figure class="image-figure">
            <img src="assets/switch-official.png" alt="Switch Transformer 官方路由图" />
            <figcaption>官方图示：Switch Transformer 中路由器把不同 token 分配给不同 FFN 专家。来源：Fedus 等，《Switch Transformers》Figure 2。<a href="https://arxiv.org/abs/2101.03961" target="_blank" rel="noreferrer">原论文</a></figcaption>
          </figure>

          <h4>4.1 MoE 先解决的不是“更聪明”，而是“更大但不更贵”</h4>
          <p>密集模型里，参数一旦扩到更大，每个 token 也要经过全部参数，训练与推理 FLOPs 几乎同步上涨。MoE 的想法是：并不是每个 token 都需要同样的变换，有些 token 更适合走某一类专家网络。于是模型在某些层把原来一个大的前馈网络，替换成若干个并行专家，再用路由器决定“当前 token 应该送到谁那里处理”。</p>
          <p>因此，讨论 MoE 时必须同时说清两个量：<strong>总参数量</strong>和<strong>激活参数量</strong>。前者决定模型容量上限，后者决定单步真实计算成本。很多人面试里只会说“MoE 参数很大”，但不说“每 token 实际只激活 top-k 专家”，这是不完整的。</p>

          <h4>4.2 路由器到底在做什么</h4>
          <p>设输入 token 的隐藏表示为 \(h\)，路由器会先计算各个专家的门控分数：</p>
          <div class="formula-block">
            <div class="equation">\[
              g = \operatorname{softmax}(W_r h)
            \]</div>
            <p>这里，\(W_r\) 是路由器参数，\(g\) 是所有专家的归一化权重分布。然后模型选出分数最高的 \(k\) 个专家集合 \(\mathcal{S}\)，再把它们的输出聚合：</p>
            <div class="equation">\[
              y = \sum_{e \in \mathcal{S}} \tilde{g}_e \, E_e(h)
            \]</div>
            <p>其中，\(E_e(h)\) 表示第 \(e\) 个专家对输入 \(h\) 的变换结果，\(\tilde{g}_e\) 表示在 top-\(k\) 专家内部重新归一化后的门控权重。Switch Transformer 的典型设计是 top-1，Mixtral 常见的是 top-2。</p>
          </div>

          <h4>4.3 为什么它不白送收益</h4>
          <p>MoE 最大的误导点，在于它看起来像“只激活一部分参数，那不是白嫖扩容吗”。但工程上完全不是这样。第一，路由导致 token 在设备间搬运，常常需要高代价的 all-to-all 通信；第二，专家可能负载不均衡，热门专家过载，冷门专家训练不足；第三，每个专家都要受容量限制，超出的 token 可能被丢弃或回退；第四，训练稳定性和调参难度会比 dense 模型更高。</p>
          <p>所以更准确的表述是：MoE 用稀疏激活换来了更高的模型容量，但同时把“参数扩展问题”变成了一个复杂的系统工程问题。它不是白送算力，而是改变了算力花费的方式。</p>

          <h4>4.4 MoE 在大模型预训练里的位置</h4>
          <p>在实践中，MoE 通常并不会替换整座 Transformer，而是主要替换 FFN 模块。原因很直接：FFN 本来就是参数占大头的位置，在这里做专家化最划算；而注意力部分更多决定信息交换模式，通常保持 dense 更稳妥。于是你会看到很多 MoE 模型在“主干仍然是 decoder-only”这点上并没有改变，只是把其中若干层的 FFN 改成了稀疏专家版本。</p>

          <h4>4.5 这一节最容易被追问的两件事</h4>
          <p>第一，<strong>为什么说 MoE 提升的是模型容量，而不是每步都用到的表示能力？</strong> 因为每个 token 实际只经过少量专家。第二，<strong>为什么很多公司在论文里喜欢写总参数和激活参数两个数字？</strong> 因为只报总参数会夸大实际单步计算成本，只有把激活参数也报出来，才能公平比较与 dense 模型的关系。</p>

          <div class="source-box">
            <h5>本节推荐资料</h5>
            <div class="source-links">
              <a href="https://arxiv.org/abs/2101.03961" target="_blank" rel="noreferrer">Switch Transformers</a>
              <a href="https://arxiv.org/abs/2401.04088" target="_blank" rel="noreferrer">Mixtral of Experts</a>
            </div>
          </div>
        </div>
      `,
      interview: String.raw`
        <div class="content-card">
          <h3>MoE：面经速通</h3>

          <div class="qa-box">
            <div class="qa-title">问题一：MoE 为什么能在不显著增加每个 token 计算量的情况下扩大模型容量？</div>
            <div class="answer-label">面试版回答</div>
            <p>因为它扩大的是总参数，而不是每个 token 都会经过的激活参数。一个 token 通常只会被路由到少数几个专家，例如 top-1 或 top-2，因此单步前向的真实计算成本接近“少数专家”的规模，而不是整个模型总参数规模。这样就能在相近 FLOPs 预算下提升容量。</p>
          </div>

          <div class="qa-box">
            <div class="qa-title">问题二：MoE 的主要难点是什么？</div>
            <div class="answer-label">面试版回答</div>
            <p>主要难点不在数学公式本身，而在工程系统。包括专家负载不均衡、跨设备通信开销高、专家容量溢出、训练不稳定，以及推理服务部署更复杂。面试时如果只说“MoE 训练更难”，会显得空，最好展开到路由、通信和负载三个层面。</p>
          </div>

          <div class="qa-box">
            <div class="qa-title">问题三：Switch Transformer 和 Mixtral 的直观区别是什么？</div>
            <div class="answer-label">面试版回答</div>
            <p>直观上，Switch Transformer 更强调 top-1 路由，让每个 token 只走一个专家，系统更简单；Mixtral 常用 top-2 路由，让每个 token 同时利用两个专家，通常表达能力更强，但路由与聚合也更复杂。两者都属于 MoE 路线，但在稀疏粒度和系统权衡上有所不同。</p>
          </div>
        </div>
      `
    },
    {
      id: 'model-comparison',
      nav: '5. 不同大模型的预训练架构',
      title: '不同大模型的预训练架构',
      concept: String.raw`
        <div class="content-card">
          <p class="lead">这一节最忌讳把模型名字背成清单。真正应该建立的是一个比较坐标系：先看主体架构，再看预训练目标，再看信息流方向，最后看它适合的问题和付出的工程代价。</p>

          <h4>5.1 先把主流路线摆在一张表里</h4>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>代表模型</th>
                  <th>主体架构</th>
                  <th>典型预训练目标</th>
                  <th>信息流特点</th>
                  <th>更擅长的方向</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>BERT</td>
                  <td>Encoder-only</td>
                  <td>Masked Language Modeling</td>
                  <td>双向</td>
                  <td>分类、检索、匹配、抽取、表示学习</td>
                </tr>
                <tr>
                  <td>T5</td>
                  <td>Encoder-Decoder</td>
                  <td>Text-to-Text 去噪与 span corruption</td>
                  <td>编码器双向，解码器单向</td>
                  <td>翻译、摘要、问答、统一条件生成</td>
                </tr>
                <tr>
                  <td>GPT-3</td>
                  <td>Decoder-only</td>
                  <td>Causal Language Modeling</td>
                  <td>单向自回归</td>
                  <td>开放式生成、in-context learning、对话</td>
                </tr>
                <tr>
                  <td>LLaMA / Llama 2</td>
                  <td>Decoder-only</td>
                  <td>Causal Language Modeling</td>
                  <td>单向自回归</td>
                  <td>高效基础模型、开放权重生态</td>
                </tr>
                <tr>
                  <td>BLOOM</td>
                  <td>Decoder-only</td>
                  <td>Causal Language Modeling</td>
                  <td>单向自回归</td>
                  <td>多语言开放模型</td>
                </tr>
                <tr>
                  <td>Mixtral</td>
                  <td>Decoder-only + Sparse MoE</td>
                  <td>Causal Language Modeling</td>
                  <td>单向自回归 + 稀疏专家路由</td>
                  <td>在相近计算预算下提升模型容量</td>
                </tr>
              </tbody>
            </table>
          </div>

          <h4>5.2 BERT、T5、GPT 不是平行改名，而是三条哲学路线</h4>
          <p>BERT 强调“先把输入看懂”，因此选择双向编码器和 MLM；T5 强调“把一切任务都写成文本输入到文本输出”，因此采用编码器—解码器和 text-to-text 目标；GPT 强调“把语言建模做大，把前缀到后缀的生成能力推到极致”，因此采用 decoder-only 和自回归建模。三者的分歧不只是模型结构，而是对“预训练究竟该学什么能力”的理解不同。</p>
          <p>如果你把这三类路线都说成“都是 Transformer，所以差不多”，面试官通常会继续追问，直到你把信息流方向和训练目标说清楚为止。</p>

          <h4>5.3 为什么今天通用基础模型大多选 decoder-only</h4>
          <p>首先，它和真实使用方式最一致。聊天、写作、代码补全、Agent 执行，都可以统一为“给定上下文，继续生成”。其次，decoder-only 的上下文学习能力在模型规模和数据规模扩大后表现非常强。再次，推理服务和训练目标是一套范式，系统复杂度更可控。最后，生态成熟，无论是推理框架、量化方案还是上下文扩展方案，大多都优先围绕 decoder-only 演化。</p>
          <p>但这依然不是一句“decoder-only 天下无敌”。真正高质量的回答，应该补上：如果你的主任务是语义匹配、双塔召回和检索向量化，encoder-only 仍然很强；如果你的主任务是高质量条件生成，encoder-decoder 依然合理。</p>

          <h4>5.4 不同模型的预训练架构应该如何比较</h4>
          <p>最好的比较方式，不是直接问“谁更强”，而是顺着四个问题走。第一，它的信息流是双向、单向还是混合？第二，它的预训练目标是什么？第三，它更偏向理解、生成还是统一任务映射？第四，它的工程代价体现在哪里？一旦这四个问题问清楚，模型选型讨论就会从“品牌崇拜”变成真正的技术判断。</p>

          <h4>5.5 一个面试里很好用的总结句</h4>
          <p>预训练架构不是按时间线简单替代的关系，而是按任务形态、训练预算和推理方式做的折中。BERT 代表高质量表示学习，T5 代表统一 text-to-text 范式，GPT/LLaMA 代表通用生成主路线，Mixtral 代表在 decoder-only 主干上继续用稀疏激活扩容。这句话本身就足够作为一道综合题的骨架答案。</p>

          <div class="source-box">
            <h5>本节推荐资料</h5>
            <div class="source-links">
              <a href="https://arxiv.org/abs/1810.04805" target="_blank" rel="noreferrer">BERT</a>
              <a href="https://arxiv.org/abs/1910.10683" target="_blank" rel="noreferrer">T5</a>
              <a href="https://arxiv.org/abs/2005.14165" target="_blank" rel="noreferrer">GPT-3</a>
              <a href="https://arxiv.org/abs/2307.09288" target="_blank" rel="noreferrer">Llama 2</a>
              <a href="https://arxiv.org/abs/2211.05100" target="_blank" rel="noreferrer">BLOOM</a>
            </div>
          </div>
        </div>
      `,
      interview: String.raw`
        <div class="content-card">
          <h3>不同大模型的预训练架构：面经速通</h3>

          <div class="qa-box">
            <div class="qa-title">问题一：BERT、T5、GPT 三类预训练架构最本质的区别是什么？</div>
            <div class="answer-label">面试版回答</div>
            <p>BERT 是 encoder-only，主要做双向表示学习，典型目标是 MLM；T5 是 encoder-decoder，把任务统一成 text-to-text，适合条件生成；GPT 是 decoder-only，做自回归 next-token prediction，最适合开放式生成。最本质的区别不在模型名字，而在信息流方向和预训练目标。</p>
          </div>

          <div class="qa-box">
            <div class="qa-title">问题二：如果你要做一个企业内部通用大模型底座，你会优先考虑哪条路线？</div>
            <div class="answer-label">面试版回答</div>
            <p>如果目标是通用问答、写作、代码、Agent 和开放式交互，我会优先考虑 decoder-only，因为它和生成式使用方式最匹配，生态也最成熟。但如果系统核心是检索、匹配、分类，我会考虑 encoder-only；如果任务天然是输入到输出映射，例如高质量摘要和翻译，encoder-decoder 也非常合理。选型不能先看热度，而要先看任务形态。</p>
          </div>

          <div class="qa-box">
            <div class="qa-title">问题三：Mixtral 这类模型为什么还能算 decoder-only 路线？</div>
            <div class="answer-label">面试版回答</div>
            <p>因为它的主干训练目标和推理方式仍然是单向自回归语言建模。它变化的地方主要在 FFN，从 dense FFN 变成 sparse MoE。也就是说，它并没有换掉 decoder-only 这条路线，而是在这条路线上继续用稀疏激活扩容。</p>
          </div>
        </div>
      `
    }
  ]
};

let activeSectionId = chapter.sections[0].id;
let activeMode = 'concept';

const navHost = document.getElementById('sectionNav');
const contentHost = document.getElementById('contentHost');
const pageTitle = document.getElementById('pageTitle');
const conceptBtn = document.getElementById('conceptBtn');
const interviewBtn = document.getElementById('interviewBtn');

function renderNav() {
  navHost.innerHTML = chapter.sections.map(section => `
    <button class="nav-item ${section.id === activeSectionId ? 'active' : ''}" data-id="${section.id}" type="button">
      ${section.nav}
    </button>
  `).join('');

  navHost.querySelectorAll('.nav-item').forEach(btn => {
    btn.addEventListener('click', () => {
      activeSectionId = btn.dataset.id;
      render();
    });
  });
}

function renderContent() {
  const section = chapter.sections.find(item => item.id === activeSectionId);
  pageTitle.textContent = section.title;
  contentHost.innerHTML = activeMode === 'concept' ? section.concept : section.interview;
  if (window.MathJax && window.MathJax.typesetPromise) {
    window.MathJax.typesetPromise([contentHost]).catch(() => {});
  }
}

function renderMode() {
  conceptBtn.classList.toggle('active', activeMode === 'concept');
  interviewBtn.classList.toggle('active', activeMode === 'interview');
}

function render() {
  renderNav();
  renderMode();
  renderContent();
}

conceptBtn.addEventListener('click', () => {
  activeMode = 'concept';
  render();
});

interviewBtn.addEventListener('click', () => {
  activeMode = 'interview';
  render();
});

render();
